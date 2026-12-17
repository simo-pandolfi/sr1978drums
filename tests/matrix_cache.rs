// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Junction matrix cache.
//!
//! The cache copies back the matrices computed earlier for the same leaf
//! resistances, so the results must be the same to the bit as without the
//! cache, and the matrices must stop being computed once every set in use
//! is cached.

#![deny(unused_must_use)]

use sr1978drums::devices::diode::Shockley;
use sr1978drums::devices::m253;
use sr1978drums::machine::{Machine, TonalVoice, Trigger};
use sr1978drums::nlroot::{GND, NewtonSettings, RTypeNlRoot};
use sr1978drums::voices::noise::NoiseVoices;
use sr1978drums::voices::tonal::{TonalDrum, TonalDrumD6, TonalParams};
use srwdf::elements::{Capacitor, ResistiveVoltageSource, Resistor};
use srwdf::node::WdfRoot;

const FS: f64 = 48_000.0;

/// Diode with a capacitor, fed by a source whose resistance switches among
/// `rs` (a leaf that changes as the M253 of the tonal voices); outputs of
/// one run.
fn switching_root<const K: usize>(rs: &[f64]) -> (Vec<u64>, u64) {
    let mut root: RTypeNlRoot<_, _, 3, 2, 1, K> = RTypeNlRoot::new(
        (
            ResistiveVoltageSource::new(rs[0]),
            Resistor::new(4.7e3),
            Capacitor::new(100e-9, FS),
        ),
        [(0, GND), (0, 1), (1, GND)],
        [(1, GND)],
        [Shockley::new(2.52e-9, 1.752 * 25.852e-3)],
        NewtonSettings::default(),
    );
    let mut out = Vec::new();
    for n in 0..4000usize {
        let r = rs[(n / 97) % rs.len()];
        if root.leaves.0.set_resistance(r) {
            root.request_refresh();
        }
        root.leaves
            .0
            .set_voltage(if (n / 211) % 2 == 0 { 5.0 } else { -2.0 });
        root.cycle();
        out.push(root.v_ports()[0].to_bits());
        out.push(root.v_nodes()[0].to_bits());
    }
    (out, root.junction().computations())
}

/// Cache of 0, 1, 2 and 4 slots on 1, 2 and 3 alternating resistances: same
/// bits; matrices computed once per distinct resistance when they fit.
#[test]
fn cache_gives_the_same_bits() {
    for rs in [&[1e3][..], &[1e3, 350.0], &[1e3, 350.0, 22e3]] {
        let (reference, c0) = switching_root::<0>(rs);
        for (k, out) in [
            (1, switching_root::<1>(rs)),
            (2, switching_root::<2>(rs)),
            (4, switching_root::<4>(rs)),
        ] {
            assert!(
                out.0 == reference,
                "K = {k}, {} resistances: outputs differ",
                rs.len()
            );
            let distinct = rs.len() as u64;
            if k >= rs.len() {
                assert_eq!(out.1, distinct, "K = {k}: computations");
            } else {
                assert!(out.1 <= c0, "K = {k}: more computations than without cache");
            }
        }
        println!("{} resistances: computations without cache {c0}", rs.len());
    }
}

/// Tonal voices and hi bongo: after the construction (gate off, gate on)
/// a pattern of hits computes no matrices; a VR4 change adds its two sets
/// once.
#[test]
fn tonal_voices_compute_no_matrices_while_playing() {
    let run = |d: &mut TonalDrum| {
        for n in 0..(0.5 * FS) as usize {
            let on = n % 2400 < 960;
            let _ = d.tick(if on { m253::V_ON } else { 0.0 });
        }
    };
    for name in ["bd", "cl", "lb", "cd"] {
        let p = TonalParams::by_name(name).unwrap();
        let mut d = TonalDrum::with_default_gate(FS, &p);
        let built = d.voice.root.junction().computations();
        assert_eq!(built, 2, "{name}: gate off and on at construction");
        run(&mut d);
        assert_eq!(
            d.voice.root.junction().computations(),
            built,
            "{name}: hits"
        );
        d.set_decay(p.vr4 * 1.1);
        run(&mut d);
        assert_eq!(
            d.voice.root.junction().computations(),
            built + 2,
            "{name}: VR4"
        );
        run(&mut d);
        assert_eq!(
            d.voice.root.junction().computations(),
            built + 2,
            "{name}: VR4 hits"
        );
        d.reset();
        run(&mut d);
        assert_eq!(
            d.voice.root.junction().computations(),
            built + 2,
            "{name}: reset"
        );
    }
    let mut hb = TonalDrumD6::hi_bongo(FS);
    let built = hb.voice.root.junction().computations();
    assert_eq!(built, 2);
    for n in 0..(0.5 * FS) as usize {
        let on = n % 2400 < 960;
        let _ = hb.tick(if on { m253::V_ON } else { 0.0 }, None);
    }
    assert_eq!(hb.voice.root.junction().computations(), built);
}

/// Snare front end: the matrices of the M253 off are computed at construction,
/// those of the M253 on at the first gate on, and none after.
#[test]
fn snare_front_end_computes_no_matrices_while_playing() {
    let mut nv = NoiseVoices::new(FS, 0.5);
    assert_eq!(
        nv.sd.junction().computations(),
        1,
        "M253 off at construction"
    );
    for n in 0..(0.5 * FS) as usize {
        let on = if n % 4800 < 960 { m253::V_ON } else { 0.0 };
        nv.tick(on, 0.0, 0.0, 0.0, 0.1, Some(0.0));
    }
    assert_eq!(
        nv.sd.junction().computations(),
        2,
        "M253 on at the first edge"
    );
}

/// The machine with every line playing and a VR4 change: the tonal voices
/// stop computing matrices. The hi bongo, built with the line idle, adds the
/// four sets of the machine (its gate on and off × the Thevenin resistance
/// of the snare front end with the snare gate on and off) the first time
/// they occur.
#[test]
fn machine_tonal_voices_stop_computing() {
    let mut m = Machine::new(FS);
    m.set_idle_skip(false);
    let count = |m: &Machine| -> u64 {
        m.tonal()
            .iter()
            .map(|d| d.voice.root.junction().computations())
            .sum::<u64>()
            + m.hi_bongo().voice.root.junction().computations()
    };
    let play = |m: &mut Machine, n0: usize| {
        for n in n0..n0 + (0.3 * FS) as usize {
            let mut g = [false; 9];
            for t in Trigger::ALL {
                g[t as usize] = (n + 300 * t as usize) % 4800 < 960;
            }
            m.tick(&g);
        }
    };
    let built = count(&m);
    assert_eq!(built, 10, "gate off and on of five voices");
    play(&mut m, 0);
    let first = count(&m);
    assert!(first <= built + 4, "first pattern: {first} computations");
    play(&mut m, 20_000);
    assert_eq!(count(&m), first, "second pattern");
    m.set_vr4(TonalVoice::Lb, 120e3);
    play(&mut m, 40_000);
    assert_eq!(count(&m), first + 2, "VR4 change");
    play(&mut m, 60_000);
    assert_eq!(count(&m), first + 2, "after the VR4 change");
}

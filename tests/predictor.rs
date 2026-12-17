// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Newton starting point at the gate edges.
//!
//! Without the prediction the Newton crosses the jump of D2 (and D6, D8, D9)
//! at a gate edge in steps of 0.2 V. Measured with this test (machine, all
//! lines, 48 kHz), largest iterations in the edge samples for bd, cl, lb,
//! cd, hb, maracas: 20, 20, 20, 20, 15, 28 without the prediction; 5, 5, 5,
//! 5, 7, 6 with it. In any sample: 5, 10, 5, 5, 9, 6 with it (the claves'
//! gate output swings in the samples after the edge at 48 kHz, 7 at 96 kHz;
//! the hi bongo's D6 moves at the snare edges, which are not predicted).
//!
//! Snare front end, with the D6 current imposed by the hi bongo as in the
//! machine: 25 iterations at the gate on, 20 in the sample after the gate off
//! and 13 when the hi bongo's D6 turns on or off (the TR5 junction jumps by a
//! few volts, and `v6` was also step-limited); with the unlimited `v6` step
//! and the prediction of `w`, at most 2 at the edges and 5 in any sample. The
//! bounds below leave a small margin.
//!
//! The extrapolated start lowers the mean iterations; the last test checks
//! them.
//!
//! The solution does not change beyond the Newton tolerance: the hits of
//! `tests/tonal.rs`, `tests/noise_voices.rs` and `tests/machine.rs` keep
//! their values, and `py_wrapper/tools/compare_tonal.py`,
//! `compare_noise.py` compare with py78drums, which has no prediction.

#![deny(unused_must_use)]

use sr1978drums::machine::{Gates, Machine, Trigger};

const EDGE_MAX: usize = 8;
const ANY_MAX: usize = 10;

/// Every line on for 20 ms every 100 ms, the lines shifted by 10 ms so that
/// edges both coincide (all on at 0) and fall alone.
fn gates(n: usize, fs: f64) -> Gates {
    let mut g = [false; 9];
    let period = (0.1 * fs) as usize;
    let on = (0.020 * fs) as usize;
    for t in Trigger::ALL {
        let shift = if n < period {
            0
        } else {
            (t as usize) * (0.010 * fs) as usize
        };
        g[t as usize] = (n + period - shift) % period < on;
    }
    g
}

/// Largest Newton iterations per root, in edge samples and in any sample:
/// bd, cl, lb, cd, hb, maracas, snare front end.
fn iterations(fs: f64, vr4_bd: Option<f64>) -> ([usize; 7], [usize; 7]) {
    let mut m = Machine::new(fs);
    m.set_idle_skip(false);
    if let Some(r) = vr4_bd {
        m.set_vr4(sr1978drums::machine::TonalVoice::Bd, r);
    }
    let mut prev = [false; 9];
    let (mut edge, mut any) = ([0; 7], [0; 7]);
    for n in 0..(0.5 * fs) as usize {
        let g = gates(n, fs);
        m.tick(&g);
        let t = m.tonal();
        let its = [
            t[0].voice.root.iter_last(),
            t[1].voice.root.iter_last(),
            t[2].voice.root.iter_last(),
            t[3].voice.root.iter_last(),
            m.hi_bongo().voice.root.iter_last(),
            m.noise_voices().maracas.iter_last(),
            m.noise_voices().sd.iter_last(),
        ];
        let lines = [
            Trigger::Bd,
            Trigger::Cl,
            Trigger::Lb,
            Trigger::Cd,
            Trigger::Hb,
            Trigger::Mr,
            Trigger::Sd,
        ];
        for k in 0..7 {
            let l = lines[k] as usize;
            if g[l] != prev[l] {
                edge[k] = edge[k].max(its[k]);
            }
            any[k] = any[k].max(its[k]);
        }
        prev = g;
    }
    assert_eq!(m.nonconverged(), 0);
    (edge, any)
}

#[test]
fn gate_edges_need_few_iterations() {
    let names = ["bd", "cl", "lb", "cd", "hb", "mr", "sd"];
    let cases: &[(f64, Option<f64>)] = if cfg!(debug_assertions) {
        &[(48000.0, None)]
    } else {
        &[
            (48000.0, None),
            (96000.0, None),
            (48000.0, Some(300e3)),
            (96000.0, Some(300e3)),
        ]
    };
    for &(fs, vr4) in cases {
        let (edge, any) = iterations(fs, vr4);
        println!("{fs} Hz, BD VR4 {vr4:?}: edge {edge:?}, any {any:?} ({names:?})");
        for k in 0..7 {
            assert!(
                edge[k] <= EDGE_MAX,
                "{} at {fs} Hz: {} iterations at a gate edge",
                names[k],
                edge[k]
            );
            assert!(
                any[k] <= ANY_MAX,
                "{} at {fs} Hz: {} iterations",
                names[k],
                any[k]
            );
        }
    }
}

/// Extrapolated Newton start: mean iterations of the tonal voices with hits.
/// Measured: bass drum 3.1 without the extrapolation, 2.3–2.7 with it (48 and
/// 96 kHz, VR4 default and 300k).
#[test]
fn extrapolated_start_saves_iterations() {
    use sr1978drums::devices::m253;
    use sr1978drums::voices::tonal::{TonalDrum, TonalParams};
    let fs = 48_000.0;
    for name in ["bd", "cl", "lb", "cd"] {
        let p = TonalParams::by_name(name).unwrap();
        let mut d = TonalDrum::with_default_gate(fs, &p);
        let n = (1.0 * fs) as usize;
        let mut total = 0;
        for k in 0..n {
            let g = if k % 9600 < 960 { m253::V_ON } else { 0.0 };
            let _ = d.tick(g);
            total += d.voice.root.iter_last();
        }
        let mean = total as f64 / n as f64;
        println!("{name}: mean iterations {mean:.2}");
        assert!(mean < 2.8, "{name}: mean iterations {mean:.2}");
        assert_eq!(d.voice.root.nonconverged(), 0, "{name}");
    }
}

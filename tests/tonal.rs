// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `voices::tonal`: checks that do not need py78drums.
//!
//! * at rest every voice stays at its DC operating point (no power-on
//!   transient, output 0 V);
//! * during a hit the residuals of the root are at rounding level and the
//!   Newton always converges;
//! * pitch of the bass drum, zero crossings from 50 to 300 ms after a hit,
//!   against the same measurement on py78drums (77.872 Hz at VR4 148 kΩ);
//! * below the threshold the bass drum decays, above it self-oscillates with
//!   a bounded amplitude;
//! * `reset` after a hit returns to the DC point.
//!
//! The comparison with py78drums is `py_wrapper/tools/compare_tonal.py`.
//! Run with `--nocapture` to print the measurements.

#![deny(unused_must_use)]

use sr1978drums::devices::cd4011::Cd4011Gate;
use sr1978drums::voices::tonal::{TonalDrum, TonalParams, TwinTDrum};

const FS: f64 = 48_000.0;
const V_GATE: f64 = 4.85;

/// Gate of 20 ms from 10 ms, as the py78drums sequencer.
fn trigger(k: usize, fs: f64) -> f64 {
    let t = k as f64 / fs;
    if (0.01..0.03).contains(&t) {
        V_GATE
    } else {
        0.0
    }
}

fn bd(vr4: f64) -> TwinTDrum {
    let mut p = TonalParams::BD;
    p.vr4 = vr4;
    TwinTDrum::new(FS, &p, Cd4011Gate::VM_DEFAULT).unwrap()
}

#[test]
fn rest_is_the_dc_point() {
    for (name, p) in TonalParams::ALL {
        let mut d = TonalDrum::with_default_gate(FS, &p);
        let v_dc = d.voice.v_dc();
        let (mut y_max, mut dv_max): (f64, f64) = (0.0, 0.0);
        for _ in 0..(0.5 * FS) as usize {
            y_max = y_max.max(d.tick(0.0).abs());
            dv_max = dv_max.max((d.voice.v_out() - v_dc).abs());
        }
        println!("{name}: at rest max |out| = {y_max:.1e} V, max |V_n3 − V_dc| = {dv_max:.1e} V");
        // Rounding and the Newton tolerance (1e-12 V) move the state by a
        // few 1e-12 V around the DC point (py78drums BD: 3e-12 V after
        // 0.5 s), on V_dc ≈ 2.5 V.
        assert!(y_max < 1e-12 && dv_max < 1e-10, "{name}");
        assert_eq!(d.voice.root.nonconverged(), 0, "{name}");
    }
}

#[test]
fn hits_converge_with_small_residuals() {
    for fs in [48_000.0, 96_000.0] {
        for (name, p) in TonalParams::ALL {
            let mut v = TwinTDrum::new(fs, &p, Cd4011Gate::VM_DEFAULT).unwrap();
            let (mut kcl, mut port, mut law): (f64, f64, f64) = (0.0, 0.0, 0.0);
            for k in 0..(0.3 * fs) as usize {
                v.process_sample(trigger(k, fs));
                let r = v.root.residuals();
                kcl = kcl.max(r.kcl);
                port = port.max(r.port_voltage);
                law = law.max(r.law);
            }
            println!(
                "{name} {:.0} kHz: residuals KCL {kcl:.1e} A, port {port:.1e} V, law {law:.1e} A, iter_max {}",
                fs / 1e3,
                v.root.iter_max()
            );
            assert_eq!(v.root.nonconverged(), 0, "{name}");
            // Rounding level: the KCL comes from the leaf waves (volts) over
            // port resistances down to about 35 Ω (C5 of the bass drum at 96
            // kHz); port voltages up to 5 V. Law: the port currents come from
            // the last evaluation corrected to first order, rounding level
            // instead of exactly 0.
            assert!(kcl < 2e-14 && port < 3e-14 && law < 1e-16, "{name}");
        }
    }
}

/// Frequency from the zero crossings of V_n3 − V_dc between `t0` and `t1`.
fn frequency(v: &[f64], v_dc: f64, fs: f64, t0: f64, t1: f64) -> f64 {
    let (k0, k1) = ((t0 * fs) as usize, (t1 * fs) as usize);
    let mut first = None;
    let mut last = 0.0;
    let mut count = 0;
    for k in k0..k1 {
        let (a, b) = (v[k] - v_dc, v[k + 1] - v_dc);
        if a < 0.0 && b >= 0.0 {
            let t = (k as f64 + a / (a - b)) / fs;
            if first.is_none() {
                first = Some(t);
            } else {
                count += 1;
            }
            last = t;
        }
    }
    count as f64 / (last - first.unwrap())
}

#[test]
fn bass_drum_pitch() {
    let mut v = bd(TonalParams::BD.vr4);
    let n = (0.5 * FS) as usize;
    let out: Vec<f64> = (0..n).map(|k| v.process_sample(trigger(k, FS))).collect();
    let f = frequency(&out, v.v_dc(), FS, 0.05, 0.3);
    // Same measurement on py78drums v0.2.0-rc.2 (pywdf-ref 7cdf940, 48 kHz):
    // 77.8722119107 Hz.
    println!("bass drum, VR4 148 kΩ: {f:.6} Hz");
    assert!((f - 77.8722119107).abs() < 1e-6, "{f} Hz");
}

/// Envelope of |V_n3 − V_dc| over a window.
fn peak(v: &mut TwinTDrum, k0: usize, k1: usize) -> f64 {
    let v_dc = v.v_dc();
    (k0..k1)
        .map(|k| (v.process_sample(trigger(k, FS)) - v_dc).abs())
        .fold(0.0, f64::max)
}

#[test]
fn decay_below_and_self_oscillation_above_threshold() {
    let k = |t: f64| (t * FS) as usize;
    // Below the threshold (VR4 75 kΩ): the decay leaves almost nothing.
    let mut v = bd(75e3);
    let early = peak(&mut v, 0, k(0.1));
    let _ = peak(&mut v, k(0.1), k(0.5));
    let late = peak(&mut v, k(0.5), k(1.0));
    println!("VR4 75 kΩ: peak {early:.3} V, from 0.5 to 1 s {late:.2e} V");
    assert!(late < 1e-3 * early);
    // Above the threshold (VR4 300 kΩ): the oscillation stays, inside the rails.
    let mut v = bd(300e3);
    let mut lo: f64 = f64::INFINITY;
    let mut hi: f64 = f64::NEG_INFINITY;
    for i in 0..k(2.0) {
        let x = v.process_sample(trigger(i, FS));
        if i >= k(1.5) {
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    println!("VR4 300 kΩ: V_n3 from {lo:.3} to {hi:.3} V after 1.5 s");
    assert!(hi - lo > 1.0, "the oscillation died out");
    assert!(lo > -0.6 && hi < Cd4011Gate::VDD + 0.6, "outside the rails");
    assert_eq!(v.root.nonconverged(), 0);
}

#[test]
fn reset_returns_to_the_dc_point() {
    let mut d = TonalDrum::with_default_gate(FS, &TonalParams::BD);
    for k in 0..(0.05 * FS) as usize {
        d.tick(trigger(k, FS));
    }
    d.set_decay(200e3);
    d.reset();
    let mut y_max: f64 = 0.0;
    for _ in 0..1000 {
        y_max = y_max.max(d.tick(0.0).abs());
    }
    assert!(y_max < 1e-12, "{y_max}");
    assert_eq!(d.voice.vr4(), 200e3);
}

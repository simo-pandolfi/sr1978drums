// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `voices::noise::NoiseVoices` and the hi bongo with D6: checks without
//! running py78drums.
//!
//! * at rest, without noise, everything stays at exactly 0;
//! * every voice converges, with small residuals in the three nonlinear
//!   roots;
//! * long cymbal without noise: ENV peak and time above 0.5 V (48 kHz, 17 ms
//!   gate), and snare without noise: V_C27 peak and the HB line during the
//!   gate, against the values of this model in version 0.2.0. Up to 0.1.1
//!   the references were py78drums, whose TR2 is a current source: they
//!   differ by less than 0.02 % (ENV 0.630871 V, 0.8105 s; V_C27 2.983445 V);
//! * a snare roll does not change the attack of the cymbals;
//! * a snare hit triggers the hi bongo through D6, an idle snare does not.
//!
//! Run with `--nocapture` to print the measurements.

#![deny(unused_must_use)]

use sr1978drums::voices::noise::NoiseVoices;
use sr1978drums::voices::tonal::TonalDrumD6;

const FS: f64 = 48_000.0;
const V_GATE: f64 = 4.85;

fn nv() -> NoiseVoices {
    NoiseVoices::new(FS, NoiseVoices::VR9_POS_DEFAULT)
}

/// Deterministic unit-variance noise (sum of 12 uniforms minus 6).
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut u = move || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        ((s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64) / ((1u64 << 53) as f64)
    };
    (0..n)
        .map(|_| (0..12).map(|_| u()).sum::<f64>() - 6.0)
        .collect()
}

#[test]
fn rest_without_noise_is_zero() {
    let mut v = nv();
    for _ in 0..(0.2 * FS) as usize {
        assert_eq!(v.tick(0.0, 0.0, 0.0, 0.0, 0.0, None), 0.0);
    }
    assert_eq!(
        (v.v_env(), v.v_c27(), v.ic3(), v.ic4()),
        (0.0, 0.0, 0.0, 0.0)
    );
    assert_eq!(v.nonconverged(), 0);
}

#[test]
fn voices_converge_with_small_residuals() {
    let n = (0.5 * FS) as usize;
    let nz = noise(n, 7);
    let gate = |k: usize| {
        if (480..1296).contains(&k) {
            V_GATE
        } else {
            0.0
        }
    };
    for voice in 0..4 {
        let mut v = nv();
        let (mut kcl_sd, mut kcl_m, mut kcl_b): (f64, f64, f64) = (0.0, 0.0, 0.0);
        for (k, &x) in nz.iter().enumerate() {
            let mut g = [0.0; 4];
            g[voice] = gate(k);
            v.tick(g[0], g[1], g[2], g[3], x, None);
            kcl_sd = kcl_sd.max(v.sd.junction().kcl_residual(v.sd.i_ports()));
            kcl_m = kcl_m.max(v.maracas.residuals().kcl);
            kcl_b = kcl_b.max(v.bases.residuals().kcl);
        }
        println!(
            "{}: KCL snare {kcl_sd:.1e} A, maracas {kcl_m:.1e} A, bases {kcl_b:.1e} A; iter_max {}",
            ["sd", "lc", "sc", "mr"][voice],
            v.iter_max()
        );
        assert_eq!(v.nonconverged(), 0);
        assert!(
            kcl_sd < 1e-13 && kcl_m < 1e-13 && kcl_b < 1e-13,
            "KCL residual too large"
        );
    }
}

#[test]
fn long_cymbal_envelope() {
    let mut v = nv();
    let gate_end = (0.017 * FS) as usize;
    let (mut env_max, mut above): (f64, usize) = (0.0, 0);
    for k in 0..(1.2 * FS) as usize {
        let g = if k < gate_end { V_GATE } else { 0.0 };
        v.tick(0.0, g, 0.0, 0.0, 0.0, None);
        env_max = env_max.max(v.v_env());
        if v.v_env() > 0.5 {
            above += 1;
        }
    }
    let t = above as f64 / FS;
    println!("long cymbal: ENV peak {env_max:.15} V, above 0.5 V for {t} s");
    assert!((env_max - 0.630856372720643).abs() < 1e-9);
    assert_eq!(above, 38_897);
}

#[test]
fn snare_front_end_and_hb_line() {
    let mut v = nv();
    let (mut c27_max, mut line) = (0.0_f64, (0.0, 0.0));
    let gate_end = (0.017 * FS) as usize;
    for k in 0..(0.2 * FS) as usize {
        let g = if k < gate_end { V_GATE } else { 0.0 };
        v.tick(g, 0.0, 0.0, 0.0, 0.0, None);
        c27_max = c27_max.max(v.v_c27());
        if k == 99 {
            line = v.hb_line();
        }
    }
    println!("snare: V_C27 peak {c27_max:.15} V; HB line after 100 samples {line:?}");
    assert!((c27_max - 2.982935024881086).abs() < 1e-9);
    assert!((line.0 - 4.818853450795904).abs() < 1e-9);
    assert!((line.1 - 344.5444423826315).abs() < 1e-6);
}

/// Long and short cymbal together, without noise, one step after four snare
/// hits: the peak is not above the one without the snare (up to version
/// 0.1.1 it was 7 times higher at 160 BPM). An ngspice simulation of the
/// circuit gives 20 mV in both cases at 160 BPM.
#[test]
fn a_snare_roll_does_not_change_the_cymbal_attack() {
    let peak = |bpm: f64, roll: bool| {
        let step = (15.0 / bpm * FS) as usize;
        let mut v = nv();
        let mut p = 0.0_f64;
        for k in 0..4 * step + 1920 {
            let on = |b: bool| if b { V_GATE } else { 0.0 };
            let sd = on(roll && k < 4 * step && k % step < step / 2);
            let cy = on(k >= 4 * step);
            let y = v.tick(sd, cy, cy, 0.0, 0.0, None);
            if k >= 4 * step {
                p = p.max(y.abs());
            }
        }
        p
    };
    for bpm in [100.0, 160.0, 200.0] {
        let (roll, alone) = (peak(bpm, true), peak(bpm, false));
        println!("{bpm} BPM: after a roll {roll:.4} V, alone {alone:.4} V");
        assert!((0.018..0.025).contains(&alone));
        assert!(roll < 1.02 * alone);
    }
}

/// The snare drives the hi bongo line through D6 (py78drums C13): a snare
/// hit alone makes the hi bongo sound, an idle snare line does not.
#[test]
fn snare_triggers_hi_bongo() {
    let n = (0.3 * FS) as usize;
    let mut v = nv();
    let mut hb = TonalDrumD6::hi_bongo(FS);
    let mut hb_alone = TonalDrumD6::hi_bongo(FS);
    let (mut peak, mut peak_alone): (f64, f64) = (0.0, 0.0);
    for k in 0..n {
        let g = if (480..1296).contains(&k) {
            V_GATE
        } else {
            0.0
        };
        v.tick(g, 0.0, 0.0, 0.0, 0.0, Some(hb.voice.i_d6()));
        peak = peak.max(hb.tick(0.0, Some(v.hb_line())).abs());
        peak_alone = peak_alone.max(hb_alone.tick(0.0, None).abs());
    }
    println!("hi bongo driven by the snare: peak {peak:.4} V; idle line: {peak_alone:.1e} V");
    assert!(peak > 0.01, "the snare did not trigger the hi bongo");
    assert!(peak_alone < 1e-12);
    assert_eq!(v.nonconverged() + hb.voice.root.nonconverged(), 0);
}

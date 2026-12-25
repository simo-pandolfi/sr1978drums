// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `machine::Machine`, `NoiseGenerator` and VR8. The machine is the assembly
//! of voices already compared with py78drums: here it is checked against the
//! same voices driven one by one, bit for bit. Run with `--nocapture` to print
//! the measurements.

#![deny(unused_must_use)]

use sr1978drums::devices::m253;
use sr1978drums::machine::{
    Gates, Machine, STEM_NAMES, STEM_NOISE, TonalVoice, Trigger, Trimmers, bus_load_gains,
};
use sr1978drums::voices::noise::NoiseVoices;
use sr1978drums::voices::noise::source::{self, NoiseGenerator};
use sr1978drums::voices::tonal::{TonalDrum, TonalDrumD6, TonalParams};

const FS: f64 = 48_000.0;

/// Gates of a short pattern: every line hit at its own steps (8th notes at
/// 150 BPM, 20 ms gates), so that voices overlap.
fn pattern(n: usize, fs: f64) -> Vec<Gates> {
    let step = (0.1 * fs) as usize;
    let hit = (0.02 * fs) as usize;
    let lines: [(Trigger, &[usize]); 9] = [
        (Trigger::Bd, &[0, 4, 8]),
        (Trigger::Sd, &[2, 6]),
        (Trigger::Hb, &[3, 7]),
        (Trigger::Lb, &[1, 5]),
        (Trigger::Cd, &[5, 9]),
        (Trigger::Lc, &[0]),
        (Trigger::Sc, &[2, 4, 6, 8]),
        (Trigger::Mr, &[1, 3, 5, 7, 9]),
        (Trigger::Cl, &[0, 3, 6, 9]),
    ];
    (0..n)
        .map(|k| {
            let mut g = [false; 9];
            for (t, steps) in lines {
                g[t as usize] = steps.iter().any(|&s| k >= s * step && k < s * step + hit);
            }
            g
        })
        .collect()
}

fn trimmers() -> Trimmers {
    Trimmers {
        vr4: [120e3, 140e3, 100e3, 160e3, 130e3],
        vr8: 0.6,
        vr9: 0.7,
    }
}

#[test]
fn names_round_trip() {
    for t in Trigger::ALL {
        assert_eq!(Trigger::by_name(t.name()), Some(t));
    }
    for v in TonalVoice::ALL {
        assert_eq!(TonalVoice::by_name(v.name()), Some(v));
        assert_eq!(STEM_NAMES[v as usize], v.name());
    }
    assert_eq!(STEM_NAMES[STEM_NOISE], "noise");
}

/// Against py78drums `bus_load_gains` (values computed with pe78 at
/// `v0.2.0-rc.2`).
#[test]
fn bus_load_gains_as_py78drums() {
    let cases = [
        (
            80e3 / 220e3, // the py78drums default
            0.8986810854515134,
            0.8916064480266815,
        ),
        (25.0 / 220.0, 0.9053598566028912, 0.8328332618945565),
        (0.0, 0.918997469895325, 0.7128222649211401),
        (0.5, 0.8980942297511911, 0.8967707781895183),
        (1.0, 0.918997469895325, 0.7128222649211401),
    ];
    for (pos, gn, gt) in cases {
        let (n, t) = bus_load_gains(pos);
        assert!(
            (n - gn).abs() < 1e-15 && (t - gt).abs() < 1e-15,
            "{pos}: {n} {t}"
        );
    }
}

/// Without idle skipping, the machine is the voices driven one by one in the
/// order of the py78drums sequencer, bit for bit, with non-default trimmers.
#[test]
fn machine_equals_voices_one_by_one() {
    let n = (1.2 * FS) as usize;
    let gates = pattern(n, FS);
    let tr = trimmers();
    let mut m = Machine::with_trimmers(FS, tr, 7);
    m.set_idle_skip(false);

    let mut tonal: Vec<TonalDrum> = [
        TonalParams::BD,
        TonalParams::CL,
        TonalParams::LB,
        TonalParams::CD,
    ]
    .iter()
    .map(|p| TonalDrum::with_default_gate(FS, p))
    .collect();
    for (k, d) in tonal.iter_mut().enumerate() {
        d.set_decay(tr.vr4[k]);
    }
    let mut hb = TonalDrumD6::hi_bongo(FS);
    hb.set_decay(tr.vr4[TonalVoice::Hb as usize]);
    let mut nv = NoiseVoices::new(FS, tr.vr9);
    nv.set_vr8(tr.vr8);
    let mut rng = NoiseGenerator::new(7);
    let (gn, gt) = bus_load_gains(tr.vr9);

    let v = |g: &Gates, t: Trigger| if g[t as usize] { m253::V_ON } else { 0.0 };
    for g in &gates {
        let out = m.tick(g);
        let bd = tonal[0].tick(v(g, Trigger::Bd));
        let cl = tonal[1].tick(v(g, Trigger::Cl));
        let lb = tonal[2].tick(v(g, Trigger::Lb));
        let cd = tonal[3].tick(v(g, Trigger::Cd));
        let noise = nv.tick(
            v(g, Trigger::Sd),
            v(g, Trigger::Lc),
            v(g, Trigger::Sc),
            v(g, Trigger::Mr),
            rng.sample(),
            Some(hb.voice.i_d6()),
        );
        let h = hb.tick(v(g, Trigger::Hb), Some(nv.hb_line()));
        let expect = bd * gt + cl * gt + lb * gt + cd * gt + noise * gn + h * gt;
        assert_eq!(out.to_bits(), expect.to_bits());
        assert_eq!(*m.stems(), [bd, cl, lb, cd, h, noise]);
    }
    println!(
        "pattern 1.2 s: iter_max {}, nonconverged {}",
        m.iter_max(),
        m.nonconverged()
    );
    assert_eq!(m.nonconverged(), 0);
}

#[test]
fn rest_is_silent() {
    let mut m = Machine::new(FS);
    let idle = [false; 9];
    let mut peak: f64 = 0.0;
    for _ in 0..(0.5 * FS) as usize {
        peak = peak.max(m.tick_with_noise(&idle, 0.0).abs());
    }
    let mut peak_noise: f64 = 0.0;
    for _ in 0..(0.5 * FS) as usize {
        peak_noise = peak_noise.max(m.tick(&idle).abs());
    }
    println!("rest: peak {peak:.1e} V without noise, {peak_noise:.1e} V with noise");
    assert!(peak < 1e-9);
    assert!(peak_noise < 1e-6);
}

/// `set_sample_rate` rebuilds at rest with the same trimmers: the result is
/// the machine built at the new rate, bit for bit.
#[test]
fn set_sample_rate_keeps_trimmers() {
    let tr = trimmers();
    let mut m = Machine::with_trimmers(FS, tr, 3);
    m.set_idle_skip(false);
    for g in pattern((0.3 * FS) as usize, FS) {
        m.tick(&g);
    }
    m.set_sample_rate(96_000.0);
    assert_eq!(m.trimmers(), tr);
    assert_eq!(m.sample_rate(), 96_000.0);
    let mut fresh = Machine::with_trimmers(96_000.0, tr, 3);
    fresh.set_idle_skip(false);
    for (k, g) in pattern((0.5 * 96_000.0) as usize, 96_000.0)
        .iter()
        .enumerate()
    {
        let x = (k as f64 * 0.37).sin();
        assert_eq!(
            m.tick_with_noise(g, x).to_bits(),
            fresh.tick_with_noise(g, x).to_bits()
        );
    }
}

/// VR8: a change at rest equals the value set at construction; the level of
/// each voice against the default.
#[test]
fn vr8_level() {
    assert!((source::vr8_resistance(source::VR8_POS_DEFAULT) - 9e3).abs() < 1e-6);
    for end in [0.0, 1.0] {
        assert_eq!(source::vr8_resistance(end), source::VR8_MIN);
    }

    // Change at rest (no noise yet) = value set before the first tick.
    let hit = |k: usize| {
        if (480..1440).contains(&k) {
            NoiseVoices::V_ON
        } else {
            0.0
        }
    };
    let mut a = NoiseVoices::new(FS, NoiseVoices::VR9_POS_DEFAULT);
    let mut b = NoiseVoices::new(FS, NoiseVoices::VR9_POS_DEFAULT);
    a.set_vr8(0.3);
    for _ in 0..400 {
        a.tick(0.0, 0.0, 0.0, 0.0, 0.0, None);
        b.tick(0.0, 0.0, 0.0, 0.0, 0.0, None);
    }
    b.set_vr8(0.3);
    let mut rng2 = NoiseGenerator::new(2);
    for k in 0..4800 {
        let x = rng2.sample();
        let ya = a.tick(hit(k), 0.0, 0.0, 0.0, x, None);
        let yb = b.tick(hit(k), 0.0, 0.0, 0.0, x, None);
        assert_eq!(ya.to_bits(), yb.to_bits(), "{k}");
    }

    // Level against the default (dB; one hit per voice, 48 kHz, 0.4 s, 64
    // seeds) in version 0.2.0: SD, LC, SC, MR.
    let reference = [
        (0.1, [-11.02, -18.90, -18.29, -18.35]),
        (0.3, [-9.52, -13.28, -12.71, -12.79]),
        (0.6, [-6.03, -8.01, -7.48, -7.58]),
        (1.0, [3.70, 5.66, 4.96, 5.16]),
    ];
    let n = (0.4 * FS) as usize;
    let rms = |pos: f64, voice: usize| {
        let mut acc = 0.0;
        for seed in 1..=8u64 {
            let mut nv = NoiseVoices::new(FS, NoiseVoices::VR9_POS_DEFAULT);
            nv.set_vr8(pos);
            let mut rng = NoiseGenerator::new(seed);
            let mut s = 0.0;
            for k in 0..n {
                let mut g = [0.0; 4];
                g[voice] = hit(k);
                let y = nv.tick(g[0], g[1], g[2], g[3], rng.sample(), None);
                s += y * y;
            }
            acc += s / n as f64;
        }
        (acc / 8.0).sqrt()
    };
    let base: Vec<f64> = (0..4).map(|v| rms(source::VR8_POS_DEFAULT, v)).collect();
    for (pos, db_ref) in reference {
        let db: Vec<f64> = (0..4)
            .map(|v| 20.0 * (rms(pos, v) / base[v]).log10())
            .collect();
        println!("VR8 {pos}: {db:.2?} dB (reference {db_ref:?})");
        for v in 0..4 {
            assert!(
                (db[v] - db_ref[v]).abs() < 0.3,
                "VR8 {pos}, voice {v}: {} dB",
                db[v]
            );
        }
    }
}

#[test]
fn noise_generator_statistics() {
    let n = 1_000_000;
    let mut g = NoiseGenerator::new(11);
    let x: Vec<f64> = (0..n).map(|_| g.sample()).collect();
    let mean = x.iter().sum::<f64>() / n as f64;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let lag1 = x
        .windows(2)
        .map(|w| (w[0] - mean) * (w[1] - mean))
        .sum::<f64>()
        / n as f64
        / var;
    let max = x.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let kurt = x
        .iter()
        .map(|v| ((v - mean) / var.sqrt()).powi(4))
        .sum::<f64>()
        / n as f64;
    println!(
        "noise: mean {mean:.1e}, var {var:.4}, lag-1 {lag1:.1e}, max |x| {max:.3}, kurtosis {kurt:.3}"
    );
    assert!(mean.abs() < 5e-3);
    assert!((var - 1.0).abs() < 5e-3);
    assert!(lag1.abs() < 5e-3);
    assert!(max <= 2.0 * 3.0_f64.sqrt());
    // Irwin–Hall n = 4: excess kurtosis −0.3 (Gaussian 0).
    assert!((kurt - 2.7).abs() < 0.02);
    // Deterministic.
    let mut a = NoiseGenerator::new(5);
    let mut b = NoiseGenerator::new(5);
    let mut c = NoiseGenerator::new(6);
    let (xa, xb, xc) = (a.sample(), b.sample(), c.sample());
    assert_eq!(xa.to_bits(), xb.to_bits());
    assert_ne!(xa.to_bits(), xc.to_bits());
}

/// Idle voices: against a machine that computes every voice, on a rhythm
/// followed by a silence: the four tonal voices without D6 within 1e-7 V; the
/// energy of the two seconds with hits within 0.01 dB (no bound on the sample
/// difference); the tonal voices sleep (the noise section sleeps only after
/// seconds of silence, see the next test); no non-converged sample. Shorter in
/// debug builds.
#[test]
fn idle_skip_against_full_computation() {
    let (rates, seconds): (&[f64], f64) = if cfg!(debug_assertions) {
        (&[48_000.0], 3.0)
    } else {
        (&[48_000.0, 96_000.0], 4.0)
    };
    for &fs in rates {
        let n = (seconds * fs) as usize;
        let hits = pattern((1.2 * fs) as usize, fs);
        let gates: Vec<Gates> = (0..n)
            .map(|k| if k < hits.len() { hits[k] } else { [false; 9] })
            .collect();
        let mut a = Machine::with_trimmers(fs, Trimmers::default(), 5);
        let mut b = Machine::with_trimmers(fs, Trimmers::default(), 5);
        b.set_idle_skip(false);
        let w = fs as usize;
        let (mut ea, mut eb) = (vec![0.0; n / w], vec![0.0; n / w]);
        let mut d_tonal: f64 = 0.0;
        let mut asleep = [0usize; 6];
        for (k, g) in gates.iter().enumerate() {
            let ya = a.tick(g);
            let yb = b.tick(g);
            ea[k / w] += ya * ya;
            eb[k / w] += yb * yb;
            for i in 0..4 {
                d_tonal = d_tonal.max((a.stems()[i] - b.stems()[i]).abs());
            }
            for (i, awake) in a.awake().iter().enumerate() {
                asleep[i] += usize::from(!awake);
            }
        }
        let db: Vec<f64> = ea
            .iter()
            .zip(&eb)
            .map(|(x, y)| 10.0 * (x / y).log10())
            .collect();
        println!(
            "{fs} Hz: tonal (no D6) max diff {d_tonal:.1e} V; energy per second {db:.5?} dB; asleep % {:?}",
            asleep.map(|s| 100 * s / n)
        );
        assert!(d_tonal < 1e-7);
        assert!(
            db.iter().take(2).all(|d| d.abs() < 0.01),
            "energy of the hits"
        );
        assert!(
            asleep[..5].iter().all(|&s| s > 0),
            "the tonal voices sleep after the hits"
        );
        assert_eq!(a.nonconverged(), 0);
    }
}

/// An idle machine sleeps after 10 ms, one voice per sample; the noise
/// section after a long cymbal sleeps once its hold capacitors are below
/// 1e-3 V (about 6.5 s);
/// a self-oscillating bass drum never sleeps.
#[test]
fn idle_machine_sleeps_and_self_oscillation_does_not() {
    let mut m = Machine::new(FS);
    let mut before = m.awake();
    for _ in 0..(0.1 * FS) as usize {
        m.tick(&[false; 9]);
        let now = m.awake();
        let fell_asleep = before.iter().zip(&now).filter(|(b, n)| **b && !**n).count();
        assert!(
            fell_asleep <= 1,
            "at most one voice goes to sleep per sample"
        );
        before = now;
    }
    assert_eq!(m.awake(), [false; 6]);
    if !cfg!(debug_assertions) {
        let mut m = Machine::new(FS);
        let mut g = [false; 9];
        let mut slept_at = None;
        for k in 0..(8.0 * FS) as usize {
            g[Trigger::Lc as usize] = k < 960;
            m.tick(&g);
            if slept_at.is_none() && !m.awake()[STEM_NOISE] {
                slept_at = Some(k as f64 / FS);
            }
        }
        println!("noise section asleep {slept_at:?} s after a long cymbal");
        assert!(slept_at.is_some_and(|t| t > 1.0 && t < 8.0));
    }
    // Bass drum in self-oscillation (VR4 above about 189 kOhm).
    let mut tr = Trimmers::default();
    tr.vr4[TonalVoice::Bd as usize] = 300e3;
    let mut m = Machine::with_trimmers(FS, tr, 1);
    let mut g = [false; 9];
    for k in 0..(1.0 * FS) as usize {
        g[Trigger::Bd as usize] = k < 960;
        m.tick(&g);
    }
    assert!(m.awake()[TonalVoice::Bd as usize]);
    assert!(m.stems()[TonalVoice::Bd as usize].abs() > 0.0);
}

/// A snare hit wakes the sleeping hi bongo through D6, and it sounds as in a
/// machine that computes every voice.
#[test]
fn snare_wakes_hi_bongo() {
    let n = (0.5 * FS) as usize;
    let mut a = Machine::new(FS);
    let mut b = Machine::new(FS);
    b.set_idle_skip(false);
    let (mut pa, mut pb): (f64, f64) = (0.0, 0.0);
    let mut g = [false; 9];
    for k in 0..n {
        g[Trigger::Sd as usize] = (12_000..12_960).contains(&k);
        if k == 11_999 {
            assert!(
                !a.awake()[TonalVoice::Hb as usize],
                "hi bongo asleep before the snare"
            );
        }
        a.tick_with_noise(&g, 0.0);
        b.tick_with_noise(&g, 0.0);
        pa = pa.max(a.stems()[TonalVoice::Hb as usize].abs());
        pb = pb.max(b.stems()[TonalVoice::Hb as usize].abs());
    }
    println!("hi bongo peak through D6: {pa:.5} V (full computation {pb:.5} V)");
    assert!(pa > 0.01);
    assert!((pa - pb).abs() < 1e-3 * pb);
}

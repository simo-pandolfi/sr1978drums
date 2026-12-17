// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rank-one updates of the junction matrices.
//!
//! The maracas root updates its matrices with a Sherman–Morrison correction
//! when one leaf changes, and recomputes them after [`RANK_ONE_MAX`] updates
//! in a row or when two leaves change together. The updated matrices must stay
//! close to the recomputed ones, the counters must follow that rule, and the
//! noise voices must stay close to the voices that recompute at every change.

#![deny(unused_must_use)]

use sr1978drums::devices::m253;
use sr1978drums::voices::noise::NoiseVoices;
use sr1978drums::voices::noise::maracas::{MaracasRoot, RANK_ONE_MAX, maracas_root};
use sr1978drums::voices::noise::source::NoiseGenerator;

/// Largest |x − y| over a matrix, over the largest |y|.
fn rel_diff<const R: usize, const C: usize>(x: &[[f64; C]; R], y: &[[f64; C]; R]) -> f64 {
    let mut d: f64 = 0.0;
    let mut m: f64 = 0.0;
    for r in 0..R {
        for c in 0..C {
            d = d.max((x[r][c] - y[r][c]).abs());
            m = m.max(y[r][c].abs());
        }
    }
    d / m
}

/// Worst relative difference of the four matrices of two roots.
fn worst_matrix_diff(a: &MaracasRoot, b: &MaracasRoot) -> f64 {
    let (ja, jb) = (a.junction(), b.junction());
    rel_diff(ja.kb(), jb.kb())
        .max(rel_diff(ja.ki(), jb.ki()))
        .max(rel_diff(ja.h(), jb.h()))
        .max(rel_diff(ja.z(), jb.z()))
}

/// Set the ENV-branch leaf (5) and optionally the M253 leaf (0) of a root,
/// then apply the change.
fn change(root: &mut MaracasRoot, r_env: f64, r_src: Option<f64>) {
    let _ = root.leaves.5.set_resistance(r_env);
    if let Some(r) = r_src {
        let _ = root.leaves.0.set_resistance(r);
    }
    root.refresh_now();
}

/// ENV-branch resistance of step `n`: a deterministic walk over the range
/// R46 + R_th takes (about 10 kΩ to 60 kΩ), never the same value twice in a
/// row.
fn r_env(n: usize) -> f64 {
    let x = (n as f64 * 0.618_033_988_749_895).fract();
    10e3 + 50e3 * x
}

/// Updated matrices against the recomputed ones over many changes, with the
/// M253 leaf switching now and then (alone and together with leaf 5); and
/// the counters of updates and recomputations.
#[test]
fn matrices_track_the_recomputation() {
    for fs in [48_000.0, 96_000.0] {
        let mut upd = maracas_root(fs);
        let mut full = maracas_root(fs);
        full.set_rank_one_max(0);
        let mut worst: f64 = 0.0;
        let mut on = false;
        for n in 1..=5000usize {
            // Every 701 steps the M253 output switches with leaf 5; every
            // 1009 steps it switches alone.
            let both = n % 701 == 0;
            let alone = n % 1009 == 0;
            if both || alone {
                on = !on;
            }
            let r_src = if both || alone {
                Some(if on { m253::R_ON } else { m253::R_OFF })
            } else {
                None
            };
            let r5 = if alone { r_env(n - 1) } else { r_env(n) };
            change(&mut upd, r5, r_src);
            change(&mut full, r5, r_src);
            worst = worst.max(worst_matrix_diff(&upd, &full));
        }
        println!("fs {fs}: worst relative matrix difference {worst:.2e}");
        assert!(worst < 1e-11, "fs {fs}: {worst:.2e}");
        assert_eq!(full.junction().rank_one_updates(), 0);
        assert_eq!(full.junction().computations(), 5001);
        let u = upd.junction().rank_one_updates();
        let c = upd.junction().computations();
        // Every change is one update or one recomputation; the construction
        // is one more computation.
        assert_eq!(u + c, 5001, "fs {fs}: {u} updates, {c} computations");
        // At most RANK_ONE_MAX updates between recomputations; the joint
        // changes (7 of them) always recompute.
        let recomputed = c - 1;
        let by_limit = 5000 / (RANK_ONE_MAX as u64 + 1);
        assert!(recomputed >= by_limit, "fs {fs}: {c}");
        assert!(recomputed <= by_limit + 7, "fs {fs}: {c}");
    }
}

/// Exact counts on changes of leaf 5 alone: RANK_ONE_MAX updates, then one
/// recomputation, and so on; a joint change recomputes at once.
#[test]
fn counters_follow_the_limit() {
    let mut root = maracas_root(48_000.0);
    let m = RANK_ONE_MAX as usize;
    let steps = 3 * (m + 1) + 5;
    for n in 1..=steps {
        change(&mut root, r_env(n), None);
    }
    let j = root.junction();
    assert_eq!(j.computations(), 1 + 3);
    assert_eq!(j.rank_one_updates(), (steps - 3) as u64);
    change(&mut root, r_env(steps + 1), Some(m253::R_ON));
    assert_eq!(root.junction().computations(), 1 + 4);
    // The same resistances again: nothing to do.
    change(&mut root, r_env(steps + 1), Some(m253::R_ON));
    assert_eq!(root.junction().computations(), 1 + 4);
    assert_eq!(root.junction().rank_one_updates(), (steps - 3) as u64);
}

/// The noise voices with the rank-one updates against the voices that
/// recompute at every change: long and short cymbal, maracas, all four; hits
/// every 0.25 s, 1 s, 48 and 96 kHz. Output and V_C26 within 1e-10 of their
/// peak (measured: within 3e-12 over 3 s).
#[test]
fn noise_voices_track_the_recomputation() {
    for fs in [48_000.0, 96_000.0] {
        let n = fs as usize;
        let period = (0.25 * fs) as usize;
        let hit = (0.02 * fs) as usize;
        for (name, lines) in [
            ("lc", [false, true, false, false]),
            ("sc", [false, false, true, false]),
            ("mr", [false, false, false, true]),
            ("all", [true, true, true, true]),
        ] {
            let mut upd = NoiseVoices::new(fs, 0.5);
            let mut full = NoiseVoices::new(fs, 0.5);
            full.maracas.set_rank_one_max(0);
            let mut g = NoiseGenerator::new(1978);
            let (mut e_y, mut p_y, mut e_c, mut p_c): (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0);
            for k in 0..n {
                let on = k % period < hit;
                let v = |i: usize| if on && lines[i] { m253::V_ON } else { 0.0 };
                let x = g.sample();
                let ya = upd.tick(v(0), v(1), v(2), v(3), x, None);
                let yb = full.tick(v(0), v(1), v(2), v(3), x, None);
                e_y = e_y.max((ya - yb).abs());
                p_y = p_y.max(yb.abs());
                e_c = e_c.max((upd.v_c26() - full.v_c26()).abs());
                p_c = p_c.max(full.v_c26().abs());
            }
            println!(
                "fs {fs} {name}: output {:.2e}, v_c26 {:.2e} of the peak; {} updates",
                e_y / p_y,
                e_c / p_c,
                upd.maracas.junction().rank_one_updates()
            );
            assert!(
                e_y <= 1e-10 * p_y,
                "fs {fs} {name}: output {:.2e}",
                e_y / p_y
            );
            assert!(
                e_c <= 1e-10 * p_c,
                "fs {fs} {name}: v_c26 {:.2e}",
                e_c / p_c
            );
            assert_eq!(upd.nonconverged(), 0);
            assert_eq!(full.maracas.junction().rank_one_updates(), 0);
            assert!(
                upd.maracas.junction().rank_one_updates() > 0,
                "fs {fs} {name}"
            );
        }
    }
}

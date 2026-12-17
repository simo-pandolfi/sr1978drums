// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `voices::noise::Collectors`: checks that do not need py78drums.
//!
//! * the same tree under an srwdf `RootRTypeAdaptor` with the parallel
//!   scattering matrix (the structure of py78drums), to measure the cost in
//!   accuracy of the O(N) root chosen for speed;
//! * DC steady state against the resistive network (inductors are shorts,
//!   capacitors are open);
//! * KCL at the wiper W;
//! * VR9 change and reset.
//!
//! The comparison with py78drums itself is `py_wrapper/tools/compare_collectors.py`.
//! Run with `--nocapture` to print the error metrics.

#![deny(unused_must_use)]

use sr1978drums::voices::noise::Collectors;
use sr1978drums::voices::noise::collectors::Branches;
use srwdf::adaptors::rtype::RootRTypeAdaptor;
use srwdf::node::{WdfNode, WdfRoot, wave_to_current};

const FS: f64 = 96_000.0;

/// Parallel junction of N ports, root variant: `S[i][j] = 2·G[j]/Gt − δ(i,j)`
/// (py78drums `_par_scatter`). The return value is ignored by roots.
#[allow(clippy::needless_range_loop)]
fn parallel_scatter<const N: usize>(rp: &[f64; N], s: &mut [[f64; N]; N]) -> f64 {
    let mut g = [0.0; N];
    let mut gt = 0.0;
    for j in 0..N {
        g[j] = 1.0 / rp[j];
        gt += g[j];
    }
    for i in 0..N {
        for j in 0..N {
            let delta = if i == j { 1.0 } else { 0.0 };
            s[i][j] = 2.0 * g[j] / gt - delta;
        }
    }
    0.0
}

type ScatterFn = fn(&[f64; 3], &mut [[f64; 3]; 3]) -> f64;

/// Collector currents of a few voice hits: decaying envelopes of about 1 mA
/// with a deterministic noise-like modulation, TR4 starting later.
fn test_currents(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut noise = move || {
        // xorshift64*, mapped to [-1, 1)
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
        (x as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut ic3 = Vec::with_capacity(n);
    let mut ic4 = Vec::with_capacity(n);
    for k in 0..n {
        let t = k as f64 / FS;
        let env3 = 1e-3 * (-t / 0.05).exp();
        let t4 = t - 0.02;
        let env4 = if t4 >= 0.0 {
            0.8e-3 * (-t4 / 0.3).exp()
        } else {
            0.0
        };
        ic3.push(env3 * (1.0 + 0.5 * noise()));
        ic4.push(env4 * (1.0 + 0.5 * noise()));
    }
    (ic3, ic4)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn peak(a: &[f64]) -> f64 {
    a.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

/// `Collectors` (O(N) parallel root) against the same branches under a
/// `RootRTypeAdaptor` with the parallel scattering matrix, with a VR9 change
/// mid-run. Expected: relative difference ~1e-15 (rounding only).
#[test]
fn matches_rtype_root() {
    let n = (0.4 * FS) as usize;
    let (ic3, ic4) = test_currents(n);
    let mut fast = Collectors::new(FS, Collectors::VR9_POS_DEFAULT);
    let mut slow: RootRTypeAdaptor<Branches, ScatterFn, 3> = RootRTypeAdaptor::new(
        Collectors::branches(FS, Collectors::VR9_POS_DEFAULT),
        parallel_scatter::<3>,
    );
    let new_pos = 0.7;
    let (mut out_f, mut out_s) = (Vec::new(), Vec::new());
    let (mut c3_f, mut c3_s) = (Vec::new(), Vec::new());
    let (mut c4_f, mut c4_s) = (Vec::new(), Vec::new());
    for k in 0..n {
        if k == n / 2 {
            fast.set_vr9(new_pos);
            let p = &mut slow.ports;
            let a = p.0.p1.set_resistance(new_pos * Collectors::VR9);
            let b = p.1.p1.set_resistance((1.0 - new_pos) * Collectors::VR9);
            if a || b {
                slow.request_refresh();
            }
        }
        out_f.push(fast.tick(ic3[k], ic4[k]));
        c3_f.push(fast.v_col3());
        c4_f.push(fast.v_col4());
        let p = &mut slow.ports;
        p.0.p2.p1.p1.set_voltage(-ic3[k] * Collectors::R53);
        p.1.p2.p1.set_voltage(-ic4[k] * Collectors::R54);
        slow.cycle();
        let p = &slow.ports;
        out_s.push(-p.2.p2.p2.wave_to_voltage());
        c3_s.push(p.0.p2.p2.wave_to_voltage());
        c4_s.push(p.1.p2.p1.wave_to_voltage());
    }
    for (name, a, b) in [
        ("v_out", &out_f, &out_s),
        ("v_col3", &c3_f, &c3_s),
        ("v_col4", &c4_f, &c4_s),
    ] {
        let rel = max_abs_diff(a, b) / peak(b);
        println!("{name}: peak {:.3e} V, max rel diff {rel:.3e}", peak(b));
        assert!(peak(b) > 0.0, "{name}: no signal");
        assert!(rel < 1e-12, "{name}: relative difference {rel:e}");
    }
}

/// Constant Ic3, no Ic4: after the transients, inductors are shorts (their
/// series resistance remains) and capacitors are open, so `v_out` = 0 and
/// the collector voltages follow the resistive network.
#[test]
fn dc_steady_state() {
    let ic = 1e-3;
    let pos = Collectors::VR9_POS_DEFAULT;
    let mut c = Collectors::new(FS, pos);
    for _ in 0..(2.0 * FS) as usize {
        c.tick(ic, 0.0);
    }
    let par = |a: f64, b: f64| a * b / (a + b);
    let (vr9u, vr9l) = (pos * Collectors::VR9, (1.0 - pos) * Collectors::VR9);
    let z4 = par(Collectors::R54, Collectors::L_RSER);
    let loop_r = vr9u + vr9l + z4;
    let z3 = par(par(Collectors::R53, Collectors::L_RSER), loop_r);
    let v_col3 = -ic * z3;
    let v_col4 = v_col3 * z4 / loop_r;
    println!(
        "v_col3 {:.9e} (expected {v_col3:.9e}), v_col4 {:.9e} (expected {v_col4:.9e}), v_out {:.3e}",
        c.v_col3(),
        c.v_col4(),
        c.v_out()
    );
    assert!((c.v_col3() - v_col3).abs() < 1e-9 * v_col3.abs());
    assert!((c.v_col4() - v_col4).abs() < 1e-9 * v_col4.abs());
    assert!(c.v_out().abs() < 1e-12);
}

/// The branch currents seen by the root add up to zero (KCL at W).
#[test]
fn kcl_at_wiper() {
    let n = (0.1 * FS) as usize;
    let (ic3, ic4) = test_currents(n);
    let mut c = Collectors::new(FS, Collectors::VR9_POS_DEFAULT);
    let (mut worst, mut largest) = (0.0_f64, 0.0_f64);
    for k in 0..n {
        c.tick(ic3[k], ic4[k]);
        let p = &c.root.ports;
        let i = [
            wave_to_current(p.0.a_wave(), p.0.b_wave(), p.0.port_resistance()),
            wave_to_current(p.1.a_wave(), p.1.b_wave(), p.1.port_resistance()),
            wave_to_current(p.2.a_wave(), p.2.b_wave(), p.2.port_resistance()),
        ];
        worst = worst.max((i[0] + i[1] + i[2]).abs());
        largest = largest.max(i.iter().map(|x| x.abs()).fold(0.0, f64::max));
    }
    println!("KCL: max |Σi| = {worst:.3e} A, largest branch current {largest:.3e} A");
    assert!(largest > 0.0);
    assert!(worst < 1e-12 * largest);
}

/// `set_vr9` reaches the branch resistors and the root weights at the next
/// tick; positions 0 and 1 are clamped to `VR9_MIN`; `reset` clears the
/// state but keeps the values.
#[test]
fn vr9_change_and_reset() {
    let mut c = Collectors::new(FS, Collectors::VR9_POS_DEFAULT);
    for (pos, vr9u, vr9l) in [
        (0.25, 0.25 * Collectors::VR9, 0.75 * Collectors::VR9),
        (0.0, Collectors::VR9_MIN, Collectors::VR9),
        (1.0, Collectors::VR9, Collectors::VR9_MIN),
    ] {
        c.set_vr9(pos);
        c.tick(0.0, 0.0);
        assert_eq!(c.vr9_pos(), pos);
        assert_eq!(c.root.ports.0.p1.port_resistance(), vr9u);
        assert_eq!(c.root.ports.1.p1.port_resistance(), vr9l);
        let rp = c.root.port_resistances();
        assert_eq!(rp[0], c.root.ports.0.port_resistance());
        assert_eq!(rp[1], c.root.ports.1.port_resistance());
    }
    for _ in 0..1000 {
        c.tick(1e-3, 5e-4);
    }
    assert!(c.v_out() != 0.0);
    c.reset();
    assert_eq!((c.v_out(), c.v_col3(), c.v_col4()), (0.0, 0.0, 0.0));
    assert_eq!(c.tick(0.0, 0.0), 0.0);
    assert_eq!(c.root.ports.0.p1.port_resistance(), Collectors::VR9);
}

// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `nlroot::RTypeNlRoot` against references computed independently of the WDF
//! (the comparison with py78drums is made on the circuits that use the root,
//! in `py_wrapper`).
//!
//! * diode clipper, resistive: bisection on the scalar KCL;
//! * two diodes on two nodes, resistive: Newton on the node voltages (nodal
//!   analysis, not the R-type matrices);
//! * linear multiport (probe input, controlled output current): closed form;
//! * diode with a grounded capacitor and with a floating capacitor: nodal
//!   analysis with the trapezoidal rule (the companion model equivalent to
//!   the bilinear WDF capacitor), solved per sample to 1e-15;
//! * impedance change through `request_refresh`, residuals, non-converged
//!   counter.
//!
//! Run with `--nocapture` to print the error metrics.

#![deny(unused_must_use)]

use sr1978drums::devices::diode::Shockley;
use sr1978drums::nlroot::{GND, NewtonSettings, NlLaw, OnePortLaw, RTypeNlRoot};
use srwdf::elements::{Capacitor, ResistiveVoltageSource, Resistor};
use srwdf::node::WdfRoot;

const FS: f64 = 48_000.0;
/// 1N4148 of py78drums (`standard.dio`): Is = 2.52 nA, N = 1.752, at 27 °C.
const D_IS: f64 = 2.52e-9;
const D_NVT: f64 = 1.752 * 25.852e-3;

fn settings_tight() -> NewtonSettings {
    NewtonSettings {
        tol: 1e-13,
        ..NewtonSettings::default()
    }
}

/// Root of a monotonic function on [lo, hi] by bisection, to machine
/// precision.
fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let flo = f(lo);
    assert!(flo * f(hi) <= 0.0, "no sign change on [{lo}, {hi}]");
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if (f(mid) > 0.0) == (flo > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Newton on two unknowns with an analytic Jacobian, damped to 0.1 per
/// step, until the step is below 1e-16 (reference solver of the tests).
fn newton2(f: impl Fn([f64; 2]) -> ([f64; 2], [[f64; 2]; 2]), mut x: [f64; 2]) -> [f64; 2] {
    for _ in 0..500 {
        let (r, j) = f(x);
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        let dx0 = (-r[0] * j[1][1] + r[1] * j[0][1]) / det;
        let dx1 = (-r[1] * j[0][0] + r[0] * j[1][0]) / det;
        let d0 = dx0.clamp(-0.1, 0.1);
        let d1 = dx1.clamp(-0.1, 0.1);
        x = [x[0] + d0, x[1] + d1];
        if d0.abs().max(d1.abs()) < 1e-16 {
            break;
        }
    }
    x
}

fn diode() -> Shockley {
    Shockley::new(D_IS, D_NVT)
}

/// Diode clipper, resistive: source (Rs) and load RL on node 0, diode from
/// node 0 to ground. Swept source voltage, a change of Rs half way.
#[test]
fn clipper_dc_matches_bisection() {
    let (rs, rl, rs_new) = (1e3, 10e3, 220.0);
    let mut root: RTypeNlRoot<_, _, 2, 1, 1> = RTypeNlRoot::new(
        (ResistiveVoltageSource::new(rs), Resistor::new(rl)),
        [(0, GND), (0, GND)],
        [(0, GND)],
        [diode()],
        settings_tight(),
    );
    let sweep: Vec<f64> = (0..=80).map(|k| -5.0 + 0.125 * f64::from(k)).collect();
    let mut worst: f64 = 0.0;
    let mut node_vs_port: f64 = 0.0;
    for (pass, r_src) in [(0, rs), (1, rs_new)] {
        if pass == 1 && root.leaves.0.set_resistance(r_src) {
            root.request_refresh();
        }
        for &vs in &sweep {
            root.leaves.0.set_voltage(vs);
            root.cycle();
            let d = diode();
            let kcl = |v: f64| (vs - v) / r_src - v / rl - d.eval(v).0;
            let v_ref = bisect(kcl, -6.0, 6.0);
            worst = worst.max((root.v_ports()[0] - v_ref).abs());
            node_vs_port = node_vs_port.max((root.v_nodes()[0] - root.v_ports()[0]).abs());
        }
        assert_eq!(root.leaf_resistances()[0], r_src);
    }
    println!(
        "clipper DC: max |v − v_ref| = {worst:.3e} V, node vs port {node_vs_port:.1e} V, iter_max {}",
        root.iter_max()
    );
    assert!(worst < 1e-12);
    // Node voltage (Kb·b − Ki·i) and port voltage (Newton unknown) differ by
    // rounding only, on voltages of up to 5 V.
    assert!(node_vs_port < 1e-14);
    assert_eq!(root.nonconverged(), 0);
}

/// Two nodes: source (Rs) on node 0, D1 from node 0 to node 1, R2 and a
/// reversed diode (anode at ground) on node 1. Reference: Newton on the node
/// voltages.
#[test]
fn two_diodes_match_nodal_newton() {
    let (rs, r2) = (2.2e3, 4.7e3);
    let mut root: RTypeNlRoot<_, _, 2, 2, 2> = RTypeNlRoot::new(
        (ResistiveVoltageSource::new(rs), Resistor::new(r2)),
        [(0, GND), (1, GND)],
        [(0, 1), (1, GND)],
        [diode(), Shockley::reversed(D_IS, D_NVT)],
        settings_tight(),
    );
    let d = diode();
    let mut worst: f64 = 0.0;
    let mut x = [0.0, 0.0];
    for k in 0..=60 {
        let vs = -6.0 + 0.2 * f64::from(k);
        root.leaves.0.set_voltage(vs);
        root.cycle();
        // KCL at nodes 0 and 1 (currents leaving the node).
        x = newton2(
            |[v0, v1]| {
                let (i1, g1) = d.eval(v0 - v1);
                let (i2, g2) = d.eval(-v1); // reversed diode: i(v1) = −id(−v1)
                let r = [(v0 - vs) / rs + i1, v1 / r2 - i1 - i2];
                let j = [[1.0 / rs + g1, -g1], [-g1, 1.0 / r2 + g1 + g2]];
                (r, j)
            },
            x,
        );
        let v = root.v_nodes();
        worst = worst.max((v[0] - x[0]).abs()).max((v[1] - x[1]).abs());
    }
    println!(
        "two diodes: max |v − v_ref| = {worst:.3e} V, iter_max {}",
        root.iter_max()
    );
    assert!(worst < 1e-12);
    assert_eq!(root.nonconverged(), 0);
}

/// Linear two-port law: port 0 is a voltage probe (no current), port 1
/// carries `gm·v0` from node 1 to ground. With the source on node 0 and R2
/// on node 1: `v0 = Vs`, `v1 = −gm·R2·Vs` (up to 20 V: the step limit is
/// raised, otherwise the Newton walks there 0.2 V at a time, as in
/// py78drums).
struct Vccs {
    gm: f64,
}

impl NlLaw<2> for Vccs {
    fn eval(&mut self, v: &[f64; 2], i: &mut [f64; 2], g: &mut [[f64; 2]; 2]) {
        *i = [0.0, self.gm * v[0]];
        *g = [[0.0, 0.0], [self.gm, 0.0]];
    }
}

#[test]
fn linear_multiport_matches_closed_form() {
    let (rs, r2, gm) = (1e3, 10e3, 2e-3);
    let mut root: RTypeNlRoot<_, _, 2, 2, 2> = RTypeNlRoot::new(
        (ResistiveVoltageSource::new(rs), Resistor::new(r2)),
        [(0, GND), (1, GND)],
        [(0, GND), (1, GND)],
        Vccs { gm },
        NewtonSettings {
            step: 1e3,
            ..settings_tight()
        },
    );
    for vs in [-1.0, -0.1, 0.0, 0.05, 0.3, 1.0] {
        root.leaves.0.set_voltage(vs);
        root.cycle();
        let v = root.v_nodes();
        assert!((v[0] - vs).abs() < 1e-15, "v0 {} vs {vs}", v[0]);
        let v1 = -gm * r2 * vs;
        assert!((v[1] - v1).abs() < 1e-14, "v1 {} vs {v1}", v[1]);
        assert_eq!(root.i_ports()[0], 0.0);
        // Linear law: Newton exact after one step, confirmed by a second.
        assert!(root.iter_last() <= 2, "iterations {}", root.iter_last());
    }
}

/// Source (Rs) and C on node 0, diode to ground: a 2 kHz sine of 3 V
/// amplitude. Reference: trapezoidal nodal analysis (equivalent to the
/// bilinear WDF capacitor), the scalar KCL of each sample by bisection.
#[test]
fn rc_diode_transient_matches_trapezoid() {
    let (rs, c) = (1e3, 47e-9);
    let mut root: RTypeNlRoot<_, _, 2, 1, 1> = RTypeNlRoot::new(
        (ResistiveVoltageSource::new(rs), Capacitor::new(c, FS)),
        [(0, GND), (0, GND)],
        [(0, GND)],
        [diode()],
        settings_tight(),
    );
    let gc = 2.0 * c * FS;
    let d = diode();
    let (mut v_prev, mut ic_prev) = (0.0, 0.0);
    let (mut worst, mut peak): (f64, f64) = (0.0, 0.0);
    let mut res_worst = [0.0_f64; 3];
    for k in 0..4000 {
        let vs = 3.0 * (2.0 * std::f64::consts::PI * 2000.0 * k as f64 / FS).sin();
        root.leaves.0.set_voltage(vs);
        root.cycle();
        // Capacitor current (trapezoidal): ic = Gc·(v − v_prev) − ic_prev.
        let kcl = |v: f64| (vs - v) / rs - (gc * (v - v_prev) - ic_prev) - d.eval(v).0;
        let v = bisect(kcl, -10.0, 10.0);
        ic_prev = gc * (v - v_prev) - ic_prev;
        v_prev = v;
        worst = worst.max((root.v_ports()[0] - v).abs());
        peak = peak.max(v.abs());
        let r = root.residuals();
        res_worst = [
            res_worst[0].max(r.kcl),
            res_worst[1].max(r.port_voltage),
            res_worst[2].max(r.law),
        ];
    }
    println!(
        "RC + diode: max |v − v_ref| = {worst:.3e} V (peak {peak:.3} V), residuals {res_worst:?}, iter_max {}",
        root.iter_max()
    );
    assert!(worst < 1e-11);
    // KCL in A (currents of mA), port voltage in V (signals of volts). The
    // port currents come from the last law evaluation corrected to first
    // order, not from a further evaluation: law residual of a few 1e-18 A
    // (measured 6.9e-18) instead of exactly 0.
    assert!(res_worst[0] < 1e-15 && res_worst[1] < 1e-14 && res_worst[2] < 1e-16);
    assert_eq!(root.nonconverged(), 0);
}

/// Floating capacitor: source (Rs) on node 0, C from node 0 to node 1, R2
/// and a diode from node 1 to ground. Checks the orientation of a leaf
/// between two nodes. Reference: trapezoidal nodal analysis, Newton on the
/// two node voltages.
#[test]
fn floating_capacitor_matches_trapezoid() {
    let (rs, c, r2) = (1e3, 100e-9, 10e3);
    let mut root: RTypeNlRoot<_, _, 3, 2, 1> = RTypeNlRoot::new(
        (
            ResistiveVoltageSource::new(rs),
            Capacitor::new(c, FS),
            Resistor::new(r2),
        ),
        [(0, GND), (0, 1), (1, GND)],
        [(1, GND)],
        [diode()],
        settings_tight(),
    );
    let gc = 2.0 * c * FS;
    let d = diode();
    let (mut vc_prev, mut ic_prev) = (0.0, 0.0);
    let mut x = [0.0, 0.0];
    let (mut worst, mut peak): (f64, f64) = (0.0, 0.0);
    for k in 0..4000 {
        // Square wave of ±2 V at 500 Hz: steps exercise the warm start.
        let vs = if (k / 48) % 2 == 0 { 2.0 } else { -2.0 };
        root.leaves.0.set_voltage(vs);
        root.cycle();
        x = newton2(
            |[v0, v1]| {
                let ic = gc * (v0 - v1 - vc_prev) - ic_prev; // node 0 → node 1
                let (id, gd) = d.eval(v1);
                let r = [(v0 - vs) / rs + ic, v1 / r2 + id - ic];
                let j = [[1.0 / rs + gc, -gc], [-gc, 1.0 / r2 + gd + gc]];
                (r, j)
            },
            x,
        );
        ic_prev = gc * (x[0] - x[1] - vc_prev) - ic_prev;
        vc_prev = x[0] - x[1];
        let v = root.v_nodes();
        worst = worst.max((v[0] - x[0]).abs()).max((v[1] - x[1]).abs());
        peak = peak.max(x[1].abs());
    }
    println!(
        "floating C: max |v − v_ref| = {worst:.3e} V (node 1 peak {peak:.3} V), iter_max {}",
        root.iter_max()
    );
    assert!(worst < 1e-11);
    assert_eq!(root.nonconverged(), 0);
}

/// With one iteration allowed and a small step, the Newton cannot converge on
/// a large input step: the counter records it and the state stays finite.
#[test]
fn nonconverged_counter() {
    let mut root: RTypeNlRoot<_, _, 2, 1, 1> = RTypeNlRoot::new(
        (ResistiveVoltageSource::new(1e3), Resistor::new(10e3)),
        [(0, GND), (0, GND)],
        [(0, GND)],
        [diode()],
        NewtonSettings {
            step: 0.01,
            tol: 1e-12,
            maxit: 1,
        },
    );
    root.leaves.0.set_voltage(5.0);
    for _ in 0..10 {
        root.cycle();
    }
    assert_eq!(root.nonconverged(), 10);
    // At least ten steps of 0.01 V: from the second sample on the start is
    // also extrapolated while the change stays within the step.
    let v = root.v_ports()[0];
    assert!(v > 0.1 - 1e-12 && v < 5.0, "v {v}");
    assert!(root.v_nodes()[0].is_finite());
    assert_eq!(root.iter_max(), 1);
}

/// A node without a resistive path to ground is rejected at construction.
#[test]
#[should_panic(expected = "resistive path to ground")]
fn floating_node_is_rejected() {
    // Node 1 is reached only by the diode.
    let _root: RTypeNlRoot<_, _, 2, 2, 1> = RTypeNlRoot::new(
        (ResistiveVoltageSource::new(1e3), Resistor::new(10e3)),
        [(0, GND), (0, GND)],
        [(0, 1)],
        [diode()],
        NewtonSettings::default(),
    );
}

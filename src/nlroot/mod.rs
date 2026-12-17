// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! R-type junction with several nonlinear ports at the root, port of
//! py78drums `pe78/wdf_nlroot.py` (`RTypeNLRoot`).
//!
//! The linear part is a [`PortTuple`] of srwdf one-port trees (leaves or
//! sub-trees: resistors, capacitors, sources, series/parallel adaptors)
//! connected between the nodes of a junction. Seen from the junction, leaf
//! `k` between nodes `(p, n)` is a Thevenin source `v_k = b_k + R_k·i_k`
//! (`b_k` its reflected wave).
//!
//! The nonlinear elements are ports between nodes, each with a
//! voltage-controlled law `i = f(v)` (current from `p` to `n` through the
//! element). Per sample ([`WdfRoot::cycle`]) the root:
//!
//! 1. applies a pending impedance change: refreshes the leaves and, if a port
//!    resistance changed, recomputes the junction matrices;
//! 2. collects `b` from the leaves;
//! 3. writes the Thevenin seen by the ports, `v_N = H·b − Z·i_N`;
//! 4. solves `v_N − H·b + Z·f(v_N) = 0` by Newton–Raphson, with a limited
//!    step, from the linear extrapolation of the last two solutions `2·v[n−1]
//!    − v[n−2]` when the last change of every port voltage is within the step
//!    limit, else from the previous solution (or, after
//!    [`request_predict`](RTypeNlRoot::request_predict), from the law's
//!    prediction); at convergence the port currents are those of the last law
//!    evaluation corrected to first order, `i + G_N·Δv`, instead of a further
//!    evaluation;
//! 5. computes the node voltages `v = Kb·b − Ki·i_N` and sends every leaf
//!    `a_k = 2·v_k − b_k`.
//!
//! The matrices come from the nodal analysis (MNA) of the leaves:
//! `G = A_L·diag(1/R)·A_Lᵀ`, `Kb = G⁻¹·A_L·diag(1/R)`, `Ki = G⁻¹·A_N`,
//! `H = A_Nᵀ·Kb`, `Z = A_Nᵀ·Ki`, with the incidence matrices `A_L` (leaves)
//! and `A_N` (ports). Every node must reach ground through the leaves (`G`
//! invertible). The Newton Jacobian is `J = I + Z·G_N`, `G_N = di_N/dv_N`;
//! a multiport law (a gate whose output current depends on its input
//! voltage) fills off-diagonal entries of `G_N`.
//!
//! Same unknowns, matrices and Newton iteration as py78drums, so the
//! comparison with it is limited by the Newton tolerance and by rounding; the
//! starting point and the final currents differ from py78drums only within
//! that tolerance. Differences from py78drums:
//!
//! * the matrices are recomputed when a resistance changes, unless the
//!   junction keeps a small cache or updates them (see [`RTypeJunction`]);
//!   py78drums caches them by resistance values, without limit;
//! * a Newton that does not converge within `maxit` keeps its last iterate and
//!   increments [`nonconverged`](RTypeNlRoot::nonconverged) instead of raising
//!   an error: a real-time tick must not fail;
//! * dense solves by Gaussian elimination with partial pivoting on fixed-size
//!   arrays ([`crate::linalg`]); the Newton step of 2 and 3 ports by Cramer's
//!   rule ([`linalg::solve_small`]).
//!
//! References: K. J. Werner, V. Nangia, J. O. Smith III, J. S. Abel,
//! "Resolving Wave Digital Filters with Multiple/Multiport Nonlinearities",
//! DAFx-15; M. J. Olsen, K. J. Werner, J. O. Smith III, "Resolving Grouped
//! Nonlinearities in Wave Digital Filters using Iterative Techniques",
//! DAFx-16.
//!
//! # Example: diode clipper
//!
//! ```
//! use sr1978drums::devices::diode::Shockley;
//! use sr1978drums::nlroot::{GND, NewtonSettings, RTypeNlRoot};
//! use srwdf::elements::{Capacitor, ResistiveVoltageSource};
//! use srwdf::node::WdfRoot;
//!
//! // Source with 1 kΩ and a 10 nF capacitor on node 0; a 1N4148 to ground.
//! let d = Shockley::new(2.52e-9, 1.752 * 25.852e-3);
//! let mut root: RTypeNlRoot<_, _, 2, 1, 1> = RTypeNlRoot::new(
//!     (ResistiveVoltageSource::new(1e3), Capacitor::new(10e-9, 48_000.0)),
//!     [(0, GND), (0, GND)],
//!     [(0, GND)],
//!     [d],
//!     NewtonSettings::default(),
//! );
//! for _ in 0..2000 {
//!     root.leaves.0.set_voltage(5.0);
//!     root.cycle();
//! }
//! let v = root.v_ports()[0];
//! assert!(v > 0.6 && v < 0.75); // forward drop at about 4.3 mA
//! assert_eq!(root.nonconverged(), 0);
//! ```

// Matrix code indexes rows and columns as in the formulas.
#![allow(clippy::needless_range_loop)]

use srwdf::adaptors::PortTuple;
use srwdf::node::WdfRoot;

use crate::linalg;

pub mod junction;

pub use junction::RTypeJunction;

/// Ground node, in the `(p, n)` pairs of leaves and ports.
pub const GND: usize = usize::MAX;

/// Voltage-controlled law of one port: `eval(v) = (i, di/dv)`, current from
/// `p` to `n` through the element.
pub trait OnePortLaw {
    /// Current and its derivative at port voltage `v`.
    fn eval(&self, v: f64) -> (f64, f64);

    /// Port voltage when the port is fed by a Thevenin source `vth` through
    /// `r`, if the law has a closed form: a Newton starting point
    /// ([`NlLaw::predict`]). Default: none.
    #[inline]
    fn solve_thevenin(&self, _vth: f64, _r: f64) -> Option<f64> {
        None
    }
}

/// Law of all the nonlinear ports of a root, possibly coupled (multiport).
pub trait NlLaw<const NP: usize> {
    /// Port currents `i` and Jacobian `g[r][c] = d i[r] / d v[c]` at the
    /// port voltages `v`. A port with zero current (a voltage probe, e.g. a
    /// gate input) may control the current of another port.
    fn eval(&mut self, v: &[f64; NP], i: &mut [f64; NP], g: &mut [[f64; NP]; NP]);

    /// Newton starting point after a large change of the circuit, asked with
    /// [`RTypeNlRoot::request_predict`]. `v` holds the previous solution and
    /// may be overwritten; `hb` and `z` are those of this sample, `i` the port
    /// currents of the previous sample. Default: keep `v`.
    #[inline]
    fn predict(&self, _hb: &[f64; NP], _z: &[[f64; NP]; NP], _i: &[f64; NP], _v: &mut [f64; NP]) {}
}

/// Independent one-port laws, one per port (diagonal Jacobian).
impl<L: OnePortLaw, const NP: usize> NlLaw<NP> for [L; NP] {
    #[inline]
    fn eval(&mut self, v: &[f64; NP], i: &mut [f64; NP], g: &mut [[f64; NP]; NP]) {
        for k in 0..NP {
            let (ik, gk) = self[k].eval(v[k]);
            i[k] = ik;
            for (c, gc) in g[k].iter_mut().enumerate() {
                *gc = if c == k { gk } else { 0.0 };
            }
        }
    }

    /// Each port with a closed form on its own Thevenin, the other ports
    /// with their currents of the previous sample.
    #[inline]
    fn predict(&self, hb: &[f64; NP], z: &[[f64; NP]; NP], i: &[f64; NP], v: &mut [f64; NP]) {
        for k in 0..NP {
            let coupling: f64 = (0..NP).filter(|&c| c != k).map(|c| z[k][c] * i[c]).sum();
            if let Some(vk) = self[k].solve_thevenin(hb[k] - coupling, z[k][k]) {
                v[k] = vk;
            }
        }
    }
}

/// Newton–Raphson settings (py78drums `RTypeNLRoot` defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonSettings {
    /// Largest step on a port voltage (V).
    pub step: f64,
    /// Convergence: largest step below `tol` (V).
    pub tol: f64,
    /// Iterations per sample.
    pub maxit: usize,
}

impl Default for NewtonSettings {
    fn default() -> Self {
        Self {
            step: 0.2,
            tol: 1e-10,
            maxit: 200,
        }
    }
}

/// Check of the last sample, as py78drums `RTypeNLRoot.residuals()`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residuals {
    /// Largest |KCL| over the nodes (A), from the leaf waves.
    pub kcl: f64,
    /// Largest |port voltage − (v_p − v_n)| (V).
    pub port_voltage: f64,
    /// Largest |i − law(v)| over the ports (A).
    pub law: f64,
}

/// R-type root with `NP` nonlinear ports, `NL` linear one-port trees and
/// `NN` junction nodes (ground excluded), and a cache of `K` junction matrix
/// sets (default none, see [`RTypeJunction`]).
#[derive(Debug)]
pub struct RTypeNlRoot<
    P: PortTuple,
    L: NlLaw<NP>,
    const NL: usize,
    const NN: usize,
    const NP: usize,
    const K: usize = 0,
> {
    /// Linear one-port trees, in the order of the leaf incidence.
    pub leaves: P,
    /// Law of the nonlinear ports.
    pub law: L,
    junction: RTypeJunction<NL, NN, NP, K>,
    settings: NewtonSettings,
    v_ports: [f64; NP],
    i_ports: [f64; NP],
    iter_last: usize,
    iter_max: usize,
    nonconverged: u64,
    dirty: bool,
    predict: bool,
    /// Port voltages of the sample before the last one (for the extrapolation).
    v_prev: [f64; NP],
}

impl<P: PortTuple, L: NlLaw<NP>, const NL: usize, const NN: usize, const NP: usize, const K: usize>
    RTypeNlRoot<P, L, NL, NN, NP, K>
{
    /// Build the root.
    ///
    /// * `leaves`: the linear one-port trees (`P::LEN == NL`);
    /// * `leaf_nodes[k]`: nodes `(p, n)` of leaf `k` ([`GND`] for ground);
    /// * `port_nodes[k]`: nodes `(p, n)` of nonlinear port `k`.
    ///
    /// # Panics
    ///
    /// If a node index is out of range or a node has no resistive path to
    /// ground (singular nodal matrix).
    pub fn new(
        leaves: P,
        leaf_nodes: [(usize, usize); NL],
        port_nodes: [(usize, usize); NP],
        law: L,
        settings: NewtonSettings,
    ) -> Self {
        let junction = RTypeJunction::new(&leaves, leaf_nodes, port_nodes);
        Self {
            leaves,
            law,
            junction,
            settings,
            v_ports: [0.0; NP],
            i_ports: [0.0; NP],
            iter_last: 0,
            iter_max: 0,
            nonconverged: 0,
            dirty: false,
            predict: false,
            v_prev: [0.0; NP],
        }
    }

    /// Solve the port voltages for the open-circuit voltages `hb` (Newton,
    /// warm start).
    #[inline]
    fn solve_ports(&mut self, hb: &[f64; NP]) {
        let z = *self.junction.z();
        let NewtonSettings { step, tol, maxit } = self.settings;
        let mut v = self.v_ports;
        if self.predict {
            self.predict = false;
            self.law.predict(hb, &z, &self.i_ports, &mut v);
        } else {
            // Linear extrapolation of the last two solutions, unless a port
            // jumped (a gate edge, a sample after a prediction): there it
            // would overshoot by the jump.
            let smooth = (0..NP).all(|k| (self.v_ports[k] - self.v_prev[k]).abs() <= step);
            if smooth {
                for (k, vk) in v.iter_mut().enumerate() {
                    *vk = 2.0 * self.v_ports[k] - self.v_prev[k];
                }
            }
        }
        self.v_prev = self.v_ports;
        let mut i = [0.0; NP];
        let mut g = [[0.0; NP]; NP];
        let mut converged = false;
        let mut it = 0;
        while it < maxit {
            it += 1;
            self.law.eval(&v, &mut i, &mut g);
            let mut f = [0.0; NP];
            let mut j = [[0.0; NP]; NP];
            for r in 0..NP {
                f[r] = v[r] - hb[r] + (0..NP).map(|c| z[r][c] * i[c]).sum::<f64>();
                for c in 0..NP {
                    let zg: f64 = (0..NP).map(|m| z[r][m] * g[m][c]).sum();
                    j[r][c] = if r == c { 1.0 + zg } else { zg };
                }
            }
            let mut neg_f = [0.0; NP];
            for (n, x) in neg_f.iter_mut().zip(&f) {
                *n = -x;
            }
            let Ok(dv) = linalg::solve_small(&mut j, &neg_f) else {
                break;
            };
            let mut largest: f64 = 0.0;
            let mut d = [0.0; NP];
            for ((vk, dk), d) in v.iter_mut().zip(dv).zip(d.iter_mut()) {
                *d = dk.clamp(-step, step);
                *vk += *d;
                largest = largest.max(d.abs());
            }
            if largest < tol {
                converged = true;
                // Currents at the final v to first order: the step is below
                // the tolerance, its square far below rounding.
                for (r, ir) in i.iter_mut().enumerate() {
                    *ir += (0..NP).map(|c| g[r][c] * d[c]).sum::<f64>();
                }
                break;
            }
        }
        if !converged {
            // Not converged: currents from the law at the last iterate.
            self.nonconverged += 1;
            self.law.eval(&v, &mut i, &mut g);
        }
        self.iter_last = it;
        self.iter_max = self.iter_max.max(it);
        self.v_ports = v;
        self.i_ports = i;
    }

    /// Start the Newton of the next [`cycle`](WdfRoot::cycle) from the law's
    /// prediction ([`NlLaw::predict`]) instead of the previous solution: for
    /// the sample where a source jumps (a gate edge), so that the port
    /// voltages need not cross the jump in steps of `step`. The solution is
    /// the same within the Newton tolerance; only the iterates change.
    pub fn request_predict(&mut self) {
        self.predict = true;
    }

    /// Apply a pending impedance change now instead of at the next
    /// [`cycle`](WdfRoot::cycle): to fill the matrix cache outside the audio
    /// path.
    pub fn refresh_now(&mut self) {
        self.dirty = false;
        self.junction.refresh(&mut self.leaves);
    }

    /// Rank-one updates of the junction matrices for single-leaf changes: see
    /// [`RTypeJunction::set_rank_one_max`].
    pub fn set_rank_one_max(&mut self, max: u32) {
        self.junction.set_rank_one_max(max);
    }

    /// The linear junction (matrices, node voltages).
    pub fn junction(&self) -> &RTypeJunction<NL, NN, NP, K> {
        &self.junction
    }

    /// Newton settings.
    pub fn settings(&self) -> NewtonSettings {
        self.settings
    }

    /// Change the Newton settings (applied from the next sample).
    pub fn set_settings(&mut self, settings: NewtonSettings) {
        self.settings = settings;
    }

    /// Node voltages after the last sample (V).
    pub fn v_nodes(&self) -> &[f64; NN] {
        self.junction.v_nodes()
    }

    /// Port voltages after the last sample (V).
    pub fn v_ports(&self) -> &[f64; NP] {
        &self.v_ports
    }

    /// Port currents after the last sample (A), from `p` to `n`.
    pub fn i_ports(&self) -> &[f64; NP] {
        &self.i_ports
    }

    /// Set the port voltages used as the Newton starting point of the next
    /// sample (for example a known operating point at start-up); the
    /// extrapolation restarts from them.
    pub fn set_v_ports(&mut self, v: [f64; NP]) {
        self.v_ports = v;
        self.v_prev = v;
    }

    /// Newton iterations of the last sample.
    pub fn iter_last(&self) -> usize {
        self.iter_last
    }

    /// Largest number of Newton iterations so far (py78drums `iter_max`).
    pub fn iter_max(&self) -> usize {
        self.iter_max
    }

    /// Samples whose Newton did not converge within `maxit`.
    pub fn nonconverged(&self) -> u64 {
        self.nonconverged
    }

    /// Port resistances of the leaves used by the current matrices.
    pub fn leaf_resistances(&self) -> &[f64; NL] {
        self.junction.leaf_resistances()
    }

    /// Check of the last sample (py78drums `residuals()`): KCL at every node
    /// from the leaf waves, port voltages against the node voltages, port
    /// currents against the law.
    pub fn residuals(&mut self) -> Residuals {
        let kcl = self.junction.kcl_residual(&self.i_ports);
        let port_voltage = self.junction.port_voltage_residual(&self.v_ports);
        let mut i = [0.0; NP];
        let mut g = [[0.0; NP]; NP];
        self.law.eval(&self.v_ports, &mut i, &mut g);
        let law = i
            .iter()
            .zip(&self.i_ports)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        Residuals {
            kcl,
            port_voltage,
            law,
        }
    }
}

impl<
    P: PortTuple,
    L: NlLaw<NP> + Send,
    const NL: usize,
    const NN: usize,
    const NP: usize,
    const K: usize,
> WdfRoot for RTypeNlRoot<P, L, NL, NN, NP, K>
{
    fn request_refresh(&mut self) {
        self.dirty = true;
    }

    #[inline]
    fn cycle(&mut self) {
        if self.dirty {
            self.dirty = false;
            self.junction.refresh(&mut self.leaves);
        } else {
            debug_assert!(
                !self.leaves.has_pending(),
                "RTypeNlRoot: a leaf changed but the root was not marked"
            );
        }
        let hb = self.junction.collect(&mut self.leaves);
        self.solve_ports(&hb);
        self.junction.distribute(&mut self.leaves, &self.i_ports);
    }

    fn reset(&mut self) {
        self.leaves.reset_all();
        self.junction.reset();
        self.v_ports = [0.0; NP];
        self.i_ports = [0.0; NP];
        self.v_prev = [0.0; NP];
        self.predict = false;
    }
}

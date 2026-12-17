// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Linear part of an R-type junction with ports at the root: the incidence of
//! the leaves and ports, the junction matrices from the nodal analysis, the
//! collection of the reflected waves and the distribution of the incident
//! waves for given port currents.
//!
//! The leaves are not owned: every method that touches them takes the
//! [`PortTuple`] as an argument, so that a root can keep its leaves as a
//! public field and borrow them separately from its law. Used by
//! [`RTypeNlRoot`](super::RTypeNlRoot) (Newton on the port voltages) and by
//! roots with their own iteration, such as the snare front end of the noise
//! voices (Newton on a current-controlled composite port).
//!
//! Matrices, as py78drums `RTypeNLRoot`: `G = A_L·diag(1/R)·A_Lᵀ`,
//! `Kb = G⁻¹·A_L·diag(1/R)`, `Ki = G⁻¹·A_N`, `H = A_Nᵀ·Kb`, `Z = A_Nᵀ·Ki`. Seen
//! from the ports, the junction is the Thevenin `v_N = H·b − Z·i_N`; the node
//! voltages are `v = Kb·b − Ki·i_N`.
//!
//! Matrix cache: with `K > 0` the junction keeps the matrices of the last `K`
//! sets of leaf resistances and copies them back when the same set returns,
//! instead of recomputing them. For a voice whose only changing leaf takes a
//! few values (the M253 of the tonal voices: gate on and off), the result is
//! the same to the bit as the recomputation. The default `K = 0` keeps no
//! cache.
//!
//! Rank-one updates: when exactly one leaf resistance changed and the matrices
//! are not cached, they can be updated instead of recomputed
//! ([`set_rank_one_max`](RTypeJunction::set_rank_one_max), off by default).
//! The leaf `k` with incidence `a` changes `G` by `δg·a·aᵀ`, so by
//! Sherman–Morrison `G'⁻¹ = G⁻¹ − c·u·uᵀ` with `u = G⁻¹·a`, `s = aᵀ·u`, `c =
//! δg/(1 + δg·s)` (`G` is symmetric). No inverse is kept: `Kb[:,k] =
//! G⁻¹·a·g_k`, so `u = Kb[:,k]/g_k`. Then `Kb' = Kb − c·u·(aᵀ·Kb)` except for
//! column `k`, which is `u·(1 − c·s)·g'_k`; `Ki' = Ki − c·u·(aᵀ·Ki)`; `H` and
//! `Z` the same with `A_Nᵀ·u` for `u`. Rounding accumulates over the updates,
//! so after at most the given number of updates in a row, and whenever two or
//! more leaves change together, the matrices are recomputed. The result is not
//! the same to the bit as the recomputation: for the maracas (256 updates in a
//! row) the voice outputs stay within about 3e-12 of their peak (measured).

// Matrix code indexes rows and columns as in the formulas.
#![allow(clippy::needless_range_loop)]

use srwdf::adaptors::PortTuple;
use srwdf::node::wave_to_current;

use crate::linalg;

use super::GND;

/// Incidence column of a `(p, n)` pair.
fn incidence<const NN: usize>(p: usize, n: usize, what: &str, k: usize) -> [f64; NN] {
    let mut col = [0.0; NN];
    for (node, sign) in [(p, 1.0), (n, -1.0)] {
        if node != GND {
            assert!(
                node < NN,
                "{what} {k}: node {node} out of range (NN = {NN})"
            );
            col[node] += sign;
        }
    }
    col
}

/// Matrices of one set of leaf resistances (cache slot).
#[derive(Debug, Clone, Copy)]
struct Slot<const NL: usize, const NN: usize, const NP: usize> {
    rp: [f64; NL],
    kb: [[f64; NL]; NN],
    ki: [[f64; NP]; NN],
    h: [[f64; NL]; NP],
    z: [[f64; NP]; NP],
}

impl<const NL: usize, const NN: usize, const NP: usize> Slot<NL, NN, NP> {
    const EMPTY: Self = Self {
        rp: [0.0; NL],
        kb: [[0.0; NL]; NN],
        ki: [[0.0; NP]; NN],
        h: [[0.0; NL]; NP],
        z: [[0.0; NP]; NP],
    };
}

/// Linear R-type junction with `NL` leaves, `NN` nodes (ground excluded),
/// `NP` ports at the root and a cache of `K` matrix sets (default none).
#[derive(Debug, Clone)]
pub struct RTypeJunction<const NL: usize, const NN: usize, const NP: usize, const K: usize = 0> {
    /// Incidence of the leaves, `a_l[node][leaf]` (+1 at p, −1 at n).
    a_l: [[f64; NL]; NN],
    /// The same incidence as node pairs `(p, n)`, [`GND`] for ground: the leaf
    /// voltages in [`distribute`](Self::distribute) without the dense product.
    leaf_nodes: [(usize, usize); NL],
    /// Incidence of the ports, `a_n[node][port]`.
    a_n: [[f64; NP]; NN],
    /// Port resistances of the leaves used by the current matrices.
    rp: [f64; NL],
    kb: [[f64; NL]; NN],
    ki: [[f64; NP]; NN],
    h: [[f64; NL]; NP],
    z: [[f64; NP]; NP],
    /// Reflected waves of the leaves (last sample).
    b: [f64; NL],
    /// Incident waves sent to the leaves (last sample).
    a: [f64; NL],
    v_nodes: [f64; NN],
    /// Cache slots; the first `filled` are valid, `next` is replaced next.
    slots: [Slot<NL, NN, NP>; K],
    filled: usize,
    next: usize,
    /// Number of matrix computations (construction included).
    computations: u64,
    /// Rank-one updates allowed in a row before a recomputation (0: none).
    rank_one_max: u32,
    /// Rank-one updates since the last exact matrices.
    rank_one_run: u32,
    /// Number of rank-one updates since construction.
    rank_one_updates: u64,
}

impl<const NL: usize, const NN: usize, const NP: usize, const K: usize>
    RTypeJunction<NL, NN, NP, K>
{
    /// Build the junction for `leaves` (`P::LEN == NL`).
    ///
    /// * `leaf_nodes[k]`: nodes `(p, n)` of leaf `k` ([`GND`] for ground);
    /// * `port_nodes[k]`: nodes `(p, n)` of port `k`.
    ///
    /// # Panics
    ///
    /// If a node index is out of range or a node has no resistive path to
    /// ground (singular nodal matrix).
    pub fn new<P: PortTuple>(
        leaves: &P,
        leaf_nodes: [(usize, usize); NL],
        port_nodes: [(usize, usize); NP],
    ) -> Self {
        const { assert!(P::LEN == NL, "RTypeJunction: tuple length must equal NL") };
        let mut a_l = [[0.0; NL]; NN];
        for (k, &(p, n)) in leaf_nodes.iter().enumerate() {
            let col = incidence::<NN>(p, n, "leaf", k);
            for (r, row) in a_l.iter_mut().enumerate() {
                row[k] = col[r];
            }
        }
        let mut a_n = [[0.0; NP]; NN];
        for (k, &(p, n)) in port_nodes.iter().enumerate() {
            let col = incidence::<NN>(p, n, "port", k);
            for (r, row) in a_n.iter_mut().enumerate() {
                row[k] = col[r];
            }
        }
        let mut j = Self {
            a_l,
            leaf_nodes,
            a_n,
            rp: [0.0; NL],
            kb: [[0.0; NL]; NN],
            ki: [[0.0; NP]; NN],
            h: [[0.0; NL]; NP],
            z: [[0.0; NP]; NP],
            b: [0.0; NL],
            a: [0.0; NL],
            v_nodes: [0.0; NN],
            slots: [Slot::EMPTY; K],
            filled: 0,
            next: 0,
            computations: 0,
            rank_one_max: 0,
            rank_one_run: 0,
            rank_one_updates: 0,
        };
        leaves.port_resistances(&mut j.rp, NL);
        if let Err(e) = j.compute_matrices() {
            panic!("RTypeNlRoot: {e}: every node needs a resistive path to ground");
        }
        j.store();
        j
    }

    /// Put the current matrices in the cache, replacing the oldest slot.
    fn store(&mut self) {
        if K == 0 {
            return;
        }
        self.slots[self.next] = Slot {
            rp: self.rp,
            kb: self.kb,
            ki: self.ki,
            h: self.h,
            z: self.z,
        };
        self.next = (self.next + 1) % K;
        self.filled = (self.filled + 1).min(K);
    }

    /// Copy back the matrices of the current `rp` if cached.
    fn load(&mut self) -> bool {
        match self.slots[..self.filled].iter().find(|s| s.rp == self.rp) {
            Some(s) => {
                self.kb = s.kb;
                self.ki = s.ki;
                self.h = s.h;
                self.z = s.z;
                self.rank_one_run = 0;
                true
            }
            None => false,
        }
    }

    /// Junction matrices from the current leaf resistances `rp`.
    fn compute_matrices(&mut self) -> Result<(), linalg::Singular> {
        self.computations += 1;
        let mut g_l = [0.0; NL];
        for (g, r) in g_l.iter_mut().zip(&self.rp) {
            *g = 1.0 / r;
        }
        // G = A_L·diag(1/R)·A_Lᵀ and B = A_L·diag(1/R).
        let mut gmat = [[0.0; NN]; NN];
        let mut bmat = [[0.0; NL]; NN];
        for r in 0..NN {
            for k in 0..NL {
                bmat[r][k] = self.a_l[r][k] * g_l[k];
            }
            for c in 0..NN {
                gmat[r][c] = (0..NL).map(|k| bmat[r][k] * self.a_l[c][k]).sum();
            }
        }
        let ginv = linalg::invert(&gmat)?;
        for r in 0..NN {
            for k in 0..NL {
                self.kb[r][k] = (0..NN).map(|m| ginv[r][m] * bmat[m][k]).sum();
            }
            for k in 0..NP {
                self.ki[r][k] = (0..NN).map(|m| ginv[r][m] * self.a_n[m][k]).sum();
            }
        }
        for p in 0..NP {
            for k in 0..NL {
                self.h[p][k] = (0..NN).map(|m| self.a_n[m][p] * self.kb[m][k]).sum();
            }
            for k in 0..NP {
                self.z[p][k] = (0..NN).map(|m| self.a_n[m][p] * self.ki[m][k]).sum();
            }
        }
        Ok(())
    }

    /// Apply a pending impedance change of the leaves: refresh them and, if
    /// a port resistance changed, take the matrices from the cache or
    /// recompute them (and cache them).
    pub fn refresh<P: PortTuple>(&mut self, leaves: &mut P) {
        if leaves.refresh_all() {
            let old = self.rp;
            leaves.port_resistances(&mut self.rp, NL);
            if self.rp == old || self.load() {
                return;
            }
            if self.rank_one_run < self.rank_one_max {
                let mut changed = (0..NL).filter(|&k| self.rp[k] != old[k]);
                if let (Some(k), None) = (changed.next(), changed.next()) {
                    self.rank_one(k, old[k]);
                    self.rank_one_run += 1;
                    self.rank_one_updates += 1;
                    return;
                }
            }
            self.rank_one_run = 0;
            if self.compute_matrices().is_ok() {
                self.store();
            } else {
                // Cannot happen with positive resistances and the topology
                // accepted by new(); keep the old matrices.
                self.rp = old;
                debug_assert!(false, "RTypeNlRoot: singular nodal matrix after refresh");
            }
        }
    }

    /// Allow up to `max` rank-one updates in a row of the matrices when
    /// exactly one leaf resistance changes (see the module documentation);
    /// then, or when two or more leaves change together, the matrices are
    /// recomputed. 0 (default): always recompute (or take the cached
    /// matrices).
    pub fn set_rank_one_max(&mut self, max: u32) {
        self.rank_one_max = max;
        self.rank_one_run = 0;
    }

    /// Number of rank-one updates since construction.
    pub fn rank_one_updates(&self) -> u64 {
        self.rank_one_updates
    }

    /// Update the matrices for a change of the resistance of leaf `k` alone,
    /// from `r_old` to `self.rp[k]` (Sherman–Morrison, module documentation).
    fn rank_one(&mut self, k: usize, r_old: f64) {
        let g_old = 1.0 / r_old;
        let g_new = 1.0 / self.rp[k];
        let dg = g_new - g_old;
        let (p, n) = self.leaf_nodes[k];
        // aᵀ·x for a node vector x: x_p − x_n.
        let along = |x: &[f64; NN]| {
            let xp = if p == GND { 0.0 } else { x[p] };
            let xn = if n == GND { 0.0 } else { x[n] };
            xp - xn
        };
        let mut u = [0.0; NN];
        for r in 0..NN {
            u[r] = self.kb[r][k] / g_old;
        }
        let s = along(&u);
        let c = dg / (1.0 + dg * s);
        let mut w = [0.0; NP];
        for q in 0..NP {
            w[q] = (0..NN).map(|m| self.a_n[m][q] * u[m]).sum();
        }
        let mut akb = [0.0; NL];
        for j in 0..NL {
            akb[j] = along(&core::array::from_fn(|r| self.kb[r][j]));
        }
        let mut aki = [0.0; NP];
        for j in 0..NP {
            aki[j] = along(&core::array::from_fn(|r| self.ki[r][j]));
        }
        let fk = (1.0 - c * s) * g_new;
        for r in 0..NN {
            let cu = c * u[r];
            for j in 0..NL {
                self.kb[r][j] -= cu * akb[j];
            }
            self.kb[r][k] = u[r] * fk;
            for j in 0..NP {
                self.ki[r][j] -= cu * aki[j];
            }
        }
        for q in 0..NP {
            let cw = c * w[q];
            for j in 0..NL {
                self.h[q][j] -= cw * akb[j];
            }
            self.h[q][k] = w[q] * fk;
            for j in 0..NP {
                self.z[q][j] -= cw * aki[j];
            }
        }
    }

    /// Number of matrix computations since construction (construction
    /// included): with the cache, it stops growing once every set of leaf
    /// resistances in use is cached.
    pub fn computations(&self) -> u64 {
        self.computations
    }

    /// Collect the reflected waves of the leaves; returns the open-circuit
    /// port voltages `H·b`.
    #[inline]
    pub fn collect<P: PortTuple>(&mut self, leaves: &mut P) -> [f64; NP] {
        leaves.collect_reflected(&mut self.b, NL);
        let mut hb = [0.0; NP];
        for (p, row) in self.h.iter().enumerate() {
            hb[p] = row.iter().zip(&self.b).map(|(x, y)| x * y).sum();
        }
        hb
    }

    /// Node voltages for the port currents `i_ports` and the waves of the
    /// last [`collect`](Self::collect); sends every leaf `a_k = 2·v_k − b_k`.
    #[inline]
    pub fn distribute<P: PortTuple>(&mut self, leaves: &mut P, i_ports: &[f64; NP]) {
        for r in 0..NN {
            self.v_nodes[r] = (0..NL).map(|k| self.kb[r][k] * self.b[k]).sum::<f64>()
                - (0..NP).map(|k| self.ki[r][k] * i_ports[k]).sum::<f64>();
        }
        // v_k = v_p − v_n. The same bits as the dense Σ_m a_l[m][k]·v_m: the
        // other terms are signed zeros, and 0 + v_p − v_n, 0 − v_n + v_p and
        // v_p − v_n round alike.
        for (k, &(p, n)) in self.leaf_nodes.iter().enumerate() {
            let vp = if p == GND { 0.0 } else { self.v_nodes[p] };
            let vn = if n == GND { 0.0 } else { self.v_nodes[n] };
            let v_k = if n == GND { vp } else { vp - vn };
            self.a[k] = 2.0 * v_k - self.b[k];
        }
        leaves.distribute_incident(&self.a, NL);
    }

    /// `Z`: port voltage per port current of the junction (Ω).
    pub fn z(&self) -> &[[f64; NP]; NP] {
        &self.z
    }

    /// `H`: open-circuit port voltage per reflected wave.
    pub fn h(&self) -> &[[f64; NL]; NP] {
        &self.h
    }

    /// `Ki`: node voltage per port current (Ω); `Ki[node][port]`.
    pub fn ki(&self) -> &[[f64; NP]; NN] {
        &self.ki
    }

    /// `Kb`: node voltage per reflected wave; `Kb[node][leaf]`.
    pub fn kb(&self) -> &[[f64; NL]; NN] {
        &self.kb
    }

    /// Node voltages after the last [`distribute`](Self::distribute) (V).
    pub fn v_nodes(&self) -> &[f64; NN] {
        &self.v_nodes
    }

    /// Port resistances of the leaves used by the current matrices.
    pub fn leaf_resistances(&self) -> &[f64; NL] {
        &self.rp
    }

    /// Largest |KCL| over the nodes (A), from the leaf waves of the last
    /// sample and the port currents `i_ports`.
    pub fn kcl_residual(&self, i_ports: &[f64; NP]) -> f64 {
        let mut i_l = [0.0; NL];
        for k in 0..NL {
            i_l[k] = wave_to_current(self.a[k], self.b[k], self.rp[k]);
        }
        let mut kcl: f64 = 0.0;
        for r in 0..NN {
            let s: f64 = (0..NL).map(|k| self.a_l[r][k] * i_l[k]).sum::<f64>()
                + (0..NP).map(|k| self.a_n[r][k] * i_ports[k]).sum::<f64>();
            kcl = kcl.max(s.abs());
        }
        kcl
    }

    /// Largest |port voltage − (v_p − v_n)| (V) for the port voltages
    /// `v_ports`, against the node voltages of the last sample.
    pub fn port_voltage_residual(&self, v_ports: &[f64; NP]) -> f64 {
        let mut worst: f64 = 0.0;
        for p in 0..NP {
            let v: f64 = (0..NN).map(|m| self.a_n[m][p] * self.v_nodes[m]).sum();
            worst = worst.max((v - v_ports[p]).abs());
        }
        worst
    }

    /// Clear the waves and node voltages (the leaves are reset by their
    /// owner).
    pub fn reset(&mut self) {
        self.b = [0.0; NL];
        self.a = [0.0; NL];
        self.v_nodes = [0.0; NN];
    }
}

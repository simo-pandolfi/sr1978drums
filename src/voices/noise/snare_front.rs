// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Snare front end: section A of py78drums `NoiseVoices`
//! (`_SnareFrontEnd`).
//!
//! M253 pin 5 → C22 → TR5 base (R48 to ground); D6 into the HB line (R21);
//! TR5 emitter → D7 → R49 → C27 (to ground) → R50 branch (a resistive source
//! R50 with V = the TR3 base voltage of the previous sample).
//!
//! | Node | | Leaf | Nodes | | Port | Nodes |
//! |---|---|---|---|---|---|---|
//! | 0 v1 (M253 pin 5, C22) | | 0 M253 | v1–GND | | 0 A: TR5 base-emitter + D7 (current I_b) | vb–vd |
//! | 1 vb (TR5 base) | | 1 C22 | v1–vb | | 1 B: TR5 collector current (−I_c) | vd–GND |
//! | 2 vd (D7 cathode, R49) | | 2 R48 | vb–GND | | 2 D6 | v1–h |
//! | 3 vc (C27, R50) | | 3 R21 | h–GND | | | |
//! | 4 h (HB line) | | 4 R49 | vd–vc | | | |
//! | | | 5 C27 | vc–GND | | | |
//! | | | 6 R50 | vc–GND | | | |
//!
//! The nonlinear ports are not voltage-controlled laws: port A is TR5's
//! base-emitter junction in series with D7, a current-controlled composite
//! port (Werner 2017), and port B is TR5's collector current, set by the same
//! junction. As py78drums, the Newton runs on `(w, v6)`, `w` = V_BE of TR5,
//! with the emitter node eliminated; the linear junction is the shared
//! [`RTypeJunction`]. TR5: Ebers–Moll forward active with IS, NF, BF of the
//! LTspice BC547B card. 1N4148: LTspice `standard.dio`.
//!
//! Departures from py78drums for speed; the solution is the same within the
//! Newton tolerance, only the iterates change:
//!
//! * with the D6 current imposed by the HB voice, `v6` is a linear function
//!   of the port currents and its Newton step is not limited (with the 0.2 V
//!   limit it took about 23 iterations to follow the jump of about 4.6 V at
//!   the gate edge);
//! * with the D6 current imposed, at a gate edge and in the next sample, and
//!   when that current jumps (the HB's D6 turning on or off), `w` starts
//!   from a
//!   prediction: the emitter current of the TR5 + D7 pair by a fixed point on
//!   the port A equation when the pair conducts, the whole port voltage on
//!   the TR5 junction when it is reverse biased (`w` jumps from about +0.65
//!   to about −4.7 V at the gate off);
//! * the junction caches the matrices of the M253 on and off (K = 2,
//!   [`RTypeJunction`]): same bits as the recomputation. The gate-on matrices
//!   enter the cache at the first gate on, not at construction: the machine
//!   rebuilds the noise section when it falls asleep, and a computation there
//!   would add to that sample.
//!
//! D6 either goes into R21 alone (the HB voice not simulated), or carries the
//! current imposed by the HB voice ([`SnareFrontEnd::step`] with `i_d6`: its
//! value of the previous sample). After each step, [`hb_line`]
//! (`(v1_oc, r_th1)`) is the Thevenin of node v1 seen by D6, used by the HB
//! voice in the same sample.
//!
//! [`hb_line`]: SnareFrontEnd::hb_line

use srwdf::elements::{Capacitor, ResistiveVoltageSource, Resistor};
use srwdf::node::WdfNode;

use crate::devices::diode::lexp;
use crate::nlroot::{GND, RTypeJunction};

/// Leaves of the snare front end, in the order of the module table.
pub type SnareFrontLeaves = (
    ResistiveVoltageSource,
    Capacitor,
    Resistor,
    Resistor,
    Resistor,
    Capacitor,
    ResistiveVoltageSource,
);

const V1: usize = 0;
const VB: usize = 1;
const VD: usize = 2;
const VC: usize = 3;
const H: usize = 4;

/// Snare front end (py78drums `_SnareFrontEnd`).
#[derive(Debug)]
pub struct SnareFrontEnd {
    /// Leaves, in the order of the module table.
    pub leaves: SnareFrontLeaves,
    junction: RTypeJunction<7, 5, 3, 2>,
    dirty: bool,
    /// Samples left with a predicted Newton start.
    predict: u8,
    on: bool,
    r_on: f64,
    r_off: f64,
    w: f64,
    v6: f64,
    i_ports: [f64; 3],
    v_c27: f64,
    v_b5: f64,
    v_h: f64,
    v1_oc: f64,
    r_th1: f64,
    iter_last: usize,
    iter_max: usize,
    nonconverged: u64,
}

impl SnareFrontEnd {
    /// C22 (F).
    pub const C22: f64 = 0.1e-6;
    /// R48 (Ω), TR5 base to ground.
    pub const R48: f64 = 22e3;
    /// R21 (Ω), the HB line to ground (R14 of the HB edge detector).
    pub const R21: f64 = 12e3;
    /// R49 (Ω).
    pub const R49: f64 = 2200.0;
    /// C27 (F).
    pub const C27: f64 = 0.05e-6;
    /// R50 (Ω), towards the TR3 base.
    pub const R50: f64 = 1e6;
    /// kT/q at 27 °C, as LTspice (V).
    pub const VT_27C: f64 = 25.852e-3;
    /// 1N4148 (D6, D7): saturation current (A).
    pub const D_IS: f64 = 2.52e-9;
    /// 1N4148 emission coefficient.
    pub const D_N: f64 = 1.752;
    /// TR5 (BC547B card): saturation current (A).
    pub const TR5_IS: f64 = 2.39e-14;
    /// TR5 forward emission coefficient.
    pub const TR5_NF: f64 = 1.008;
    /// TR5 forward current gain.
    pub const TR5_BF: f64 = 294.3;
    /// Newton iterations per sample.
    pub const MAXIT: usize = 100;
    /// Newton tolerance on `w` and `v6` (V).
    pub const TOL: f64 = 1e-10;
    /// Largest Newton step (V).
    pub const STEP: f64 = 0.2;
    /// Change of the imposed D6 current that triggers the prediction of `w`
    /// (A): the HB's D6 turning on or off (about 0.1 mA against tens of nA).
    pub const I_D6_JUMP: f64 = 1e-6;

    /// Front end at sample rate `fs` (Hz); the M253 output switches between
    /// `r_on` and `r_off` (Ω).
    pub fn new(fs: f64, r_on: f64, r_off: f64) -> Self {
        let leaves: SnareFrontLeaves = (
            ResistiveVoltageSource::new(r_off),
            Capacitor::new(Self::C22, fs),
            Resistor::new(Self::R48),
            Resistor::new(Self::R21),
            Resistor::new(Self::R49),
            Capacitor::new(Self::C27, fs),
            ResistiveVoltageSource::new(Self::R50),
        );
        let junction = RTypeJunction::new(
            &leaves,
            [
                (V1, GND),
                (V1, VB),
                (VB, GND),
                (H, GND),
                (VD, VC),
                (VC, GND),
                (VC, GND),
            ],
            [(VB, VD), (VD, GND), (V1, H)],
        );
        let r_th1 = junction.ki()[V1][2];
        Self {
            leaves,
            junction,
            dirty: false,
            predict: 0,
            on: false,
            r_on,
            r_off,
            w: 0.0,
            v6: 0.0,
            i_ports: [0.0; 3],
            v_c27: 0.0,
            v_b5: 0.0,
            v_h: 0.0,
            v1_oc: 0.0,
            r_th1,
            iter_last: 0,
            iter_max: 0,
            nonconverged: 0,
        }
    }

    /// One sample; returns V_C27 (V).
    ///
    /// * `on`, `v_on`: M253 pin 5 on, and its voltage when on;
    /// * `v_base3_prev`: TR3 base voltage of the previous sample (R50
    ///   source);
    /// * `i_d6`: D6 current imposed by the HB voice (its value of the
    ///   previous sample); `None`: D6 into R21 alone.
    #[inline]
    pub fn step(&mut self, on: bool, v_on: f64, v_base3_prev: f64, i_d6: Option<f64>) -> f64 {
        if on != self.on {
            // The edge sample and the next one: the jump of the M253 reaches
            // port A through C22 also one sample later (at the gate off).
            self.predict = 2;
            self.on = on;
            if self
                .leaves
                .0
                .set_resistance(if on { self.r_on } else { self.r_off })
            {
                self.dirty = true;
            }
        }
        self.leaves.0.set_voltage(if on { v_on } else { 0.0 });
        self.leaves.6.set_voltage(v_base3_prev);
        if self.dirty {
            self.dirty = false;
            self.junction.refresh(&mut self.leaves);
        }
        let h = self.junction.collect(&mut self.leaves);
        let z = *self.junction.z();
        let vt_t = Self::TR5_NF * Self::VT_27C;
        let vt_d = Self::D_N * Self::VT_27C;
        let k_e = Self::TR5_IS * (1.0 + 1.0 / Self::TR5_BF);
        let k_b = 1.0 / (Self::TR5_BF + 1.0);
        let (mut w, mut v6) = (self.w, self.v6);
        if let Some(i6) = i_d6 {
            // The HB's D6 turning on or off moves the imposed current by
            // about 0.1 mA and the TR5 junction by a few volts.
            let jump = (i6 - self.i_ports[2]).abs() > Self::I_D6_JUMP;
            if self.predict > 0 || jump {
                w = Self::predict_w(&h, &z, i6, k_e, k_b, vt_t, vt_d).unwrap_or(w);
            }
        }
        self.predict = self.predict.saturating_sub(1);
        let mut converged = false;
        let mut it = 0;
        while it < Self::MAXIT {
            it += 1;
            let (ex, dex) = lexp(w / vt_t);
            let (ie, die) = (k_e * (ex - 1.0), k_e * dex / vt_t);
            let (ib, dib) = (k_b * ie, k_b * die);
            let (ic, dic) = (ie - ib, die - dib);
            let u = 1.0 + ie / Self::D_IS;
            let v_a = w + vt_d * u.ln();
            let dv_a = 1.0 + vt_d * die / (Self::D_IS * u);
            let (i6, di6) = match i_d6 {
                None => {
                    let (e6, de6) = lexp(v6 / vt_d);
                    (Self::D_IS * (e6 - 1.0), Self::D_IS * de6 / vt_d)
                }
                Some(i) => (i, 0.0),
            };
            let i_n = [ib, -ic, i6];
            let f_a = v_a - (h[0] - z[0][0] * i_n[0] - z[0][1] * i_n[1] - z[0][2] * i_n[2]);
            let f6 = v6 - (h[2] - z[2][0] * i_n[0] - z[2][1] * i_n[1] - z[2][2] * i_n[2]);
            let j_aw = dv_a + z[0][0] * dib - z[0][1] * dic;
            let j_a6 = z[0][2] * di6;
            let j_6w = z[2][0] * dib - z[2][1] * dic;
            let j_66 = 1.0 + z[2][2] * di6;
            let det = j_aw * j_66 - j_a6 * j_6w;
            let dw = (-(f_a * j_66 - j_a6 * f6) / det).clamp(-Self::STEP, Self::STEP);
            let d6 = -(j_aw * f6 - j_6w * f_a) / det;
            // With i_d6 imposed, v6 is linear: no step limit.
            let d6 = if i_d6.is_some() {
                d6
            } else {
                d6.clamp(-Self::STEP, Self::STEP)
            };
            w += dw;
            v6 += d6;
            if dw.abs() < Self::TOL && d6.abs() < Self::TOL {
                converged = true;
                break;
            }
        }
        if !converged {
            self.nonconverged += 1;
        }
        self.iter_last = it;
        self.iter_max = self.iter_max.max(it);
        self.w = w;
        self.v6 = v6;
        let (ex, _) = lexp(w / vt_t);
        let ie = k_e * (ex - 1.0);
        let ib = k_b * ie;
        let i6 = match i_d6 {
            None => {
                let (e6, _) = lexp(v6 / vt_d);
                Self::D_IS * (e6 - 1.0)
            }
            Some(i) => i,
        };
        self.i_ports = [ib, -(ie - ib), i6];
        self.junction.distribute(&mut self.leaves, &self.i_ports);
        let v = *self.junction.v_nodes();
        self.v_b5 = v[VB];
        self.v_c27 = self.leaves.5.wave_to_voltage();
        // Thevenin of v1 seen by D6: no leaf joins v1 and h, so r_th1 is the
        // diagonal entry of the junction inverse for v1 (Ki[v1][D6]).
        self.r_th1 = self.junction.ki()[V1][2];
        self.v1_oc = v[V1] + self.r_th1 * self.i_ports[2];
        self.v_h = v[H];
        self.v_c27
    }

    /// Newton starting point for `w` at a gate edge, with the D6 current `i6`
    /// imposed. With `I_b = k_b·I_e`, `−I_c = −(1 − k_b)·I_e`, port A reads
    /// `drop(I_e) + c·I_e = rhs`, where `drop` is the voltage of the TR5
    /// base-emitter junction plus D7 and `c = Z₀₀·k_b − Z₀₁·(1 − k_b)`; four
    /// fixed-point steps `I_e ← (rhs − drop(I_e))/c` from the linear limit
    /// `rhs/c`. With `rhs ≤ 0` the pair is reverse biased and carries at most
    /// the saturation current of the TR5 junction, far below that of D7: the
    /// junction takes the whole voltage, `w ≈ rhs`. `None` when the current is
    /// too small for the fixed point to contract (its factor, about `(n·Vt +
    /// n_D·Vt)/(c·I_e)`, above 0.1): the Newton starts from the previous `w`.
    fn predict_w(
        h: &[f64; 3],
        z: &[[f64; 3]; 3],
        i6: f64,
        k_e: f64,
        k_b: f64,
        vt_t: f64,
        vt_d: f64,
    ) -> Option<f64> {
        let c = z[0][0] * k_b - z[0][1] * (1.0 - k_b);
        let rhs = h[0] - z[0][2] * i6;
        if c <= 0.0 {
            return None;
        }
        if rhs <= 0.0 {
            return Some(rhs);
        }
        let mut ie: f64 = rhs / c;
        for _ in 0..4 {
            let drop = vt_t * (1.0 + ie / k_e).ln() + vt_d * (1.0 + ie / Self::D_IS).ln();
            ie = (rhs - drop) / c;
            if ie <= 0.0 {
                return None;
            }
        }
        if (vt_t + vt_d) / (c * ie) > 0.1 {
            return None;
        }
        Some(vt_t * (1.0 + ie / k_e).ln())
    }

    /// `(v1_oc, r_th1)`: Thevenin of the M253 pin 5 / C22 node seen by D6,
    /// from the last step (py78drums `NoiseVoices.hb_line`).
    pub fn hb_line(&self) -> (f64, f64) {
        (self.v1_oc, self.r_th1)
    }

    /// V_C27 after the last step (V).
    pub fn v_c27(&self) -> f64 {
        self.v_c27
    }

    /// TR5 base voltage after the last step (V).
    pub fn v_b5(&self) -> f64 {
        self.v_b5
    }

    /// HB line voltage after the last step (V): the line only when the step
    /// ran without `i_d6`.
    pub fn v_h(&self) -> f64 {
        self.v_h
    }

    /// Port currents `[I_b, −I_c, I_D6]` after the last step (A).
    pub fn i_ports(&self) -> &[f64; 3] {
        &self.i_ports
    }

    /// The linear junction (matrices, node voltages).
    pub fn junction(&self) -> &RTypeJunction<7, 5, 3, 2> {
        &self.junction
    }

    /// Newton iterations of the last step.
    pub fn iter_last(&self) -> usize {
        self.iter_last
    }

    /// Largest number of Newton iterations so far.
    pub fn iter_max(&self) -> usize {
        self.iter_max
    }

    /// Steps whose Newton did not converge within [`MAXIT`](Self::MAXIT).
    pub fn nonconverged(&self) -> u64 {
        self.nonconverged
    }
}

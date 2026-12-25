// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Noise voices: snare drum, long and short cymbal, maracas (Practical
//! Electronics, Jan 1978, Fig. 6). Port of py78drums `pe78/noise_voices.py`
//! (`NoiseVoices`) and `pe78/noise.py`.
//!
//! The voices share the noise of TR2 through node N, and the two
//! collectors share the balance pot VR9 and the output R55/C31: they are one
//! circuit, [`NoiseVoices`], made of four sections:
//!
//! | Section of `NoiseVoices` | Module | Root |
//! |---|---|---|
//! | A: snare front end (`_SnareFrontEnd`) | [`snare_front`] | [`RTypeJunction`](crate::nlroot::RTypeJunction) with its own 2-D Newton |
//! | M: maracas branch (`_build_mr`) | [`maracas`] | [`RTypeNlRoot`](crate::nlroot::RTypeNlRoot), D8 and D9 |
//! | B: bases of TR3/TR4, noise node, cymbal branches (`_build_bases`) | [`bases`] | [`RTypeNlRoot`](crate::nlroot::RTypeNlRoot), two base-emitter junctions |
//! | C: collectors and output (`_build_collectors`, `_step_collectors`) | [`collectors`] | srwdf `RootParallelNAdaptor<3>` |
//!
//! Per sample, in the order of py78drums: A (with the TR3 base voltage of
//! the previous sample); M (with the TR4 base, ENV, as a Thevenin of the
//! previous sample); B (with V_C27 of this sample and V_C26 of the previous
//! one); C (with the collector currents `hFE·I_b`). The noise level is
//! [`source`], where the model departs from py78drums since version 0.2.0.

pub mod bases;
pub mod collectors;
pub mod maracas;
pub mod snare_front;
pub mod source;

pub use collectors::Collectors;
pub use snare_front::SnareFrontEnd;

use srwdf::node::{WdfNode, WdfRoot};

use crate::devices::m253;
use bases::BasesRoot;
use maracas::MaracasRoot;

/// Snare drum, long cymbal, short cymbal and maracas of Fig. 6
/// (py78drums `NoiseVoices`).
#[derive(Debug)]
pub struct NoiseVoices {
    /// Section A: snare front end.
    pub sd: SnareFrontEnd,
    /// Section M: maracas branch.
    pub maracas: MaracasRoot,
    /// Section B: bases, noise node and cymbal branches.
    pub bases: BasesRoot,
    /// Section C: collectors and output.
    pub collectors: Collectors,
    fs: f64,
    vr8_pos: f64,
    /// Node N per unit of the noise sample (V).
    noise_v: f64,
    on_lc: bool,
    on_sc: bool,
    on_mr: bool,
    v_b3: f64,
    v_n: f64,
    v_env: f64,
    v_c23: f64,
    v_c24: f64,
    v_c25: f64,
    v_c26: f64,
    v_a: f64,
    ic3: f64,
    ic4: f64,
    r_pi4: f64,
}

impl NoiseVoices {
    /// M253 output voltage when on (V).
    pub const V_ON: f64 = m253::V_ON;
    /// M253 source resistance when on (Ω).
    pub const R_ON: f64 = m253::R_ON;
    /// M253 source resistance when off (Ω).
    pub const R_OFF: f64 = m253::R_OFF;

    /// R51 (Ω), TR3 base to ground.
    pub const R51: f64 = 1e6;
    /// R52 (Ω), TR4 base to ground.
    pub const R52: f64 = 1e6;
    /// C28 (F), noise node to the TR3 base.
    pub const C28: f64 = 4.7e-9;
    /// C29 (F), noise node to the TR4 base.
    pub const C29: f64 = 4.7e-9;
    /// Current gain of TR3 and TR4 (as in py78drums: the BC547B collector law
    /// at V_BE = 0.62 V).
    pub const HFE: f64 = 322.0;
    /// Thermal voltage of the base laws (V).
    pub const VT: f64 = 26e-3;
    /// TR3 base saturation current (A).
    pub const IS_B3: f64 = 7.035e-17;
    /// TR4 base saturation current (A), calibrated on the long cymbal.
    pub const IS_B4: f64 = 7.035e-17;
    /// Lower bound of the TR4 input resistance (Ω).
    pub const R_PI_MIN: f64 = 500.0;
    /// Upper bound of the TR4 input resistance (Ω).
    pub const R_PI_MAX: f64 = 10e6;

    /// R47 (Ω), long cymbal.
    pub const R47: f64 = 1e6;
    /// C23 (F), long cymbal.
    pub const C23: f64 = 0.33e-6;
    /// R42 (Ω), short cymbal.
    pub const R42: f64 = 10e3;
    /// C24 (F), short cymbal.
    pub const C24: f64 = 68e-9;
    /// R44 (Ω), short cymbal.
    pub const R44: f64 = 1e6;
    /// R43 (Ω), maracas.
    pub const R43: f64 = 22e3;
    /// C25 (F), maracas.
    pub const C25: f64 = 0.22e-6;
    /// R45 (Ω), maracas.
    pub const R45: f64 = 100e3;
    /// C26 (F), maracas.
    pub const C26: f64 = 0.1e-6;
    /// R46 (Ω), maracas to the TR4 base.
    pub const R46: f64 = 470e3;
    /// kT/q at 27 °C, as LTspice (V).
    pub const VT_27C: f64 = 25.852e-3;
    /// 1N4148 (D8, D9): saturation current (A).
    pub const D_IS: f64 = 2.52e-9;
    /// 1N4148 emission coefficient.
    pub const D_N: f64 = 1.752;

    /// Default VR9 wiper position (see [`Collectors`]).
    pub const VR9_POS_DEFAULT: f64 = Collectors::VR9_POS_DEFAULT;
    /// Default VR8 wiper position (VR8U 90 kΩ, see [`source`]).
    pub const VR8_POS_DEFAULT: f64 = source::VR8_POS_DEFAULT;

    /// The noise voices at sample rate `fs` (Hz), VR9 at `vr9_pos` (0 to 1),
    /// at rest.
    pub fn new(fs: f64, vr9_pos: f64) -> Self {
        Self {
            sd: SnareFrontEnd::new(fs, Self::R_ON, Self::R_OFF),
            maracas: maracas::maracas_root(fs),
            bases: bases::bases_root(fs),
            collectors: Collectors::new(fs, vr9_pos),
            fs,
            vr8_pos: source::VR8_POS_DEFAULT,
            noise_v: Self::noise_volts(fs, source::VR8_POS_DEFAULT),
            on_lc: false,
            on_sc: false,
            on_mr: false,
            v_b3: 0.0,
            v_n: 0.0,
            v_env: 0.0,
            v_c23: 0.0,
            v_c24: 0.0,
            v_c25: 0.0,
            v_c26: 0.0,
            v_a: 0.0,
            ic3: 0.0,
            ic4: 0.0,
            r_pi4: Self::R_PI_MAX,
        }
    }

    /// Set the VR9 wiper position (0 to 1).
    pub fn set_vr9(&mut self, pos: f64) {
        self.collectors.set_vr9(pos);
    }

    /// VR9 wiper position (0 to 1).
    pub fn vr9_pos(&self) -> f64 {
        self.collectors.vr9_pos()
    }

    /// Thevenin voltage at node N per unit of the noise sample (V).
    fn noise_volts(fs: f64, vr8_pos: f64) -> f64 {
        source::noise_amp(fs) * vr8_pos
    }

    /// Set the VR8 wiper position (0 to 1): both the resistance seen from C28
    /// and C29 and the share of the TR2 noise at node N (see [`source`]).
    pub fn set_vr8(&mut self, pos: f64) {
        self.vr8_pos = pos;
        self.noise_v = Self::noise_volts(self.fs, pos);
        if self
            .bases
            .leaves
            .3
            .set_resistance(source::vr8_resistance(pos))
        {
            self.bases.request_refresh();
        }
    }

    /// VR8 wiper position (0 to 1).
    pub fn vr8_pos(&self) -> f64 {
        self.vr8_pos
    }

    /// One sample.
    ///
    /// * `v_sd`, `v_lc`, `v_sc`, `v_mr`: M253 gates of the snare, long
    ///   cymbal, short cymbal and maracas (above 0.5 V: on);
    /// * `noise`: unit-variance noise sample;
    /// * `hb_i_d6`: D6 current of the HB voice (its value of the previous
    ///   sample); `None`: the HB line is R21 alone.
    ///
    /// Returns the voltage on RLoad (V).
    #[inline]
    pub fn tick(
        &mut self,
        v_sd: f64,
        v_lc: f64,
        v_sc: f64,
        v_mr: f64,
        noise: f64,
        hb_i_d6: Option<f64>,
    ) -> f64 {
        let th = m253::GATE_THRESHOLD;
        let r_src = |on: bool| if on { Self::R_ON } else { Self::R_OFF };
        let v_src = |on: bool| if on { Self::V_ON } else { 0.0 };
        let (on_lc, on_sc, on_mr) = (v_lc > th, v_sc > th, v_mr > th);
        if on_lc != self.on_lc {
            self.on_lc = on_lc;
            if self.bases.leaves.5.p1.p1.set_resistance(r_src(on_lc)) {
                self.bases.request_refresh();
            }
        }
        if on_sc != self.on_sc {
            self.on_sc = on_sc;
            if self.bases.leaves.6.p2.p2.p2.set_resistance(r_src(on_sc)) {
                self.bases.request_refresh();
            }
        }
        if on_mr != self.on_mr {
            self.on_mr = on_mr;
            if self.maracas.leaves.0.set_resistance(r_src(on_mr)) {
                self.maracas.request_refresh();
            }
            // D8, D9 jump at the edge: Newton from their prediction.
            self.maracas.request_predict();
        }
        self.bases.leaves.5.p1.p1.set_voltage(v_src(on_lc));
        // Short cymbal: the source is on the ground side of its branch.
        self.bases.leaves.6.p2.p2.p2.set_voltage(-v_src(on_sc));
        self.maracas.leaves.0.set_voltage(v_src(on_mr));

        // A: snare front end (TR3 base of the previous sample).
        let v_c27 = self.sd.step(v_sd > th, Self::V_ON, self.v_b3, hb_i_d6);

        // Maracas port of the bases root: C26 of the previous sample.
        self.bases.leaves.8.set_voltage(self.v_c26);

        // M: maracas, ENV seen as a Thevenin of the previous sample.
        let r_lc = self.bases.leaves.5.p1.p1.resistance();
        let r_sc = self.bases.leaves.6.p2.p2.p2.resistance();
        let r_th = 1.0
            / (1.0 / (Self::R47 + r_lc)
                + 1.0 / (Self::R42 + Self::R44 + r_sc)
                + 1.0 / Self::R52
                + 1.0 / self.r_pi4);
        let i_r46 = (self.v_c26 - self.v_env) / Self::R46;
        if self.maracas.leaves.5.set_resistance(Self::R46 + r_th) {
            self.maracas.request_refresh();
        }
        self.maracas.leaves.5.set_voltage(self.v_env - r_th * i_r46);
        self.maracas.cycle();
        self.v_c26 = self.maracas.leaves.4.wave_to_voltage();
        self.v_c25 = self.maracas.leaves.2.wave_to_voltage();
        self.v_a = self.maracas.v_nodes()[1];

        // B: bases (TR3, TR4) with the shared noise node.
        self.bases.leaves.0.set_voltage(v_c27);
        self.bases.leaves.3.set_voltage(noise * self.noise_v);
        self.bases.cycle();
        let v = *self.bases.v_nodes();
        (self.v_b3, self.v_n, self.v_env) = (v[0], v[1], v[2]);
        self.v_c23 = self.bases.leaves.5.p1.p2.wave_to_voltage();
        self.v_c24 = self.bases.leaves.6.p2.p1.wave_to_voltage();
        let i_b = *self.bases.i_ports();
        self.ic3 = Self::HFE * i_b[0];
        self.ic4 = Self::HFE * i_b[1];
        let ic4 = self.ic4.max(1e-15);
        self.r_pi4 = (Self::HFE * Self::VT / ic4).clamp(Self::R_PI_MIN, Self::R_PI_MAX);

        // C: collectors and output.
        self.collectors.tick(self.ic3, self.ic4)
    }

    /// `(v1_oc, r_th1)` of the snare front end for the HB voice: the M253
    /// pin 5 / C22 node seen by D6, from the last tick.
    pub fn hb_line(&self) -> (f64, f64) {
        self.sd.hb_line()
    }

    /// Sample rate (Hz).
    pub fn sample_rate(&self) -> f64 {
        self.fs
    }

    /// TR2 voltage per unit of the noise sample (V).
    pub fn noise_amp(&self) -> f64 {
        source::noise_amp(self.fs)
    }

    /// V_C27 after the last tick (V).
    pub fn v_c27(&self) -> f64 {
        self.sd.v_c27()
    }

    /// TR5 base voltage after the last tick (V).
    pub fn v_b5(&self) -> f64 {
        self.sd.v_b5()
    }

    /// TR3 base voltage after the last tick (V).
    pub fn v_b3(&self) -> f64 {
        self.v_b3
    }

    /// Noise node N after the last tick, deviation from +12 V (V).
    pub fn v_n(&self) -> f64 {
        self.v_n
    }

    /// TR4 base (ENV) after the last tick (V).
    pub fn v_env(&self) -> f64 {
        self.v_env
    }

    /// V_C23 after the last tick (V).
    pub fn v_c23(&self) -> f64 {
        self.v_c23
    }

    /// V_C24 after the last tick (V).
    pub fn v_c24(&self) -> f64 {
        self.v_c24
    }

    /// V_C25 after the last tick (V).
    pub fn v_c25(&self) -> f64 {
        self.v_c25
    }

    /// V_C26 after the last tick (V).
    pub fn v_c26(&self) -> f64 {
        self.v_c26
    }

    /// Node A of the maracas (C25, D8, D9) after the last tick (V).
    pub fn v_a(&self) -> f64 {
        self.v_a
    }

    /// TR3 collector current after the last tick (A).
    pub fn ic3(&self) -> f64 {
        self.ic3
    }

    /// TR4 collector current after the last tick (A).
    pub fn ic4(&self) -> f64 {
        self.ic4
    }

    /// TR3 collector voltage after the last tick, deviation from +12 V (V).
    pub fn v_col3(&self) -> f64 {
        self.collectors.v_col3()
    }

    /// TR4 collector voltage after the last tick, deviation from +12 V (V).
    pub fn v_col4(&self) -> f64 {
        self.collectors.v_col4()
    }

    /// Output voltage on RLoad after the last tick (V).
    pub fn v_out(&self) -> f64 {
        self.collectors.v_out()
    }

    /// Largest number of Newton iterations so far over the three nonlinear
    /// roots (snare front end, maracas, bases).
    pub fn iter_max(&self) -> usize {
        self.sd
            .iter_max()
            .max(self.maracas.iter_max())
            .max(self.bases.iter_max())
    }

    /// Samples whose Newton did not converge, over the three nonlinear roots.
    pub fn nonconverged(&self) -> u64 {
        self.sd.nonconverged() + self.maracas.nonconverged() + self.bases.nonconverged()
    }
}

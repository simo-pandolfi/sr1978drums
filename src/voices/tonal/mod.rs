// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tonal voices: bass drum, hi bongo, low bongo, claves and conga (Practical
//! Electronics, Jan 1978, Fig. 7; the conga is not in PE78, from SGS-Ates
//! Technical Note 131). Port of py78drums `pe78/twint.py` and the tonal part
//! of `pe78/drums.py`.
//!
//! | Type | Circuit | py78drums |
//! |---|---|---|
//! | [`TwinTDrum`] | edge detector and twin-T oscillator around a CD4011A gate | `TwinTDrum` (`d6=False`) |
//! | [`TwinTDrumD6`] | the same with D6: the hi bongo line driven by the snare | `TwinTDrum` (`d6=True`) |
//! | [`TonalDrum`] | `TwinTDrum` and the output network (R41, C21, RLoad) | `TonalDrum` |
//! | [`TonalDrumD6`] | `TwinTDrumD6` and the output network | `TonalDrum` (`d6=True`) |
//! | [`C21Filter`] | the output network of a tonal voice | `TonalDrum` (`_b_c21`, …) |
//! | [`TonalParams`] | component values of a voice | `BDO_PARAMS`, … |

pub mod twin_t;

pub use twin_t::{TwinTDrum, TwinTDrumD6};

use crate::devices::cd4011::{Cd4011Gate, VmOutOfRange};

/// Component values of a tonal voice (py78drums `*_PARAMS`; VR4 alone,
/// [`TwinTDrum`] adds R10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TonalParams {
    /// R14 (Ω), M253 output to ground.
    pub r14: f64,
    /// R15 (Ω), C8–R13 node to ground.
    pub r15: f64,
    /// R13 (Ω), in series with D2.
    pub r13: f64,
    /// C8 (F).
    pub c8: f64,
    /// R11 (Ω).
    pub r11: f64,
    /// R12 (Ω).
    pub r12: f64,
    /// R16 (Ω).
    pub r16: f64,
    /// C5 (F).
    pub c5: f64,
    /// C6 (F).
    pub c6: f64,
    /// C7 (F).
    pub c7: f64,
    /// VR4 (Ω), the potentiometer alone.
    pub vr4: f64,
    /// R41 (Ω), output to the instrument bus.
    pub r41: f64,
}

impl TonalParams {
    /// Bass drum (`BDO_PARAMS`).
    pub const BD: Self = Self::with(150e-9, [150e-9, 47e-9, 47e-9], 148e3);
    /// Conga (`CONGA_PARAMS`).
    pub const CD: Self = Self::with(56e-9, [56e-9, 18e-9, 18e-9], 149e3);
    /// Hi bongo (`HBONGO_PARAMS`).
    pub const HB: Self = Self::with(33e-9, [33e-9, 10e-9, 10e-9], 148e3);
    /// Low bongo (`LBONGO_PARAMS`).
    pub const LB: Self = Self::with(47e-9, [47e-9, 15e-9, 15e-9], 149e3);
    /// Claves (`CLAVES_PARAMS`).
    pub const CL: Self = Self::with(4.7e-9, [4.7e-9, 1.5e-9, 1.5e-9], 150e3);

    /// The five voices with their py78drums short names.
    pub const ALL: [(&'static str, Self); 5] = [
        ("bd", Self::BD),
        ("cd", Self::CD),
        ("hb", Self::HB),
        ("lb", Self::LB),
        ("cl", Self::CL),
    ];

    /// Values shared by the five voices (R14 12k, R15 47k, R13 27k, R11 and
    /// R12 68k, R16 10k, R41 390k), with C8, [C5, C6, C7] and VR4.
    const fn with(c8: f64, c: [f64; 3], vr4: f64) -> Self {
        Self {
            r14: 12e3,
            r15: 47e3,
            r13: 27e3,
            c8,
            r11: 68e3,
            r12: 68e3,
            r16: 10e3,
            c5: c[0],
            c6: c[1],
            c7: c[2],
            vr4,
            r41: 390e3,
        }
    }

    /// Parameters of a voice by its py78drums short name (`bd`, `cd`, `hb`,
    /// `lb`, `cl`).
    pub fn by_name(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
    }
}

/// Output network of a tonal voice (py78drums `TonalDrum`, C4/C4b).
///
/// The five tonal stages are joined through their own R41 before the single
/// C21, which feeds RLoad (the pre-amplifier input VR10). With one voice
/// active and the others at AC ground, the joined node is a Thevenin source
/// `(V_n3/N, R41/N)`, `N = 5`; C21 and RLoad make a bilinear high-pass with
/// `τ_p = C21·(R41/N + RLoad)`, `τ_z = C21·RLoad`. The state of C21 starts at
/// `V_dc/N`, so the output starts at 0 V.
#[derive(Debug, Clone, Copy)]
pub struct C21Filter {
    b0: f64,
    b1: f64,
    a1: f64,
    x1: f64,
    y1: f64,
}

impl C21Filter {
    /// Coupling capacitor C21, shared by the tonal voices (F).
    pub const C21: f64 = 0.22e-6;
    /// Pre-amplifier input VR10 (Ω).
    pub const RLOAD: f64 = 10e3;
    /// Tonal stages joined before C21.
    pub const N_TONAL: f64 = 5.0;

    /// Network at sample rate `fs` (Hz) for a voice with output resistor
    /// `r41` (Ω), at rest with the gate output at `v_dc` (V).
    pub fn new(fs: f64, r41: f64, v_dc: f64) -> Self {
        let r_th = r41 / Self::N_TONAL;
        let tau_p = Self::C21 * (r_th + Self::RLOAD);
        let tau_z = Self::C21 * Self::RLOAD;
        let k = 2.0 * fs;
        let a0 = 1.0 + k * tau_p;
        let mut f = Self {
            b0: k * tau_z / a0,
            b1: -k * tau_z / a0,
            a1: (1.0 - k * tau_p) / a0,
            x1: 0.0,
            y1: 0.0,
        };
        f.reset(v_dc);
        f
    }

    /// One sample: `v_n3` is the gate output voltage (absolute); returns the
    /// voltage on the pre-amplifier input (V).
    #[inline]
    pub fn process(&mut self, v_n3: f64) -> f64 {
        let x = v_n3 / Self::N_TONAL;
        let y = self.b0 * x + self.b1 * self.x1 - self.a1 * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    /// At rest with the gate output at `v_dc` (V): output 0 V.
    pub fn reset(&mut self, v_dc: f64) {
        self.x1 = v_dc / Self::N_TONAL;
        self.y1 = 0.0;
    }
}

/// A tonal voice with its output network (py78drums `TonalDrum`).
#[derive(Debug)]
pub struct TonalDrum {
    /// The voice.
    pub voice: TwinTDrum,
    /// The output network.
    pub c21: C21Filter,
}

impl TonalDrum {
    /// Coupling capacitor C21 (F), see [`C21Filter`].
    pub const C21: f64 = C21Filter::C21;
    /// Pre-amplifier input VR10 (Ω).
    pub const RLOAD: f64 = C21Filter::RLOAD;
    /// Tonal stages joined before C21.
    pub const N_TONAL: f64 = C21Filter::N_TONAL;

    /// Voice at sample rate `fs` (Hz) with `params` and gate switching
    /// voltage `vm` (V).
    pub fn new(fs: f64, params: &TonalParams, vm: f64) -> Result<Self, VmOutOfRange> {
        let voice = TwinTDrum::new(fs, params, vm)?;
        let c21 = C21Filter::new(fs, params.r41, voice.v_dc());
        Ok(Self { voice, c21 })
    }

    /// Voice with the default gate ([`Cd4011Gate::VM_DEFAULT`]).
    pub fn with_default_gate(fs: f64, params: &TonalParams) -> Self {
        Self::new(fs, params, Cd4011Gate::VM_DEFAULT).expect("default vm is in range")
    }

    /// One sample: `v_trigger` is the M253 gate; returns the voltage on the
    /// pre-amplifier input (V).
    #[inline]
    pub fn tick(&mut self, v_trigger: f64) -> f64 {
        let v = self.voice.process_sample(v_trigger);
        self.c21.process(v)
    }

    /// Set VR4 (Ω) at control rate (py78drums `set_decay`).
    pub fn set_decay(&mut self, vr4: f64) {
        self.voice.set_vr4(vr4);
    }

    /// Back to the DC operating point, output at 0 V.
    pub fn reset(&mut self) {
        self.voice.reset();
        self.c21.reset(self.voice.v_dc());
    }
}

/// The hi bongo with D6 and its output network (py78drums `TonalDrum`,
/// `d6=True`).
#[derive(Debug)]
pub struct TonalDrumD6 {
    /// The voice.
    pub voice: TwinTDrumD6,
    /// The output network.
    pub c21: C21Filter,
}

impl TonalDrumD6 {
    /// Voice at sample rate `fs` (Hz) with `params` and gate switching
    /// voltage `vm` (V).
    pub fn new(fs: f64, params: &TonalParams, vm: f64) -> Result<Self, VmOutOfRange> {
        let voice = TwinTDrumD6::new(fs, params, vm)?;
        let c21 = C21Filter::new(fs, params.r41, voice.v_dc());
        Ok(Self { voice, c21 })
    }

    /// Hi bongo with the default gate.
    pub fn hi_bongo(fs: f64) -> Self {
        Self::new(fs, &TonalParams::HB, Cd4011Gate::VM_DEFAULT).expect("default vm is in range")
    }

    /// One sample: `v_trigger` is the hi bongo M253 gate, `line` the snare
    /// line of the same sample (`NoiseVoices::hb_line`, `None` with the
    /// snare idle); returns the voltage on the pre-amplifier input (V).
    #[inline]
    pub fn tick(&mut self, v_trigger: f64, line: Option<(f64, f64)>) -> f64 {
        let v = self.voice.process_sample(v_trigger, line);
        self.c21.process(v)
    }

    /// Set VR4 (Ω) at control rate.
    pub fn set_decay(&mut self, vr4: f64) {
        self.voice.set_vr4(vr4);
    }

    /// Back to the DC operating point, output at 0 V.
    pub fn reset(&mut self) {
        self.voice.reset();
        self.c21.reset(self.voice.v_dc());
    }
}

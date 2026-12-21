// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Collectors and output of the noise voices: section C of py78drums
//! `NoiseVoices` (`_build_collectors`, `_step_collectors`).
//!
//! One linear WDF rooted at the wiper W of the balance pot VR9, with three
//! branches in parallel:
//!
//! | Port | Branch | Tree |
//! |---|---|---|
//! | 0 | TR3 collector | `VR9U + ((Ic3 ∥ R53) ∥ (L1 + Rser)) ∥ C30` |
//! | 1 | TR4 collector | `VR9L + ((Ic4 ∥ R54) ∥ (L2 + Rser))` |
//! | 2 | output | `R55 + (C31 + RLoad)` |
//!
//! The collector currents enter as Norton sources turned into Thevenin
//! sources, `V = −Ic·R53` (`−Ic·R54`): `Ic` flows out of the collector node,
//! into the transistor. The +12 V rail is AC ground, so the collector
//! voltages are deviations from +12 V. RLoad (10 kΩ) is the pre-amplifier
//! input VR10; it sits inside two series adaptors and its port voltage is the
//! opposite of the output node voltage, so `v_out = −V(RLoad)`, as in
//! py78drums.
//!
//! # Root: speed rather than adherence to pywdf
//!
//! py78drums builds this junction as a pywdf `RootRTypeAdaptor` with the
//! parallel scattering matrix (`b = S·a`, O(N²)). Here it is an srwdf
//! [`RootParallelNAdaptor<_, 3>`], which computes the same scattering in O(N)
//! without the matrix: it is faster, but it rounds differently, so the
//! comparison with py78drums uses a tolerance (expected relative error
//! ~1e-15) instead of bit equality. The alternative closer to pywdf is
//! `RootRTypeAdaptor` with the parallel scattering matrix: the test
//! `matches_rtype_root` in `tests/collectors.rs` runs both on the same tree
//! and measures the difference.
//!
//! # Example
//! ```
//! use sr1978drums::voices::noise::Collectors;
//!
//! let mut c = Collectors::new(96_000.0, Collectors::VR9_POS_DEFAULT);
//! let v = c.tick(1e-3, 0.0); // 1 mA from TR3, nothing from TR4
//! assert!(v.is_finite());
//! assert!(c.v_col3() < 0.0); // the collector node is pulled below +12 V
//! ```

use srwdf::adaptors::{ParallelAdaptor, RootParallelNAdaptor, SeriesAdaptor};
use srwdf::elements::{Capacitor, Inductor, ResistiveVoltageSource, Resistor};
use srwdf::node::{WdfNode, WdfRoot};

/// Branch of the TR3 collector: `VR9U + ((Ic3 ∥ R53) ∥ (L1 + Rser)) ∥ C30`.
pub type Tr3Branch = SeriesAdaptor<
    Resistor,
    ParallelAdaptor<
        ParallelAdaptor<ResistiveVoltageSource, SeriesAdaptor<Inductor, Resistor>>,
        Capacitor,
    >,
>;

/// Branch of the TR4 collector: `VR9L + ((Ic4 ∥ R54) ∥ (L2 + Rser))`.
pub type Tr4Branch = SeriesAdaptor<
    Resistor,
    ParallelAdaptor<ResistiveVoltageSource, SeriesAdaptor<Inductor, Resistor>>,
>;

/// Output branch: `R55 + (C31 + RLoad)`.
pub type OutputBranch = SeriesAdaptor<Resistor, SeriesAdaptor<Capacitor, Resistor>>;

/// The three branches, in port order.
pub type Branches = (Tr3Branch, Tr4Branch, OutputBranch);

/// WDF tree of [`Collectors`].
pub type CollectorsTree = RootParallelNAdaptor<Branches, 3>;

/// Collectors of TR3 and TR4, balance pot VR9 and output R55/C31 on RLoad.
///
/// Input: the collector currents `Ic3`, `Ic4` (A) of each sample. Output:
/// the voltage on RLoad (V). Values and names as in py78drums
/// `NoiseVoices`.
#[derive(Debug)]
pub struct Collectors {
    /// WDF tree: `root.ports.0` TR3 branch, `root.ports.1` TR4 branch,
    /// `root.ports.2` output branch (see the module documentation).
    pub root: CollectorsTree,
    fs: f64,
    vr9_pos: f64,
    v_col3: f64,
    v_col4: f64,
    v_out: f64,
}

impl Collectors {
    /// L1, L2 (H).
    pub const L1: f64 = 100e-3;
    /// TR3 collector load R53 (Ω).
    pub const R53: f64 = 4700.0;
    /// C30 across the TR3 collector (F).
    pub const C30: f64 = 0.02e-6;
    /// L2 (H).
    pub const L2: f64 = 100e-3;
    /// TR4 collector load R54 (Ω).
    pub const R54: f64 = 4700.0;
    /// Series resistance of L1 and L2 (Ω), from the LTspice reference (as in
    /// py78drums; the parallel resistance of the inductor model is left out).
    pub const L_RSER: f64 = 61.662;
    /// Balance pot VR9, linear (Ω).
    pub const VR9: f64 = 220e3;
    /// Default VR9 wiper position: VR9U = 34 kΩ, VR9L = 186 kΩ (it was
    /// 80 kΩ / 140 kΩ, the value of py78drums).
    pub const VR9_POS_DEFAULT: f64 = 34e3 / 220e3;
    /// Output resistor R55 (Ω).
    pub const R55: f64 = 22e3;
    /// Output capacitor C31 (F).
    pub const C31: f64 = 0.1e-6;
    /// Pre-amplifier input VR10 (Ω).
    pub const RLOAD: f64 = 10e3;
    /// Lower bound of each VR9 half (Ω), as in py78drums.
    pub const VR9_MIN: f64 = 1.0;

    /// Create the circuit at sample rate `fs` (Hz) with VR9 wiper position
    /// `vr9_pos` (0 to 1, VR9U = `vr9_pos`·VR9).
    pub fn new(fs: f64, vr9_pos: f64) -> Self {
        Self {
            root: RootParallelNAdaptor::new(Self::branches(fs, vr9_pos)),
            fs,
            vr9_pos,
            v_col3: 0.0,
            v_col4: 0.0,
            v_out: 0.0,
        }
    }

    /// The three branches at rest, in port order, for sample rate `fs` and
    /// VR9 position `vr9_pos`. Used by [`new`](Self::new); public so that the
    /// same tree can be put under another root (see `tests/collectors.rs`).
    pub fn branches(fs: f64, vr9_pos: f64) -> Branches {
        let (vr9u, vr9l) = Self::vr9_halves(vr9_pos);
        let tr3 = SeriesAdaptor::new(
            Resistor::new(vr9u),
            ParallelAdaptor::new(
                ParallelAdaptor::new(
                    ResistiveVoltageSource::new(Self::R53),
                    SeriesAdaptor::new(Inductor::new(Self::L1, fs), Resistor::new(Self::L_RSER)),
                ),
                Capacitor::new(Self::C30, fs),
            ),
        );
        let tr4 = SeriesAdaptor::new(
            Resistor::new(vr9l),
            ParallelAdaptor::new(
                ResistiveVoltageSource::new(Self::R54),
                SeriesAdaptor::new(Inductor::new(Self::L2, fs), Resistor::new(Self::L_RSER)),
            ),
        );
        let out = SeriesAdaptor::new(
            Resistor::new(Self::R55),
            SeriesAdaptor::new(Capacitor::new(Self::C31, fs), Resistor::new(Self::RLOAD)),
        );
        (tr3, tr4, out)
    }

    /// VR9U and VR9L (Ω) for a wiper position, each at least
    /// [`VR9_MIN`](Self::VR9_MIN) (py78drums `set_vr9`).
    fn vr9_halves(pos: f64) -> (f64, f64) {
        (
            (pos * Self::VR9).max(Self::VR9_MIN),
            ((1.0 - pos) * Self::VR9).max(Self::VR9_MIN),
        )
    }

    /// Set the VR9 wiper position (0 to 1); applied at the next
    /// [`tick`](Self::tick).
    pub fn set_vr9(&mut self, pos: f64) {
        self.vr9_pos = pos;
        let (vr9u, vr9l) = Self::vr9_halves(pos);
        let p = &mut self.root.ports;
        let changed_u = p.0.p1.set_resistance(vr9u);
        let changed_l = p.1.p1.set_resistance(vr9l);
        if changed_u || changed_l {
            self.root.request_refresh();
        }
    }

    /// One sample with collector currents `ic3`, `ic4` (A, flowing out of
    /// the collector nodes into the transistors); returns the output voltage
    /// on RLoad (V).
    #[inline]
    pub fn tick(&mut self, ic3: f64, ic4: f64) -> f64 {
        let p = &mut self.root.ports;
        p.0.p2.p1.p1.set_voltage(-ic3 * Self::R53);
        p.1.p2.p1.set_voltage(-ic4 * Self::R54);
        self.root.cycle();
        let p = &self.root.ports;
        self.v_col3 = p.0.p2.p2.wave_to_voltage();
        self.v_col4 = p.1.p2.p1.wave_to_voltage();
        self.v_out = -p.2.p2.p2.wave_to_voltage();
        self.v_out
    }

    /// Reset the wave state and the outputs; the component values are kept.
    pub fn reset(&mut self) {
        WdfRoot::reset(&mut self.root);
        self.v_col3 = 0.0;
        self.v_col4 = 0.0;
        self.v_out = 0.0;
    }

    /// Sample rate (Hz).
    pub fn sample_rate(&self) -> f64 {
        self.fs
    }

    /// VR9 wiper position (0 to 1).
    pub fn vr9_pos(&self) -> f64 {
        self.vr9_pos
    }

    /// TR3 collector voltage after the last tick, deviation from +12 V (V).
    pub fn v_col3(&self) -> f64 {
        self.v_col3
    }

    /// TR4 collector voltage after the last tick, deviation from +12 V (V):
    /// the node of R54 and L2 + Rser.
    pub fn v_col4(&self) -> f64 {
        self.v_col4
    }

    /// Output voltage on RLoad after the last tick (V).
    pub fn v_out(&self) -> f64 {
        self.v_out
    }
}

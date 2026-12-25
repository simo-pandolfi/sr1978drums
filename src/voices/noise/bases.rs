// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bases of TR3 and TR4 with the shared noise node and the cymbal branches:
//! section B of py78drums `NoiseVoices` (`_build_bases`,
//! `_build_cymbal_branches`).
//!
//! | Node | | Leaf | Nodes | | Port | Nodes |
//! |---|---|---|---|---|---|---|
//! | 0 B3 (TR3 base) | | 0 R50 source (V = V_C27) | B3–GND | | 0 TR3 base-emitter | B3–GND |
//! | 1 N (noise node) | | 1 R51 | B3–GND | | 1 TR4 base-emitter | ENV–GND |
//! | 2 ENV (TR4 base) | | 2 C28 | B3–N | | | |
//! | | | 3 TR2 noise through VR8 | N–GND | | | |
//! | | | 4 C29 | N–ENV | | | |
//! | | | 5 long cymbal branch | GND–ENV | | | |
//! | | | 6 short cymbal branch | GND–ENV | | | |
//! | | | 7 R52 | ENV–GND | | | |
//! | | | 8 maracas port (R46, V = V_C26) | ENV–GND | | | |
//!
//! The cymbal branches are sub-trees; their port voltage is −V_ENV (series
//! adaptor convention, as py78drums), hence the orientation GND–ENV:
//!
//! * long cymbal: `(M253 pin LC ∥ C23) + R47`;
//! * short cymbal: `R44 + (C24 ∥ (R42 + M253 pin SC))`, the source on the
//!   ground side (its voltage is negated).
//!
//! Both base-emitter junctions are Shockley laws (`Is_b`, `Vt`), solved
//! together by Newton at the root; the noise goes through them (no
//! small-signal model).

use srwdf::adaptors::{ParallelAdaptor, SeriesAdaptor};
use srwdf::elements::{Capacitor, ResistiveVoltageSource, Resistor};

use crate::devices::diode::Shockley;
use crate::nlroot::{GND, NewtonSettings, RTypeNlRoot};

use super::{NoiseVoices, source};

/// Long cymbal branch: `(M253 pin LC ∥ C23) + R47`.
pub type LcBranch = SeriesAdaptor<ParallelAdaptor<ResistiveVoltageSource, Capacitor>, Resistor>;

/// Short cymbal branch: `R44 + (C24 ∥ (R42 + M253 pin SC))`.
pub type ScBranch = SeriesAdaptor<
    Resistor,
    ParallelAdaptor<Capacitor, SeriesAdaptor<Resistor, ResistiveVoltageSource>>,
>;

/// Leaves of the bases root, in the order of the module table.
pub type BasesLeaves = (
    ResistiveVoltageSource,
    Resistor,
    Capacitor,
    ResistiveVoltageSource,
    Capacitor,
    LcBranch,
    ScBranch,
    Resistor,
    ResistiveVoltageSource,
);

/// Bases root: 9 leaves, 3 nodes, 2 Shockley ports.
pub type BasesRoot = RTypeNlRoot<BasesLeaves, [Shockley; 2], 9, 3, 2>;

const B3: usize = 0;
const N: usize = 1;
const ENV: usize = 2;

/// Build the bases root at sample rate `fs` (Hz), at rest.
pub fn bases_root(fs: f64) -> BasesRoot {
    type Nv = NoiseVoices;
    let lc: LcBranch = SeriesAdaptor::new(
        ParallelAdaptor::new(
            ResistiveVoltageSource::new(Nv::R_OFF),
            Capacitor::new(Nv::C23, fs),
        ),
        Resistor::new(Nv::R47),
    );
    let sc: ScBranch = SeriesAdaptor::new(
        Resistor::new(Nv::R44),
        ParallelAdaptor::new(
            Capacitor::new(Nv::C24, fs),
            SeriesAdaptor::new(
                Resistor::new(Nv::R42),
                ResistiveVoltageSource::new(Nv::R_OFF),
            ),
        ),
    );
    let leaves: BasesLeaves = (
        ResistiveVoltageSource::new(super::SnareFrontEnd::R50),
        Resistor::new(Nv::R51),
        Capacitor::new(Nv::C28, fs),
        ResistiveVoltageSource::new(source::vr8_resistance(source::VR8_POS_DEFAULT)),
        Capacitor::new(Nv::C29, fs),
        lc,
        sc,
        Resistor::new(Nv::R52),
        ResistiveVoltageSource::new(Nv::R46),
    );
    RTypeNlRoot::new(
        leaves,
        [
            (B3, GND),
            (B3, GND),
            (B3, N),
            (N, GND),
            (N, ENV),
            (GND, ENV),
            (GND, ENV),
            (ENV, GND),
            (ENV, GND),
        ],
        [(B3, GND), (ENV, GND)],
        [
            Shockley::new(Nv::IS_B3, Nv::VT),
            Shockley::new(Nv::IS_B4, Nv::VT),
        ],
        NewtonSettings::default(),
    )
}

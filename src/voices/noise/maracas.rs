// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Maracas branch: section M of py78drums `NoiseVoices` (`_build_mr`).
//!
//! | Node | | Leaf | Nodes | | Port | Nodes |
//! |---|---|---|---|---|---|---|
//! | 0 S (M253 pin MR) | | 0 M253 pin MR | S–GND | | 0 D8 (anode at ground) | A–GND |
//! | 1 A (C25–D8–D9) | | 1 R43 | S–GND | | 1 D9 | A–K |
//! | 2 K (D9 cathode, R45) | | 2 C25 | S–A | | | |
//! | 3 M (C26, R46) | | 3 R45 | K–M | | | |
//! | | | 4 C26 | M–GND | | | |
//! | | | 5 ENV branch (R46 + R_th, V_th) | M–GND | | | |
//!
//! The ENV branch is the Thevenin of the TR4 base seen through R46, from the
//! previous sample: its resistance contains `R_th`, which depends on the TR4
//! input resistance and changes almost every sample, so the junction matrices
//! change almost every sample (py78drums caches them by resistance values,
//! without limit). A change of one leaf alone updates them with a rank-one
//! correction; they are recomputed after [`RANK_ONE_MAX`] updates in a row and
//! when two leaves change in the same sample (the M253 output with the ENV
//! branch). D8 and D9 are 1N4148 diodes (LTspice `standard.dio`).

use srwdf::elements::{Capacitor, ResistiveVoltageSource, Resistor};

use crate::devices::diode::Shockley;
use crate::nlroot::{GND, NewtonSettings, RTypeNlRoot};

use super::NoiseVoices;

/// Leaves of the maracas root, in the order of the module table.
pub type MaracasLeaves = (
    ResistiveVoltageSource,
    Resistor,
    Capacitor,
    Resistor,
    Capacitor,
    ResistiveVoltageSource,
);

/// Maracas root: 6 leaves, 4 nodes, 2 diode ports.
pub type MaracasRoot = RTypeNlRoot<MaracasLeaves, [Shockley; 2], 6, 4, 2>;

const S: usize = 0;
const A: usize = 1;
const K: usize = 2;
const M: usize = 3;

/// Rank-one updates of the maracas matrices in a row before a recomputation.
/// The measured outputs of the noise voices stay within about 3e-12 of their
/// peak against the recomputation (2.5e-12 in 3 s of hits at 48 and 96 kHz; 16
/// updates: 8e-13, no limit: 1.8e-10 and growing); the recomputation every 256
/// samples costs about 0.3 ns per sample.
pub const RANK_ONE_MAX: u32 = 256;

/// Build the maracas root at sample rate `fs` (Hz), at rest.
pub fn maracas_root(fs: f64) -> MaracasRoot {
    type Nv = NoiseVoices;
    let nvt = Nv::D_N * Nv::VT_27C;
    let leaves: MaracasLeaves = (
        ResistiveVoltageSource::new(Nv::R_OFF),
        Resistor::new(Nv::R43),
        Capacitor::new(Nv::C25, fs),
        Resistor::new(Nv::R45),
        Capacitor::new(Nv::C26, fs),
        ResistiveVoltageSource::new(Nv::R46 + 1.0 / (1.0 / Nv::R47 + 1.0 / Nv::R52)),
    );
    let mut root = RTypeNlRoot::new(
        leaves,
        [(S, GND), (S, GND), (S, A), (K, M), (M, GND), (M, GND)],
        [(A, GND), (A, K)],
        [
            Shockley::reversed(Nv::D_IS, nvt),
            Shockley::new(Nv::D_IS, nvt),
        ],
        NewtonSettings::default(),
    );
    root.set_rank_one_max(RANK_ONE_MAX);
    root
}

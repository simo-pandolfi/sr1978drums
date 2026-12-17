// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Concrete circuits of the drum machine.
//!
//! | Module | Circuit | py78drums |
//! |---|---|---|
//! | [`noise`] | Noise voices: snare, long and short cymbal, maracas (Fig. 6) | `pe78/noise_voices.py` (`NoiseVoices`) |
//! | [`tonal`] | Tonal voices: bass drum, bongos, claves, conga (Fig. 7) | `pe78/twint.py`, `pe78/drums.py` (`TonalDrum`) |

pub mod noise;
pub mod tonal;

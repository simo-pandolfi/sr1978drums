// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Laws of the nonlinear components, for the ports of
//! [`RTypeNlRoot`](crate::nlroot::RTypeNlRoot).
//!
//! | Module | Contents | py78drums |
//! |---|---|---|
//! | [`diode`] | `lexp`, Shockley law of a diode or base-emitter junction | `pe78/wdf_nlroot.py` (`lexp`, `diode_law`), `NoiseVoices._shockley` |
//! | [`cd4011`] | CD4011A gate with the inputs tied (square-law MOS stacks) | `pe78/twint.py` (`_mos`, `CD4011AGate`) |
//! | [`m253`] | M253 trigger outputs as switched sources | `pe78/m253.py` |

pub mod cd4011;
pub mod diode;
pub mod m253;

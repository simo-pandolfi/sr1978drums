// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! M253 trigger outputs as seen by the voices (py78drums `pe78/m253.py`).
//!
//! Each output is a switched resistive source; the voice input is a gate
//! (above [`GATE_THRESHOLD`]: on):
//!
//! * on: [`V_ON`] behind [`R_ON`] (5.2 V minus the 1N4148 drop of the
//!   output stage at the end of the charge);
//! * off: 0 V behind [`R_OFF`] (the diode is reverse biased, the output is
//!   open).

/// Output voltage when on (V).
pub const V_ON: f64 = 4.85;
/// Source resistance when on (Ω).
pub const R_ON: f64 = 350.0;
/// Source resistance when off (Ω): open.
pub const R_OFF: f64 = 1e12;
/// Gate input level above which the output is on (V).
pub const GATE_THRESHOLD: f64 = 0.5;

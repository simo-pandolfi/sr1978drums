// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # sr1978drums — the PE 1978 drum machine with wave digital filters
//!
//! Real-time Rust implementation of the drum machine published in
//! *Practical Electronics*, January 1978, ported from the Python model
//! [py78drums](https://github.com/simo-pandolfi/py78drums) (`pe78/`) and
//! built on the `srwdf` wave digital filter library.
//!
//! Every circuit is checked against py78drums running on the corrected
//! pywdf (pywdf-ref), through the Python bindings in `py_wrapper/`.
//!
//! ## Crate structure
//!
//! Modules are organised by layer; the README maps each one to the py78drums
//! file it comes from.
//!
//! | Module | Contents | py78drums |
//! |---|---|---|
//! | [`nlroot`] | R-type root with coupled nonlinear ports (Newton on the port voltages) | `pe78/wdf_nlroot.py` (`RTypeNLRoot`) |
//! | [`devices`] | Laws of the nonlinear components | `lexp`, `diode_law`, … |
//! | [`voices`] | Concrete circuits of the drum machine | `pe78/noise_voices.py`, … |
//! | [`machine`] | The whole machine and the output bus, without the sequencer | `sequencer/wdf_rithm.py` (`synthesize`), `pe78/drums.py` (`bus_load_gains`) |
//! | [`linalg`] | Dense solves on fixed-size arrays | (`numpy.linalg`) |
//!
//! ## Conventions
//!
//! * Arithmetic in `f64`, as srwdf and py78drums.
//! * No allocation, lock or dynamic dispatch in the per-sample `tick`; the
//!   WDF trees are concrete (monomorphised) types.
//! * Voltages and currents follow the py78drums names and signs (for
//!   example, collector voltages are deviations from the +12 V rail).

#![deny(unused_must_use)]

pub mod devices;
pub mod linalg;
pub mod machine;
pub mod nlroot;
pub mod spacing;
pub mod voices;

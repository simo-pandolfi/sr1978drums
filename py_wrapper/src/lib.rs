// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `sr1978drums_py`: Python bindings (PyO3) of the sr1978drums circuits, used
//! by the scripts in `tools/`: the comparisons with py78drums and the bench
//! (measurements, plots and WAV files).
//!
//! The classes wrap the production circuits of `sr1978drums`; they do not
//! re-implement any part of the WDF trees. Method names follow the py78drums
//! objects they are compared with. All arrays are `float64` numpy arrays,
//! like the sr1978drums arithmetic.

#![deny(unused_must_use)]

use pyo3::prelude::*;

pub mod machine;
pub mod noise;
pub mod tonal;

use machine::py_machine::{PyMachine, PyNoiseGenerator};
use noise::py_collectors::PyCollectors;
use noise::py_noise_voices::PyNoiseVoices;
use tonal::py_tonal::{PyTonalDrum, PyTonalDrumD6, PyTwinTDrum};

/// Entry point of the Python module: the function name must match
/// `[lib] name` in Cargo.toml.
#[pymodule]
fn sr1978drums_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCollectors>()?;
    m.add_class::<PyNoiseVoices>()?;
    m.add_class::<PyTwinTDrum>()?;
    m.add_class::<PyTonalDrum>()?;
    m.add_class::<PyTonalDrumD6>()?;
    m.add_class::<PyMachine>()?;
    m.add_class::<PyNoiseGenerator>()?;
    Ok(())
}

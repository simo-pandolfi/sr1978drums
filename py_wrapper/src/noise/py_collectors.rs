// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Python wrapper of `sr1978drums::voices::noise::Collectors` (py78drums
//! `NoiseVoices`, section C: `_step_collectors`, `set_vr9`).

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sr1978drums::voices::noise::Collectors;

/// Collectors and output of the noise voices
/// (`sr1978drums::voices::noise::Collectors`).
#[pyclass(name = "Collectors")]
pub struct PyCollectors {
    inner: Collectors,
}

type Block<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pymethods]
impl PyCollectors {
    /// `fs` in Hz; `vr9_pos` is the VR9 wiper position (0 to 1), default
    /// `Collectors::VR9_POS_DEFAULT` (34 kΩ / 220 kΩ; py78drums 80 kΩ).
    #[new]
    #[pyo3(signature = (fs, vr9_pos = None))]
    pub fn new(fs: f64, vr9_pos: Option<f64>) -> Self {
        Self {
            inner: Collectors::new(fs, vr9_pos.unwrap_or(Collectors::VR9_POS_DEFAULT)),
        }
    }

    /// py78drums `NoiseVoices.set_vr9`: applied at the next sample.
    pub fn set_vr9(&mut self, pos: f64) {
        self.inner.set_vr9(pos);
    }

    #[getter]
    pub fn vr9_pos(&self) -> f64 {
        self.inner.vr9_pos()
    }

    #[getter]
    pub fn fs(&self) -> f64 {
        self.inner.sample_rate()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// One sample (py78drums `_step_collectors(ic3, ic4)`): returns `v_out`.
    pub fn tick(&mut self, ic3: f64, ic4: f64) -> f64 {
        self.inner.tick(ic3, ic4)
    }

    /// `_V_col3` after the last sample.
    #[getter]
    pub fn v_col3(&self) -> f64 {
        self.inner.v_col3()
    }

    /// `_V_col4` after the last sample.
    #[getter]
    pub fn v_col4(&self) -> f64 {
        self.inner.v_col4()
    }

    /// `_V_out` after the last sample.
    #[getter]
    pub fn v_out(&self) -> f64 {
        self.inner.v_out()
    }

    /// Run `tick` over the arrays `ic3`, `ic4` (same length) without
    /// resetting; returns the arrays `(v_out, v_col3, v_col4)`.
    pub fn process_block<'py>(
        &mut self,
        py: Python<'py>,
        ic3: PyReadonlyArray1<'py, f64>,
        ic4: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Block<'py>> {
        let (ic3, ic4) = (ic3.as_array(), ic4.as_array());
        if ic3.len() != ic4.len() {
            return Err(PyValueError::new_err(format!(
                "ic3 and ic4 differ in length: {} and {}",
                ic3.len(),
                ic4.len()
            )));
        }
        let n = ic3.len();
        let (mut out, mut col3, mut col4) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for (&i3, &i4) in ic3.iter().zip(ic4.iter()) {
            out.push(self.inner.tick(i3, i4));
            col3.push(self.inner.v_col3());
            col4.push(self.inner.v_col4());
        }
        Ok((
            out.into_pyarray(py),
            col3.into_pyarray(py),
            col4.into_pyarray(py),
        ))
    }
}

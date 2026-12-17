// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Python wrappers of `sr1978drums::voices::tonal::{TwinTDrum, TonalDrum}`
//! (py78drums `TwinTDrum` without D6, `TonalDrum`).

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sr1978drums::devices::cd4011::Cd4011Gate;
use sr1978drums::voices::tonal::{TonalDrum, TonalDrumD6, TonalParams, TwinTDrum};

/// Parameters of a voice by name, with an optional VR4 override.
fn params(voice: &str, vr4: Option<f64>) -> PyResult<TonalParams> {
    let mut p = TonalParams::by_name(voice).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown tonal voice {voice:?}: expected bd, cd, hb, lb or cl"
        ))
    })?;
    if let Some(v) = vr4 {
        p.vr4 = v;
    }
    Ok(p)
}

/// One tonal voice without D6 (`sr1978drums::voices::tonal::TwinTDrum`).
#[pyclass(name = "TwinTDrum", unsendable)]
pub struct PyTwinTDrum {
    inner: TwinTDrum,
}

type Block3<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pymethods]
impl PyTwinTDrum {
    /// `voice`: `bd`, `cd`, `hb`, `lb` or `cl`; `vr4` overrides the VR4 of
    /// the voice (Ω); `vm`: gate switching voltage (V).
    #[new]
    #[pyo3(signature = (fs, voice, vr4 = None, vm = Cd4011Gate::VM_DEFAULT))]
    pub fn new(fs: f64, voice: &str, vr4: Option<f64>, vm: f64) -> PyResult<Self> {
        let p = params(voice, vr4)?;
        let inner = TwinTDrum::new(fs, &p, vm).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    pub fn set_vr4(&mut self, vr4: f64) {
        self.inner.set_vr4(vr4);
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// One sample (py78drums `process_sample(v_trigger)`): returns V_n3.
    pub fn process_sample(&mut self, v_trigger: f64) -> f64 {
        self.inner.process_sample(v_trigger)
    }

    /// Run `process_sample` over `v_trigger`; returns the arrays
    /// `(v_out, v_n1, i_d2)`.
    pub fn process_block<'py>(
        &mut self,
        py: Python<'py>,
        v_trigger: PyReadonlyArray1<'py, f64>,
    ) -> Block3<'py> {
        let x = v_trigger.as_array();
        let n = x.len();
        let (mut vo, mut v1, mut id) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for &v in x.iter() {
            vo.push(self.inner.process_sample(v));
            v1.push(self.inner.v_n1());
            id.push(self.inner.i_d2());
        }
        (
            vo.into_pyarray(py),
            v1.into_pyarray(py),
            id.into_pyarray(py),
        )
    }

    #[getter]
    pub fn v_dc(&self) -> f64 {
        self.inner.v_dc()
    }

    #[getter]
    pub fn v_in(&self) -> f64 {
        self.inner.v_in()
    }

    #[getter]
    pub fn v_out(&self) -> f64 {
        self.inner.v_out()
    }

    #[getter]
    pub fn v_n1(&self) -> f64 {
        self.inner.v_n1()
    }

    #[getter]
    pub fn i_d2(&self) -> f64 {
        self.inner.i_d2()
    }

    /// Largest number of Newton iterations so far.
    #[getter]
    pub fn iter_max(&self) -> usize {
        self.inner.root.iter_max()
    }

    /// Samples whose Newton did not converge.
    #[getter]
    pub fn nonconverged(&self) -> u64 {
        self.inner.root.nonconverged()
    }
}

/// Tonal voice with its output network
/// (`sr1978drums::voices::tonal::TonalDrum`).
#[pyclass(name = "TonalDrum", unsendable)]
pub struct PyTonalDrum {
    inner: TonalDrum,
}

#[pymethods]
impl PyTonalDrum {
    /// Same arguments as `TwinTDrum`.
    #[new]
    #[pyo3(signature = (fs, voice, vr4 = None, vm = Cd4011Gate::VM_DEFAULT))]
    pub fn new(fs: f64, voice: &str, vr4: Option<f64>, vm: f64) -> PyResult<Self> {
        let p = params(voice, vr4)?;
        let inner = TonalDrum::new(fs, &p, vm).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// py78drums `set_decay(vr4)`.
    pub fn set_decay(&mut self, vr4: f64) {
        self.inner.set_decay(vr4);
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// One sample (py78drums `tick(v_trigger)`): voltage on the pre-amp input.
    pub fn tick(&mut self, v_trigger: f64) -> f64 {
        self.inner.tick(v_trigger)
    }

    /// Run `tick` over `v_trigger`; returns the output array.
    pub fn process_block<'py>(
        &mut self,
        py: Python<'py>,
        v_trigger: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let y: Vec<f64> = v_trigger
            .as_array()
            .iter()
            .map(|&v| self.inner.tick(v))
            .collect();
        y.into_pyarray(py)
    }

    #[getter]
    pub fn iter_max(&self) -> usize {
        self.inner.voice.root.iter_max()
    }

    #[getter]
    pub fn nonconverged(&self) -> u64 {
        self.inner.voice.root.nonconverged()
    }
}

/// The hi bongo with D6 and its output network
/// (`sr1978drums::voices::tonal::TonalDrumD6`, py78drums `TonalDrum` with
/// `d6=True`).
#[pyclass(name = "TonalDrumD6", unsendable)]
pub struct PyTonalDrumD6 {
    inner: TonalDrumD6,
}

#[pymethods]
impl PyTonalDrumD6 {
    /// `voice`: normally `hb` (the only voice with D6 in PE78); `vr4`
    /// overrides its VR4 (Ω); `vm`: gate switching voltage (V).
    #[new]
    #[pyo3(signature = (fs, voice = "hb", vr4 = None, vm = Cd4011Gate::VM_DEFAULT))]
    pub fn new(fs: f64, voice: &str, vr4: Option<f64>, vm: f64) -> PyResult<Self> {
        let p = params(voice, vr4)?;
        let inner =
            TonalDrumD6::new(fs, &p, vm).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    pub fn set_decay(&mut self, vr4: f64) {
        self.inner.set_decay(vr4);
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// One sample (py78drums `tick(v_trigger, line=line)`); `line` is
    /// `NoiseVoices.hb_line()` of the same sample or `None`.
    #[pyo3(signature = (v_trigger, line = None))]
    pub fn tick(&mut self, v_trigger: f64, line: Option<(f64, f64)>) -> f64 {
        self.inner.tick(v_trigger, line)
    }

    /// D6 current after the last sample: `hb_i_d6` of the next
    /// `NoiseVoices.tick`.
    #[getter]
    pub fn i_d6(&self) -> f64 {
        self.inner.voice.i_d6()
    }

    /// Gate output V_n3 after the last sample.
    #[getter]
    pub fn v_out(&self) -> f64 {
        self.inner.voice.v_out()
    }

    #[getter]
    pub fn v_dc(&self) -> f64 {
        self.inner.voice.v_dc()
    }

    #[getter]
    pub fn i_d2(&self) -> f64 {
        self.inner.voice.i_d2()
    }

    #[getter]
    pub fn iter_max(&self) -> usize {
        self.inner.voice.root.iter_max()
    }

    #[getter]
    pub fn nonconverged(&self) -> u64 {
        self.inner.voice.root.nonconverged()
    }
}

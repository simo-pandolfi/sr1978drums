// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Python wrappers of `sr1978drums::machine::Machine` and
//! `sr1978drums::voices::noise::source::NoiseGenerator`.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sr1978drums::machine::{Machine, STEM_NAMES, TonalVoice, Trigger, Trimmers};
use sr1978drums::voices::noise::source::NoiseGenerator;

/// `(out, stems)` returned by `Machine.process_block`.
type Block<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

fn tonal_voice(name: &str) -> PyResult<TonalVoice> {
    TonalVoice::by_name(name).ok_or_else(|| {
        PyValueError::new_err(format!("unknown tonal voice {name:?} (bd, cl, lb, cd, hb)"))
    })
}

/// Unit-variance noise (sum of four uniforms).
#[pyclass(name = "NoiseGenerator", unsendable)]
pub struct PyNoiseGenerator {
    inner: NoiseGenerator,
}

#[pymethods]
impl PyNoiseGenerator {
    #[new]
    #[pyo3(signature = (seed = NoiseGenerator::SEED_DEFAULT))]
    pub fn new(seed: u64) -> Self {
        Self {
            inner: NoiseGenerator::new(seed),
        }
    }

    pub fn sample(&mut self) -> f64 {
        self.inner.sample()
    }

    /// `n` samples as an array.
    pub fn block<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
        let v: Vec<f64> = (0..n).map(|_| self.inner.sample()).collect();
        v.into_pyarray(py)
    }
}

/// The drum machine without the sequencer.
///
/// `Machine(fs, seed=None, vr4=None, vr8=None, vr9=None)`: `vr4` is a dict
/// `{voice: ohm}` (voices `bd`, `cl`, `lb`, `cd`, `hb`); missing values take
/// the defaults.
#[pyclass(name = "Machine", unsendable)]
pub struct PyMachine {
    inner: Machine,
}

#[pymethods]
impl PyMachine {
    #[classattr]
    const TRIGGERS: [&'static str; 9] = ["bd", "sd", "hb", "lb", "cd", "lc", "sc", "mr", "cl"];
    #[classattr]
    const STEMS: [&'static str; 6] = STEM_NAMES;

    #[new]
    #[pyo3(signature = (fs, seed = NoiseGenerator::SEED_DEFAULT, vr4 = None, vr8 = None, vr9 = None))]
    pub fn new(
        fs: f64,
        seed: u64,
        vr4: Option<std::collections::HashMap<String, f64>>,
        vr8: Option<f64>,
        vr9: Option<f64>,
    ) -> PyResult<Self> {
        let mut t = Trimmers::default();
        for (name, r) in vr4.unwrap_or_default() {
            t.vr4[tonal_voice(&name)? as usize] = r;
        }
        if let Some(p) = vr8 {
            t.vr8 = p;
        }
        if let Some(p) = vr9 {
            t.vr9 = p;
        }
        Ok(Self {
            inner: Machine::with_trimmers(fs, t, seed),
        })
    }

    pub fn set_vr4(&mut self, voice: &str, vr4: f64) -> PyResult<()> {
        self.inner.set_vr4(tonal_voice(voice)?, vr4);
        Ok(())
    }

    pub fn set_vr8(&mut self, pos: f64) {
        self.inner.set_vr8(pos);
    }

    pub fn set_vr9(&mut self, pos: f64) {
        self.inner.set_vr9(pos);
    }

    pub fn set_sample_rate(&mut self, fs: f64) {
        self.inner.set_sample_rate(fs);
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn reseed(&mut self, seed: u64) {
        self.inner.reseed(seed);
    }

    /// Trimmer settings: `{"vr4": {voice: ohm}, "vr8": pos, "vr9": pos}`.
    pub fn trimmers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.trimmers();
        let vr4 = PyDict::new(py);
        for v in TonalVoice::ALL {
            vr4.set_item(v.name(), t.vr4[v as usize])?;
        }
        let d = PyDict::new(py);
        d.set_item("vr4", vr4)?;
        d.set_item("vr8", t.vr8)?;
        d.set_item("vr9", t.vr9)?;
        Ok(d)
    }

    /// `(g_noise, g_tonal)`.
    #[getter]
    pub fn bus_gains(&self) -> (f64, f64) {
        self.inner.bus_gains()
    }

    #[getter]
    pub fn sample_rate(&self) -> f64 {
        self.inner.sample_rate()
    }

    /// Run the machine over `gates`, a bool array of shape `(n, 9)` (columns
    /// in `TRIGGERS` order). `noise`: optional unit-variance array of length
    /// `n`; without it the internal generator is used. Returns
    /// `(out, stems)`: the bus voltage `(n,)` and the raw voice outputs
    /// `(n, 6)` in `STEMS` order.
    #[pyo3(signature = (gates, noise = None))]
    pub fn process_block<'py>(
        &mut self,
        py: Python<'py>,
        gates: PyReadonlyArray2<'py, bool>,
        noise: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Block<'py>> {
        let g = gates.as_array();
        if g.ncols() != 9 {
            return Err(PyValueError::new_err("gates must have 9 columns"));
        }
        let n = g.nrows();
        let nz = noise.as_ref().map(|a| a.as_array());
        if let Some(a) = &nz
            && a.len() != n
        {
            return Err(PyValueError::new_err(
                "noise must have one value per row of gates",
            ));
        }
        let mut out = Vec::with_capacity(n);
        let mut stems = Vec::with_capacity(n * 6);
        for k in 0..n {
            let mut row = [false; 9];
            for t in Trigger::ALL {
                row[t as usize] = g[[k, t as usize]];
            }
            let y = match &nz {
                Some(a) => self.inner.tick_with_noise(&row, a[k]),
                None => self.inner.tick(&row),
            };
            out.push(y);
            stems.extend_from_slice(self.inner.stems());
        }
        let stems = numpy::ndarray::Array2::from_shape_vec((n, 6), stems)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((out.into_pyarray(py), stems.into_pyarray(py)))
    }

    #[getter]
    pub fn iter_max(&self) -> usize {
        self.inner.iter_max()
    }

    #[getter]
    pub fn nonconverged(&self) -> u64 {
        self.inner.nonconverged()
    }
}

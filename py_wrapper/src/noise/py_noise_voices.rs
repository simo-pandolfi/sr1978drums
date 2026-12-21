// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Python wrapper of `sr1978drums::voices::noise::NoiseVoices` (py78drums
//! `NoiseVoices`).

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sr1978drums::voices::noise::NoiseVoices;

/// Observables recorded by `process_block`, as py78drums `NoiseVoices`
/// attributes without the leading `_V_`/`_`.
const OBSERVABLES: [&str; 15] = [
    "out", "v_c27", "v_b5", "v_b3", "v_n", "v_env", "v_c23", "v_c24", "v_c25", "v_c26", "v_a",
    "ic3", "ic4", "v_col3", "v_col4",
];

fn observe(nv: &NoiseVoices, out: f64) -> [f64; 15] {
    [
        out,
        nv.v_c27(),
        nv.v_b5(),
        nv.v_b3(),
        nv.v_n(),
        nv.v_env(),
        nv.v_c23(),
        nv.v_c24(),
        nv.v_c25(),
        nv.v_c26(),
        nv.v_a(),
        nv.ic3(),
        nv.ic4(),
        nv.v_col3(),
        nv.v_col4(),
    ]
}

/// Snare, long and short cymbal, maracas
/// (`sr1978drums::voices::noise::NoiseVoices`).
#[pyclass(name = "NoiseVoices", unsendable)]
pub struct PyNoiseVoices {
    inner: NoiseVoices,
}

#[pymethods]
impl PyNoiseVoices {
    /// `fs` in Hz; `vr9_pos`: VR9 wiper position (0 to 1), default
    /// `NoiseVoices::VR9_POS_DEFAULT` (34 kΩ / 220 kΩ; py78drums 80 kΩ).
    #[new]
    #[pyo3(signature = (fs, vr9_pos = None))]
    pub fn new(fs: f64, vr9_pos: Option<f64>) -> Self {
        Self {
            inner: NoiseVoices::new(fs, vr9_pos.unwrap_or(NoiseVoices::VR9_POS_DEFAULT)),
        }
    }

    pub fn set_vr9(&mut self, pos: f64) {
        self.inner.set_vr9(pos);
    }

    /// VR8 wiper position (0 to 1); not in py78drums (VR8U fixed at 90 kΩ,
    /// the default).
    pub fn set_vr8(&mut self, pos: f64) {
        self.inner.set_vr8(pos);
    }

    /// Circuit constants used by the bench (time constants of the hold
    /// capacitors, TR4 base law).
    #[staticmethod]
    pub fn constants<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in [
            ("R47", NoiseVoices::R47),
            ("C23", NoiseVoices::C23),
            ("R42", NoiseVoices::R42),
            ("C24", NoiseVoices::C24),
            ("R44", NoiseVoices::R44),
            ("R46", NoiseVoices::R46),
            ("C26", NoiseVoices::C26),
            ("C27", sr1978drums::voices::noise::SnareFrontEnd::C27),
            ("R50", sr1978drums::voices::noise::SnareFrontEnd::R50),
            ("HFE", NoiseVoices::HFE),
            ("VT", NoiseVoices::VT),
            ("IS_B4", NoiseVoices::IS_B4),
            ("V_ON", NoiseVoices::V_ON),
        ] {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// One sample (py78drums `tick(v_sd, v_lc, v_sc, v_mr, noise,
    /// hb_i_d6)`; the noise sample is required).
    #[pyo3(signature = (v_sd, v_lc, v_sc, v_mr, noise, hb_i_d6 = None))]
    pub fn tick(
        &mut self,
        v_sd: f64,
        v_lc: f64,
        v_sc: f64,
        v_mr: f64,
        noise: f64,
        hb_i_d6: Option<f64>,
    ) -> f64 {
        self.inner.tick(v_sd, v_lc, v_sc, v_mr, noise, hb_i_d6)
    }

    /// `(v1_oc, r_th1)` for the HB voice (py78drums `hb_line()`).
    pub fn hb_line(&self) -> (f64, f64) {
        self.inner.hb_line()
    }

    /// Run `tick` over the gate arrays and the noise array (same length),
    /// HB line R21 alone; returns a dict of arrays: `out` and the
    /// observables `v_c27`, `v_b5`, `v_b3`, `v_n`, `v_env`, `v_c23`, `v_c24`,
    /// `v_c25`, `v_c26`, `v_a`, `ic3`, `ic4`, `v_col3`, `v_col4`.
    pub fn process_block<'py>(
        &mut self,
        py: Python<'py>,
        v_sd: PyReadonlyArray1<'py, f64>,
        v_lc: PyReadonlyArray1<'py, f64>,
        v_sc: PyReadonlyArray1<'py, f64>,
        v_mr: PyReadonlyArray1<'py, f64>,
        noise: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (sd, lc, sc, mr, nz) = (
            v_sd.as_array(),
            v_lc.as_array(),
            v_sc.as_array(),
            v_mr.as_array(),
            noise.as_array(),
        );
        let n = sd.len();
        if [lc.len(), sc.len(), mr.len(), nz.len()]
            .iter()
            .any(|&m| m != n)
        {
            return Err(PyValueError::new_err(
                "all arrays must have the same length",
            ));
        }
        let mut cols: Vec<Vec<f64>> = (0..OBSERVABLES.len())
            .map(|_| Vec::with_capacity(n))
            .collect();
        for k in 0..n {
            let out = self.inner.tick(sd[k], lc[k], sc[k], mr[k], nz[k], None);
            for (c, x) in cols.iter_mut().zip(observe(&self.inner, out)) {
                c.push(x);
            }
        }
        let d = PyDict::new(py);
        for (name, c) in OBSERVABLES.iter().zip(cols) {
            d.set_item(name, c.into_pyarray(py))?;
        }
        Ok(d)
    }

    #[getter]
    pub fn v_out(&self) -> f64 {
        self.inner.v_out()
    }

    #[getter]
    pub fn v_c27(&self) -> f64 {
        self.inner.v_c27()
    }

    #[getter]
    pub fn v_env(&self) -> f64 {
        self.inner.v_env()
    }

    #[getter]
    pub fn v_b3(&self) -> f64 {
        self.inner.v_b3()
    }

    #[getter]
    pub fn v_c26(&self) -> f64 {
        self.inner.v_c26()
    }

    #[getter]
    pub fn ic3(&self) -> f64 {
        self.inner.ic3()
    }

    #[getter]
    pub fn ic4(&self) -> f64 {
        self.inner.ic4()
    }

    /// Largest number of Newton iterations so far (three roots).
    #[getter]
    pub fn iter_max(&self) -> usize {
        self.inner.iter_max()
    }

    /// Samples whose Newton did not converge (three roots).
    #[getter]
    pub fn nonconverged(&self) -> u64 {
        self.inner.nonconverged()
    }
}

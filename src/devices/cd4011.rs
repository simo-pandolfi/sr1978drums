// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CD4011A NAND with the inputs tied, used as an inverter in the tonal
//! voices: port of py78drums `pe78/twint.py` (`_mos`, `CD4011AGate`).
//!
//! Two NMOS in series pull the output down, two PMOS in parallel pull it up.
//! Each stack is one square-law (Shichman–Hodges) device with the same `K`: `I
//! = K/2·Vov²·(1 + λ·Vds)` in saturation, `K·(Vov·Vds − Vds²/2)·(1 + λ·Vds)`
//! in triode, 0 below threshold. `VDD = 5 V`; thresholds 1.5 V at the default
//! switching voltage (RCA File No. 479, Fig. 7.7); `K` from 0.5 mA at the
//! switching point; `λ` tuned so that the bass drum self-oscillates above VR4
//! = 189.5 kΩ (as in py78drums).
//!
//! Chip parameter `vm` (switching voltage, 1.5 … 3.5 V): the N and P
//! thresholds move in opposite directions so that the unloaded gate switches
//! at `vm`. py78drums finds the shift with `scipy.optimize.brentq`; here it is
//! a bisection to machine precision, as is the DC operating point
//! ([`Cd4011Gate::dc_point`]).

/// Square-law MOS with channel-length modulation (py78drums `_mos`).
///
/// `vov = V_GS − V_T`, `vds = V_DS` (negative: drain and source swapped).
/// Returns `(i, di/dvov, di/dvds)`, `i` from drain to source.
#[inline]
pub fn mos(k: f64, lam: f64, vov: f64, vds: f64) -> (f64, f64, f64) {
    if vds < 0.0 {
        let (i, du, dw) = mos(k, lam, vov - vds, -vds);
        return (-i, -du, du + dw);
    }
    if vov <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let m = 1.0 + lam * vds;
    if vds >= vov {
        // saturation
        let q = 0.5 * k * vov * vov;
        (q * m, k * vov * m, q * lam)
    } else {
        // triode
        let q = k * (vov * vds - 0.5 * vds * vds);
        (q * m, k * vds * m, k * (vov - vds) * m + q * lam)
    }
}

/// `vm` outside the range 1.5 … 3.5 V of [`Cd4011Gate::set_vm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VmOutOfRange(pub f64);

impl std::fmt::Display for VmOutOfRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "vm = {} V outside 1.5 ... 3.5 V", self.0)
    }
}

impl std::error::Error for VmOutOfRange {}

/// Root of `f` on `[lo, hi]` (sign change required) by bisection, until the
/// interval cannot be split further in `f64`.
fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let f_lo = f(lo);
    debug_assert!(f_lo * f(hi) <= 0.0, "bisect: no sign change");
    loop {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            return mid;
        }
        let f_mid = f(mid);
        if f_mid == 0.0 {
            return mid;
        }
        if (f_mid > 0.0) == (f_lo > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

/// CD4011A gate with the inputs tied (py78drums `CD4011AGate`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cd4011Gate {
    vm: f64,
    vtn: f64,
    vtp: f64,
}

impl Cd4011Gate {
    /// Supply (V).
    pub const VDD: f64 = 5.0;
    /// N and P threshold at `vm` = 2.5 V (V).
    pub const VT0: f64 = 1.5;
    /// Stack current at the switching point (A).
    pub const I_M: f64 = 0.5e-3;
    /// Channel-length modulation (1/V), tuned (as in py78drums).
    pub const LAM: f64 = 0.0190638;
    /// Default switching voltage (V).
    pub const VM_DEFAULT: f64 = 2.5;
    /// `K = 2·I_M / ((VDD/2 − VT0)²·(1 + λ·VDD/2))` (A/V²).
    pub const K: f64 = 2.0 * Self::I_M
        / ((Self::VDD / 2.0 - Self::VT0)
            * (Self::VDD / 2.0 - Self::VT0)
            * (1.0 + Self::LAM * Self::VDD / 2.0));

    /// Gate with switching voltage `vm` (V), 1.5 … 3.5.
    pub fn new(vm: f64) -> Result<Self, VmOutOfRange> {
        let mut g = Self {
            vm: Self::VM_DEFAULT,
            vtn: Self::VT0,
            vtp: Self::VT0,
        };
        g.set_vm(vm)?;
        Ok(g)
    }

    /// Move the N and P thresholds in opposite directions (`VT0 ± d`) so
    /// that the unloaded gate switches at `vm`.
    pub fn set_vm(&mut self, vm: f64) -> Result<(), VmOutOfRange> {
        if !(1.5..=3.5).contains(&vm) {
            return Err(VmOutOfRange(vm));
        }
        let current_at = |d: f64| {
            let g = Self {
                vm,
                vtn: Self::VT0 + d,
                vtp: Self::VT0 - d,
            };
            g.current(vm, vm).0
        };
        let d = bisect(current_at, -1.45, 1.45);
        self.vm = vm;
        self.vtn = Self::VT0 + d;
        self.vtp = Self::VT0 - d;
        Ok(())
    }

    /// Switching voltage (V).
    pub fn vm(&self) -> f64 {
        self.vm
    }

    /// NMOS and PMOS thresholds (V).
    pub fn thresholds(&self) -> (f64, f64) {
        (self.vtn, self.vtp)
    }

    /// Output current from the output node to ground (NMOS minus PMOS) and
    /// its derivatives: `(i, di/dv_in, di/dv_out)`.
    #[inline]
    pub fn current(&self, v_in: f64, v_out: f64) -> (f64, f64, f64) {
        let (i_n, gn, on) = mos(Self::K, Self::LAM, v_in - self.vtn, v_out);
        let (i_p, gp, op) = mos(
            Self::K,
            Self::LAM,
            Self::VDD - v_in - self.vtp,
            Self::VDD - v_out,
        );
        (i_n - i_p, gn + gp, on + op)
    }

    /// DC operating point `V_dc`: input and output at the same voltage, the
    /// gate driving `r_load` to ground.
    pub fn dc_point(&self, r_load: f64) -> f64 {
        bisect(|v| self.current(v, v).0 + v / r_load, 0.0, Self::VDD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_matches_py78drums() {
        // 2·0.5e-3 / (1² · (1 + 0.0190638·2.5)) = 0.95449… mA/V²
        let k = 2.0 * 0.5e-3 / (1.0 * (1.0 + 0.0190638 * 2.5));
        assert!((Cd4011Gate::K - k).abs() < 1e-18);
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let g = Cd4011Gate::new(2.2).unwrap();
        let h = 1e-6;
        for &(vi, vo) in &[(2.2, 2.2), (1.0, 4.5), (3.9, 0.3), (2.6, 2.0), (0.5, 5.3)] {
            let (_, di, do_) = g.current(vi, vo);
            let fi = (g.current(vi + h, vo).0 - g.current(vi - h, vo).0) / (2.0 * h);
            let fo = (g.current(vi, vo + h).0 - g.current(vi, vo - h).0) / (2.0 * h);
            assert!((di - fi).abs() < 1e-8, "({vi}, {vo}): {di} vs {fi}");
            assert!((do_ - fo).abs() < 1e-8, "({vi}, {vo}): {do_} vs {fo}");
        }
    }

    /// Thresholds and DC point (R41 = 390 kΩ) of py78drums `CD4011AGate`
    /// (v0.2.0-rc.2 on pywdf-ref 7cdf940, brentq): the bisection agrees to a
    /// few ulp.
    #[test]
    fn switching_voltage_and_dc_point() {
        let py78drums = [
            (
                1.5,
                0.49090096623089385,
                2.509099033769106,
                1.4980964017435234,
            ),
            (2.5, 1.5, 1.5, 2.4968278005678872),
            (
                3.5,
                2.509099033769106,
                0.49090096623089385,
                3.4955580221441145,
            ),
        ];
        for (vm, vtn, vtp, v_dc) in py78drums {
            let g = Cd4011Gate::new(vm).unwrap();
            assert!(g.current(vm, vm).0.abs() < 1e-17, "vm {vm}");
            let (n, p) = g.thresholds();
            assert!(
                (n - vtn).abs() < 1e-14 && (p - vtp).abs() < 1e-14,
                "vm {vm}"
            );
            let v = g.dc_point(390e3);
            assert!((g.current(v, v).0 + v / 390e3).abs() < 1e-18);
            assert!((v - v_dc).abs() < 1e-14, "vm {vm}: V_dc {v} vs {v_dc}");
        }
        assert_eq!(Cd4011Gate::new(1.4), Err(VmOutOfRange(1.4)));
        assert_eq!(Cd4011Gate::new(3.6), Err(VmOutOfRange(3.6)));
    }
}

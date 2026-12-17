// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shockley law of a diode on a port, as py78drums `pe78/wdf_nlroot.py`
//! (`lexp`, `diode_law`); with `nvt = Vt` it is also the base law of
//! `NoiseVoices._shockley`.

use crate::nlroot::OnePortLaw;

/// Argument above which [`lexp`] is continued linearly.
pub const LEXP_XM: f64 = 80.0;

/// `exp(x)` and its derivative, continued linearly above [`LEXP_XM`]
/// (Newton safety): returns `(e, de/dx)`. As py78drums `lexp`.
#[inline]
pub fn lexp(x: f64) -> (f64, f64) {
    if x <= LEXP_XM {
        let e = x.exp();
        (e, e)
    } else {
        let e = LEXP_XM.exp();
        (e * (1.0 + x - LEXP_XM), e)
    }
}

/// Shockley law on a port `(p, n)`, `v = v_p − v_n`, current from `p` to
/// `n` through the diode:
///
/// * anode at `p`: `i = Is·(exp(v/nVt) − 1)`;
/// * anode at `n` ([`reversed`](Self::reversed)): `i = −Is·(exp(−v/nVt) − 1)`.
///
/// `di/dv > 0` in both cases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shockley {
    /// Saturation current `Is` (A).
    pub is: f64,
    /// `n·Vt` (V).
    pub nvt: f64,
    /// `true` if the anode is at the `n` node of the port.
    pub reverse: bool,
}

impl Shockley {
    /// Anode at the `p` node of the port.
    pub fn new(is: f64, nvt: f64) -> Self {
        Self {
            is,
            nvt,
            reverse: false,
        }
    }

    /// Anode at the `n` node of the port.
    pub fn reversed(is: f64, nvt: f64) -> Self {
        Self {
            is,
            nvt,
            reverse: true,
        }
    }
}

impl Shockley {
    /// Port voltage of the diode fed by a Thevenin source `vth` through
    /// `r > 0`: the solution of `v = vth − r·i(v)` for the pure exponential
    /// (without the linear continuation of [`lexp`]), by the Wright omega
    /// function `ω(x)`, `ω + ln ω = x`:
    /// `v = vth + r·Is − nVt·ω((vth + r·Is)/nVt + ln(r·Is/nVt))`.
    ///
    /// Used as a Newton starting point: four Newton steps on `ω` from a start
    /// that keeps `ω > 0`; within 1e-9 V of the solution for `|vth| ≤ 12 V`,
    /// `r` from 10 Ω to 10 MΩ (test).
    pub fn thevenin_voltage(&self, vth: f64, r: f64) -> f64 {
        let (sign, vth) = if self.reverse {
            (-1.0, -vth)
        } else {
            (1.0, vth)
        };
        let a = r * self.is;
        let x = (vth + a) / self.nvt + (a / self.nvt).ln();
        // Start below the root for x > 1, above it otherwise: with the
        // concave f(ω) = ω + ln ω − x every Newton iterate stays positive.
        let mut w = if x > 1.0 { x - x.ln() } else { x.exp() };
        for _ in 0..4 {
            w -= (w + w.ln() - x) / (1.0 + 1.0 / w);
        }
        sign * (vth + a - self.nvt * w)
    }
}

impl OnePortLaw for Shockley {
    #[inline]
    fn solve_thevenin(&self, vth: f64, r: f64) -> Option<f64> {
        Some(self.thevenin_voltage(vth, r))
    }

    #[inline]
    fn eval(&self, v: f64) -> (f64, f64) {
        if self.reverse {
            let (e, de) = lexp(-v / self.nvt);
            (-self.is * (e - 1.0), self.is * de / self.nvt)
        } else {
            let (e, de) = lexp(v / self.nvt);
            (self.is * (e - 1.0), self.is * de / self.nvt)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexp_is_continuous_with_its_derivative() {
        let (e0, d0) = lexp(LEXP_XM);
        let (e1, d1) = lexp(LEXP_XM + 1e-9);
        assert!((e1 - e0) / e0 < 2e-9);
        assert_eq!(d0, d1);
        assert_eq!(lexp(0.0), (1.0, 1.0));
    }

    /// Wright omega predictor against bisection on the pure exponential,
    /// both orientations, forward and reverse bias, small and large `r`.
    #[test]
    fn thevenin_voltage_against_bisection() {
        let nvt = 1.752 * 25.852e-3;
        for d in [
            Shockley::new(2.52e-9, nvt),
            Shockley::reversed(2.52e-9, nvt),
        ] {
            let s = if d.reverse { -1.0 } else { 1.0 };
            for r in [10.0, 1e3, 1e5, 1e7] {
                for vth in [-12.0, -3.8, -0.5, 0.0, 0.3, 0.6, 1.0, 5.0, 12.0] {
                    let vth = s * vth;
                    let i = |v: f64| s * d.is * ((s * v / d.nvt).exp() - 1.0);
                    let f = |v: f64| v - vth + r * i(v);
                    let (mut lo, mut hi) = (-20.0, 20.0);
                    for _ in 0..200 {
                        let m = 0.5 * (lo + hi);
                        if f(m) > 0.0 { hi = m } else { lo = m }
                    }
                    let v = d.thevenin_voltage(vth, r);
                    assert!(v.is_finite());
                    assert!(
                        (v - lo).abs() < 1e-9,
                        "r {r} vth {vth} reverse {}: {v} vs {lo}",
                        d.reverse
                    );
                }
            }
        }
    }

    #[test]
    fn reversed_law_mirrors_the_forward_law() {
        let fwd = Shockley::new(2.52e-9, 1.752 * 25.852e-3);
        let rev = Shockley::reversed(2.52e-9, 1.752 * 25.852e-3);
        for v in [-0.7, -0.3, 0.0, 0.2, 0.6] {
            let (i_f, g_f) = fwd.eval(v);
            let (i_r, g_r) = rev.eval(-v);
            assert_eq!(i_f, -i_r);
            assert_eq!(g_f, g_r);
            assert!(g_f > 0.0);
        }
    }

    #[test]
    fn forward_drop_of_the_1n4148_model() {
        // standard.dio 1N4148 (Is = 2.52 nA, N = 1.752) at 1 mA: 0.58 V
        // (measured in py78drums: 0.375/0.480/0.584 V at 0.01/0.1/1 mA).
        let d = Shockley::new(2.52e-9, 1.752 * 25.852e-3);
        let v = d.nvt * (1e-3 / d.is + 1.0).ln();
        assert!((d.eval(v).0 - 1e-3).abs() < 1e-15);
        assert!((v - 0.584).abs() < 1e-3, "{v}");
    }
}

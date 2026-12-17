// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Noise source TR2 / B1: the level of the noise (py78drums `pe78/noise.py`).
//!
//! TR2 (base-emitter junction in avalanche, collector open) is the noise
//! source shared by the snare (through C28 to the TR3 base) and the cymbals
//! (through C29 to the TR4 base). The LTspice reference models it as
//! `B1: I = -white(2e6*time)*4e-6` into the noise node N, pulled to +12 V by
//! VR8U. Below a few hundred kHz its spectrum is flat, with one-sided density
//! `σ_u·√(2/B1_RATE)`, `σ_u = B1_I_PP/√12`.
//!
//! The voices take a unit-variance noise sample per sample; [`noise_amp`]
//! gives the B1 current per unit of that sample, so that the density equals
//! the one of B1 at any sample rate. [`NoiseGenerator`] makes those samples.
//!
//! VR8 (100 kΩ) sets the noise level: py78drums keeps VR8U fixed at 90 kΩ;
//! here it is a wiper position ([`vr8u`], `NoiseVoices::set_vr8`). With an
//! ideal current source only VR8U matters: the other part of VR8 is in series
//! with the source.

/// Rate of new values of `white()` in B1 (1/s).
pub const B1_RATE: f64 = 2e6;
/// Scale of `white()` in B1: current in [−2, 2] µA (A).
pub const B1_I_PP: f64 = 4e-6;
/// Noise level trimmer VR8 (Ω).
pub const VR8: f64 = 100e3;
/// VR8 between node N and +12 V, setting of the LTspice reference (Ω).
pub const VR8U: f64 = 90e3;
/// Default VR8 wiper position: [`VR8U`] / [`VR8`].
pub const VR8_POS_DEFAULT: f64 = VR8U / VR8;
/// Smallest VR8U (Ω): the wiper at 0 leaves node N tied to +12 V through
/// this resistance, as VR9 in the collectors.
pub const VR8U_MIN: f64 = 1.0;

/// VR8U (Ω) for a VR8 wiper position `pos` (0 to 1), at least [`VR8U_MIN`].
pub fn vr8u(pos: f64) -> f64 {
    (pos * VR8).max(VR8U_MIN)
}

/// One-sided current density of B1 (A/√Hz), about 1.155e-9.
pub fn noise_density() -> f64 {
    B1_I_PP / 12.0_f64.sqrt() * (2.0 / B1_RATE).sqrt()
}

/// B1 current per unit of a unit-variance noise sample at sample rate `fs`
/// (A): `σ = noise_density·√(fs/2)`. Valid for `fs` much lower than
/// [`B1_RATE`].
pub fn noise_amp(fs: f64) -> f64 {
    noise_density() * (fs / 2.0).sqrt()
}

/// Unit-variance white noise for the noise voices.
///
/// Sum of four uniform numbers, centred and scaled to variance 1 (Irwin–Hall,
/// n = 4): nearly Gaussian, bounded at ±2√3 ≈ ±3.46. The noise of the
/// avalanche junction, band-limited to the audio rate, is close to Gaussian
/// (many independent events per sample); the tails matter because the TR3/TR4
/// bases are exponential. Measured on `NoiseVoices`: output RMS
/// within 1.5 % of a Gaussian source and peaks within about 0.5 dB, at about
/// half the cost of Box–Muller.
///
/// The uniform numbers come from xoshiro256++ seeded through SplitMix64,
/// two 32-bit halves of each output; the sequence depends only on the seed.
#[derive(Debug, Clone)]
pub struct NoiseGenerator {
    s: [u64; 4],
}

impl NoiseGenerator {
    /// Default seed.
    pub const SEED_DEFAULT: u64 = 0x5045_3738; // "PE78"

    /// Generator with the given seed.
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    /// Restart the sequence from `seed`.
    pub fn reseed(&mut self, seed: u64) {
        *self = Self::new(seed);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Next noise sample (mean 0, variance 1, within ±2√3).
    #[inline]
    pub fn sample(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / 4_294_967_296.0; // 2^-32
        let (a, b) = (self.next_u64(), self.next_u64());
        let sum = (a >> 32) as f64
            + (a & 0xffff_ffff) as f64
            + (b >> 32) as f64
            + (b & 0xffff_ffff) as f64;
        // Each half is uniform on [0, 1) after SCALE (offset 2^-33 to centre
        // the grid); the sum of four has mean 2 and variance 1/3.
        (sum * SCALE + 4.0 * 0.5 * SCALE - 2.0) * 3.0_f64.sqrt()
    }
}

impl Default for NoiseGenerator {
    fn default() -> Self {
        Self::new(Self::SEED_DEFAULT)
    }
}

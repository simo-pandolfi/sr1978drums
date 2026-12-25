// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Noise source TR2 and its level trimmer VR8.
//!
//! TR2 (base-emitter junction in avalanche, collector open) is the noise
//! source shared by the snare (through C28 to the TR3 base) and the cymbals
//! (through C29 to the TR4 base). VR8 (100 kΩ) goes from +12 V to the emitter
//! of TR2; its wiper is the noise node N. `pos` = VR8U / VR8, with VR8U
//! between N and +12 V: at 1 the wiper is on TR2 (loudest).
//!
//! A junction in avalanche holds its voltage: TR2 is a noise voltage source,
//! and for the signals both ends of VR8 are fixed voltages. Node N is then
//! the Thevenin equivalent of the pot: the TR2 noise times `VR8U / VR8`,
//! behind `VR8U·VR8L / VR8` ([`vr8_resistance`]). The resistance of the
//! junction itself is neglected (up to 10 kΩ it changes little).
//!
//! Up to version 0.1.1, as in py78drums (`pe78/noise.py`), TR2 was an ideal
//! current source: N saw VR8U alone (90 kΩ) and the attack of the cymbals
//! reached the TR3 base through C29 and C28, a click after a snare roll.
//!
//! The voices take a unit-variance noise sample per sample; [`noise_amp`]
//! gives the TR2 voltage per unit of that sample, so that the density is the
//! same at any sample rate. [`NoiseGenerator`] makes those samples.

/// Noise level trimmer VR8 (Ω).
pub const VR8: f64 = 100e3;
/// Default VR8 wiper position: VR8U 90 kΩ, VR8L 10 kΩ.
pub const VR8_POS_DEFAULT: f64 = 0.9;
/// Smallest resistance of node N (Ω), with the wiper at either end.
pub const VR8_MIN: f64 = 1.0;
/// One-sided density of the TR2 noise voltage (V/√Hz). Not measured on a
/// transistor: it gives the snare the level it had up to version 0.1.1.
pub const TR2_DENSITY: f64 = 3.314e-5;

/// Resistance of node N (Ω) for a VR8 wiper position `pos` (0 to 1), both
/// ends of VR8 at fixed voltages: `VR8U·VR8L / VR8`, at least [`VR8_MIN`].
pub fn vr8_resistance(pos: f64) -> f64 {
    (VR8 * pos * (1.0 - pos)).max(VR8_MIN)
}

/// TR2 noise voltage per unit of a unit-variance noise sample at sample rate
/// `fs` (V): `σ = TR2_DENSITY·√(fs/2)`.
pub fn noise_amp(fs: f64) -> f64 {
    TR2_DENSITY * (fs / 2.0).sqrt()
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

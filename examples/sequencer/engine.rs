// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The audio side of the sequencer: steps, gates, mix and output level.
//!
//! Timing as py78drums `synthesize`: a step is a 16th note,
//! `floor(60 / bpm / 4 · fs)` samples; the gate of every active line is on
//! for the first half of the step, `floor(step / 2)` samples, as the M252/M253
//! outputs (SGS-ATES Technical Note 131, fig. 13: a step lasts two clock
//! periods and the output pulse one). The engine reads the control values
//! (rhythm, BPM, play/stop) from atomics at step boundaries; it allocates
//! nothing and takes no lock while rendering.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cpal::{FromSample, Sample};
use sr1978drums::machine::{Gates, Machine, STEM_NOISE, TonalVoice};

use crate::patterns::Pattern;

/// Bus-to-output factor at volume 1: with the default GAIN and trimmers at 100
/// BPM the rhythms of `pe78.json` peak at 0.03-0.10 V on the bus (ignored test
/// `measure_peaks`), 0.09-0.28 of full scale; the margin is for rhythms with
/// more voices together.
pub const MASTER_GAIN: f64 = 2.8;

/// Mix gains, py78drums `GAIN` (balance chosen by ear).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gains {
    pub bd: f64,
    pub cl: f64,
    pub lb: f64,
    pub cd: f64,
    pub hb: f64,
    pub noise: f64,
}

impl Default for Gains {
    fn default() -> Self {
        Self {
            bd: 1.0,
            cl: 1.0,
            lb: 1.0,
            cd: 1.0,
            hb: 1.0,
            noise: 1.2,
        }
    }
}

impl Gains {
    /// Set a gain by its py78drums name; false if the name is unknown.
    pub fn set(&mut self, name: &str, g: f64) -> bool {
        match name {
            "bd" => self.bd = g,
            "cl" => self.cl = g,
            "lb" => self.lb = g,
            "cd" => self.cd = g,
            "hb" => self.hb = g,
            "noise" => self.noise = g,
            _ => return false,
        }
        true
    }
}

/// Control values shared with the user interface.
#[derive(Debug)]
pub struct Shared {
    /// Rhythm to play (taken at the start of the next cycle).
    pub pattern: AtomicUsize,
    /// BPM as `f64` bits (taken at the next step).
    pub bpm: AtomicU64,
    pub playing: AtomicBool,
}

impl Shared {
    pub fn new(pattern: usize, bpm: f64) -> Self {
        Self {
            pattern: AtomicUsize::new(pattern),
            bpm: AtomicU64::new(bpm.to_bits()),
            playing: AtomicBool::new(false),
        }
    }

    pub fn set_bpm(&self, bpm: f64) {
        self.bpm.store(bpm.to_bits(), Ordering::Relaxed);
    }
}

/// The sequencer engine: the machine, the rhythms and the playback position.
pub struct Engine {
    machine: Machine,
    patterns: Vec<Pattern>,
    shared: Arc<Shared>,
    gains: Gains,
    level: f64,
    current: usize,
    playing: bool,
    step: usize,
    pos: usize,
    step_samples: usize,
    hit_samples: usize,
}

impl Engine {
    /// `volume` scales [`MASTER_GAIN`].
    pub fn new(
        machine: Machine,
        patterns: Vec<Pattern>,
        shared: Arc<Shared>,
        gains: Gains,
        volume: f64,
    ) -> Self {
        Self {
            machine,
            patterns,
            shared,
            gains,
            level: MASTER_GAIN * volume,
            current: 0,
            playing: false,
            step: 0,
            pos: 0,
            step_samples: 1,
            hit_samples: 0,
        }
    }

    /// Samples per step at `bpm` (py78drums `int(60 / bpm / 4 * fs)`).
    pub fn step_samples(bpm: f64, fs: f64) -> usize {
        ((60.0 / bpm / 4.0 * fs) as usize).max(1)
    }

    /// Gate samples of a step of `step_samples`: its first half.
    pub fn hit_samples(step_samples: usize) -> usize {
        step_samples / 2
    }

    /// Index of the rhythm being played.
    #[cfg(test)]
    pub fn current(&self) -> usize {
        self.current
    }

    /// Read the controls at a step boundary.
    #[inline]
    fn at_step_start(&mut self) {
        let playing = self.shared.playing.load(Ordering::Relaxed);
        if !playing {
            self.playing = false;
            self.step = 0;
        } else if !self.playing || self.step == 0 {
            // Start, or a new cycle: take the requested rhythm.
            self.playing = true;
            self.step = 0;
            let p = self.shared.pattern.load(Ordering::Relaxed);
            if p < self.patterns.len() {
                self.current = p;
            }
        }
        let bpm = f64::from_bits(self.shared.bpm.load(Ordering::Relaxed));
        self.step_samples = Self::step_samples(bpm, self.machine.sample_rate());
        self.hit_samples = Self::hit_samples(self.step_samples);
    }

    /// One output sample (full scale ±1).
    #[inline]
    pub fn next_sample(&mut self) -> f64 {
        if self.pos == 0 {
            self.at_step_start();
        }
        let gates: Gates = if self.playing && self.pos < self.hit_samples {
            self.patterns[self.current].steps[self.step]
        } else {
            [false; 9]
        };
        self.machine.tick(&gates);
        self.pos += 1;
        if self.pos >= self.step_samples {
            self.pos = 0;
            if self.playing {
                self.step = (self.step + 1) % self.patterns[self.current].steps.len();
            }
        }
        (mix(&self.machine, &self.gains) * self.level).clamp(-1.0, 1.0)
    }

    /// Fill an interleaved buffer of `channels` channels (the same sample
    /// on every channel).
    pub fn render<T: Sample + FromSample<f32>>(&mut self, out: &mut [T], channels: usize) {
        for frame in out.chunks_mut(channels) {
            let v = T::from_sample(self.next_sample() as f32);
            frame.fill(v);
        }
    }
}

/// Bus with the mix gains: py78drums `mix` (stem × GAIN × bus load gain,
/// summed in the order bd, cl, lb, cd, noise, hb), without the
/// normalisation.
#[inline]
pub fn mix(m: &Machine, g: &Gains) -> f64 {
    let s = m.stems();
    let (gn, gt) = m.bus_gains();
    s[TonalVoice::Bd as usize] * g.bd * gt
        + s[TonalVoice::Cl as usize] * g.cl * gt
        + s[TonalVoice::Lb as usize] * g.lb * gt
        + s[TonalVoice::Cd as usize] * g.cd * gt
        + s[STEM_NOISE] * g.noise * gn
        + s[TonalVoice::Hb as usize] * g.hb * gt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patterns;
    use sr1978drums::machine::Trimmers;

    const FS: f64 = 48_000.0;
    const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/patterns/");

    fn engine(file: &str, pattern: usize, bpm: f64, seed: u64) -> (Engine, Arc<Shared>) {
        let pats = patterns::load(&format!("{DIR}{file}")).unwrap();
        let shared = Arc::new(Shared::new(pattern, bpm));
        shared.playing.store(true, Ordering::Relaxed);
        let m = Machine::with_trimmers(FS, Trimmers::default(), seed);
        (
            Engine::new(m, pats, shared.clone(), Gains::default(), 1.0),
            shared,
        )
    }

    /// The gate is the first half of the step, which follows the tempo.
    #[test]
    fn gate_is_half_the_step() {
        assert_eq!(Engine::step_samples(120.0, 48_000.0), 6000);
        assert_eq!(Engine::hit_samples(6000), 3000);
        assert_eq!(Engine::step_samples(120.0, 44_100.0), 5512);
        assert_eq!(Engine::hit_samples(5512), 2756);
        assert_eq!(Engine::hit_samples(5513), 2756);

        // A single rhythm line from step 0: the gate count of each step is
        // half the step, at 120 and then at 90 BPM.
        let (mut e, shared) = engine("pe78.json", 0, 120.0, 3);
        for _ in 0..(4 * 6000) {
            e.next_sample();
        }
        assert_eq!(e.hit_samples, 3000);
        shared.set_bpm(90.0);
        for _ in 0..6000 {
            e.next_sample();
        }
        assert_eq!(e.step_samples, 8000);
        assert_eq!(e.hit_samples, 4000);
    }

    /// The engine plays the gates of py78drums `synthesize`, bit for bit,
    /// with the gate of half the step (py78drums to follow).
    #[test]
    fn timing_as_py78drums() {
        let (mut e, _) = engine("pe78.json", 3, 160.0, 9);
        let pats = patterns::load(&format!("{DIR}pe78.json")).unwrap();
        let p = &pats[3];
        let step = (60.0_f64 / 160.0 / 4.0 * FS) as usize;
        let hit = step / 2;
        let mut m = Machine::with_trimmers(FS, Trimmers::default(), 9);
        let n = step * (p.steps.len() + 2);
        for i in 0..n {
            let (k, pos) = ((i / step) % p.steps.len(), i % step);
            let g = if pos < hit { p.steps[k] } else { [false; 9] };
            m.tick(&g);
            let expect = (mix(&m, &Gains::default()) * MASTER_GAIN).clamp(-1.0, 1.0);
            assert_eq!(e.next_sample().to_bits(), expect.to_bits(), "sample {i}");
        }
    }

    /// A new rhythm starts at the end of the cycle being played.
    #[test]
    fn rhythm_changes_at_cycle_end() {
        let (mut e, shared) = engine("pe78.json", 0, 200.0, 1);
        let step = Engine::step_samples(200.0, FS);
        let cycle = step * e.patterns[0].steps.len();
        for _ in 0..step * 3 {
            e.next_sample();
        }
        shared.pattern.store(5, Ordering::Relaxed);
        for _ in step * 3..cycle {
            e.next_sample();
            assert_eq!(e.current(), 0);
        }
        e.next_sample();
        assert_eq!(e.current(), 5);
    }

    /// No allocation while rendering (counting allocator of `main.rs`).
    #[test]
    fn render_does_not_allocate() {
        let (mut e, shared) = engine("pe78.json", 4, 120.0, 2);
        let mut buf = vec![0.0f32; 2 * 4096];
        e.render(&mut buf, 2);
        // The counter sees allocations of this thread.
        let c0 = crate::alloc_count();
        std::hint::black_box(vec![0u8; 16]);
        assert!(crate::alloc_count() > c0);
        let before = crate::alloc_count();
        for k in 0..20 {
            if k == 10 {
                shared.set_bpm(90.0);
                shared.pattern.store(3, Ordering::Relaxed);
            }
            e.render(&mut buf, 2);
        }
        assert_eq!(crate::alloc_count(), before);
    }

    /// Peak of every rhythm of `pe78.json`, two cycles at 100 BPM, default
    /// GAIN and trimmers, volume such that the output is the mixed bus: the
    /// basis of [`MASTER_GAIN`]. Run with `cargo test --release --example
    /// sequencer -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn measure_peaks() {
        let mut worst: f64 = 0.0;
        let pats = patterns::load(&format!("{DIR}pe78.json")).unwrap();
        for (i, p) in pats.iter().enumerate() {
            let (mut e, _) = engine("pe78.json", i, 100.0, 1978);
            e.level = 1.0;
            let n = Engine::step_samples(100.0, FS) * p.steps.len() * 2;
            let peak = (0..n).fold(0.0_f64, |a, _| a.max(e.next_sample().abs()));
            worst = worst.max(peak);
            println!("{:<22} peak {peak:.4} V", p.name);
        }
        println!(
            "loudest: {worst:.4} V, {:.2} of full scale",
            worst * MASTER_GAIN
        );
    }
}

// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The whole drum machine: the five tonal voices, the noise voices and the
//! output bus, without the sequencer (py78drums `sequencer/wdf_rithm.py`,
//! `synthesize`, and `pe78/drums.py`, `bus_load_gains`).
//!
//! [`Machine::tick`] advances the voices in the order of the py78drums
//! sequencer: bass drum, claves, low bongo, conga; the noise voices, with
//! the D6 current of the hi bongo of the previous sample; the hi bongo, with
//! the snare line of the same sample ([`NoiseVoices::hb_line`]). The snare
//! gate drives the hi bongo through D6 in the circuit, not by a rule here.
//!
//! The output is the physical bus, the pre-amplifier input VR10: the raw voice
//! outputs ([`Machine::stems`], each computed on RLoad alone) weighted by the
//! mutual load of the two sections ([`bus_load_gains`]). The mix balance
//! chosen by ear (py78drums `GAIN`) and the output level are not part of the
//! machine.
//!
//! Idle voices: a voice whose gate is off and whose output has stayed below
//! [`QUIET_V`] for [`QUIET_S`] is put back to its state of rest and is not
//! computed (its output is 0) until its next gate; see
//! [`Machine::set_idle_skip`]. A tonal voice also needs V_n3 within
//! [`QUIET_DC_V`] of its DC point, so a self-oscillating voice (VR4 above the
//! threshold) never sleeps; the hi bongo also needs the snare line below
//! [`LINE_WAKE_V`] and wakes when it rises above it; the noise section needs
//! its four gates off, the hold capacitors C27, C23, C24, C26 below
//! [`QUIET_HOLD_V`] and the D6 current of the hi bongo below [`WAKE_I_D6`]. At
//! most one voice goes to sleep per sample, so that the resets of voices that
//! become quiet together do not add up in one sample.
//!
//! The result is not the one of a machine that computes every voice: the four
//! tonal voices without D6 stay within about 1e-7 V, but the noise network
//! never rests (the noise of TR2) and the snare front end integrates the D6
//! leakage of the hi bongo (some pA), which a sleep forgets. On a rhythm the
//! noise output differs momentarily by up to about 2 % of its peak after a
//! sleep, with the energy unchanged (below 0.001 dB).
//! [`Machine::set_idle_skip`]`(false)` computes every voice.
//!
//! Trimmers: VR4 of each tonal voice (Ω, the potentiometer alone), VR8 and
//! VR9 of the noise section (wiper positions, 0 to 1). The gate switching
//! voltage `vm` of the CD4011A is a chip constant
//! ([`Cd4011Gate::VM_DEFAULT`]).

use crate::devices::cd4011::Cd4011Gate;
use crate::devices::m253;
use crate::spacing::{self, NoiseSpacing};
use crate::voices::noise::source::NoiseGenerator;
use crate::voices::noise::{Collectors, NoiseVoices};
use crate::voices::tonal::{TonalDrum, TonalDrumD6, TonalParams};

/// Trigger lines of the machine (M253 outputs), the index of a gate in
/// [`Gates`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Trigger {
    /// Bass drum.
    Bd = 0,
    /// Snare drum (also drives the hi bongo through D6).
    Sd = 1,
    /// Hi bongo.
    Hb = 2,
    /// Low bongo.
    Lb = 3,
    /// Conga.
    Cd = 4,
    /// Long cymbal.
    Lc = 5,
    /// Short cymbal.
    Sc = 6,
    /// Maracas.
    Mr = 7,
    /// Claves.
    Cl = 8,
}

impl Trigger {
    /// The nine trigger lines, in index order.
    pub const ALL: [Trigger; 9] = [
        Trigger::Bd,
        Trigger::Sd,
        Trigger::Hb,
        Trigger::Lb,
        Trigger::Cd,
        Trigger::Lc,
        Trigger::Sc,
        Trigger::Mr,
        Trigger::Cl,
    ];

    /// py78drums short name (`bd`, `sd`, `hb`, `lb`, `cd`, `lc`, `sc`, `mr`,
    /// `cl`).
    pub fn name(self) -> &'static str {
        ["bd", "sd", "hb", "lb", "cd", "lc", "sc", "mr", "cl"][self as usize]
    }

    /// Trigger line from its py78drums short name.
    pub fn by_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|t| t.name() == name)
    }
}

/// Gates of the nine trigger lines, indexed by [`Trigger`]: `true` is the M253
/// output on. In py78drums only the threshold of the gate voltage matters
/// (above 0.5 V: on).
pub type Gates = [bool; 9];

/// The tonal voices, the index of a VR4 and of a stem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TonalVoice {
    /// Bass drum.
    Bd = 0,
    /// Claves.
    Cl = 1,
    /// Low bongo.
    Lb = 2,
    /// Conga.
    Cd = 3,
    /// Hi bongo (with D6).
    Hb = 4,
}

impl TonalVoice {
    /// The five tonal voices, in the order of [`Machine::stems`].
    pub const ALL: [TonalVoice; 5] = [
        TonalVoice::Bd,
        TonalVoice::Cl,
        TonalVoice::Lb,
        TonalVoice::Cd,
        TonalVoice::Hb,
    ];

    /// py78drums short name.
    pub fn name(self) -> &'static str {
        ["bd", "cl", "lb", "cd", "hb"][self as usize]
    }

    /// Tonal voice from its py78drums short name.
    pub fn by_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|v| v.name() == name)
    }

    /// Component values of the voice (default VR4 included).
    pub fn params(self) -> TonalParams {
        match self {
            TonalVoice::Bd => TonalParams::BD,
            TonalVoice::Cl => TonalParams::CL,
            TonalVoice::Lb => TonalParams::LB,
            TonalVoice::Cd => TonalParams::CD,
            TonalVoice::Hb => TonalParams::HB,
        }
    }
}

/// Index of the stems: the five tonal voices ([`TonalVoice`] order: bd, cl,
/// lb, cd, hb) and the noise section.
pub const STEM_NOISE: usize = 5;

/// Names of the stems, in order (py78drums `VOICES` gives the same voices
/// in the order bd, cl, lb, cd, noise, hb).
pub const STEM_NAMES: [&str; 6] = ["bd", "cl", "lb", "cd", "hb", "noise"];

/// Mutual load of the tonal and noise sections on the output bus (py78drums
/// `bus_load_gains`): `(g_noise, g_tonal)` for a VR9 wiper position.
///
/// The noise section (VR9 wiper → R55 → C31) and the tonal section (five R41
/// joined → C21) drive the same node, RLoad. Each voice is computed on RLoad
/// alone; these mid-band gains (C21 and C31 short, collector impedance
/// neglected) give the voltage with the other section connected:
///
/// ```text
/// R_t = R41/N            R_n = R55 + VR9U ∥ VR9L
/// g_noise = [(RL∥R_t)/(R_n + RL∥R_t)] / [RL/(R_n + RL)]
/// g_tonal = [(RL∥R_n)/(R_t + RL∥R_n)] / [RL/(R_t + RL)]
/// ```
///
/// Within 0.06 dB of the nodal AC solution from 200 Hz to 5 kHz, up to
/// 0.6 dB at 50 Hz (py78drums `tests/test_bus_load.py`).
pub fn bus_load_gains(vr9_pos: f64) -> (f64, f64) {
    let u = (vr9_pos * Collectors::VR9).max(Collectors::VR9_MIN);
    let l = ((1.0 - vr9_pos) * Collectors::VR9).max(Collectors::VR9_MIN);
    let rl = TonalDrum::RLOAD;
    let r_t = TonalParams::BD.r41 / TonalDrum::N_TONAL;
    let r_n = Collectors::R55 + u * l / (u + l);
    let par = |a: f64, b: f64| a * b / (a + b);
    let g_noise = (par(rl, r_t) / (r_n + par(rl, r_t))) / (rl / (r_n + rl));
    let g_tonal = (par(rl, r_n) / (r_t + par(rl, r_n))) / (rl / (r_t + rl));
    (g_noise, g_tonal)
}

/// Output (V) below which a voice is quiet.
pub const QUIET_V: f64 = 1e-7;
/// Distance of V_n3 from its DC point (V) below which a tonal voice is quiet.
pub const QUIET_DC_V: f64 = 1e-6;
/// Voltage of the hold capacitors (V) below which the noise section is quiet:
/// the noise of TR2 keeps them at about 1e-5 V at rest.
pub const QUIET_HOLD_V: f64 = 1e-3;
/// Time (s) a voice must stay quiet before it sleeps.
pub const QUIET_S: f64 = 0.010;
/// Open-circuit voltage of the snare line (V) above which the hi bongo wakes
/// (D6 conducts from about 0.3 V).
pub const LINE_WAKE_V: f64 = 0.05;
/// D6 current of the hi bongo (A) above which the noise section wakes.
pub const WAKE_I_D6: f64 = 1e-6;

/// Sleep state of a voice.
#[derive(Debug, Clone, Copy, Default)]
struct Doze {
    asleep: bool,
    quiet: usize,
}

impl Doze {
    /// Count a quiet sample (`quiet`); true when the voice must go to sleep.
    #[inline]
    fn update(&mut self, quiet: bool, limit: usize) -> bool {
        self.quiet = if quiet { self.quiet + 1 } else { 0 };
        self.quiet >= limit
    }
}

/// Trimmer settings of the machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trimmers {
    /// VR4 of each tonal voice (Ω), [`TonalVoice`] order.
    pub vr4: [f64; 5],
    /// VR8 wiper position (0 to 1).
    pub vr8: f64,
    /// VR9 wiper position (0 to 1).
    pub vr9: f64,
}

impl Default for Trimmers {
    /// VR4 of `*_PARAMS` and VR8U 90 kΩ, values of py78drums; VR9 34 kΩ / 186 kΩ
    /// (py78drums: 80 kΩ / 140 kΩ).
    fn default() -> Self {
        Self {
            vr4: TonalVoice::ALL.map(|v| v.params().vr4),
            vr8: NoiseVoices::VR8_POS_DEFAULT,
            vr9: NoiseVoices::VR9_POS_DEFAULT,
        }
    }
}

/// The drum machine without the sequencer.
#[derive(Debug)]
pub struct Machine {
    fs: f64,
    trimmers: Trimmers,
    tonal: [TonalDrum; 4],
    hb: TonalDrumD6,
    noise: NoiseVoices,
    /// Seconds between the starts of the noise triggers, and its state.
    spacing_s: f64,
    spacing: NoiseSpacing,
    generator: NoiseGenerator,
    g_noise: f64,
    g_tonal: f64,
    stems: [f64; 6],
    idle_skip: bool,
    quiet_samples: usize,
    /// Sleep states: bd, cl, lb, cd, hb ([`TonalVoice`] order), noise.
    doze: [Doze; 6],
    /// Snare line given to the hi bongo while the noise section sleeps.
    line: (f64, f64),
    /// Newton counters of the noise sections rebuilt by the sleeps.
    noise_iter_max: usize,
    noise_nonconverged: u64,
}

impl Machine {
    /// Machine at sample rate `fs` (Hz) with the default trimmers and the
    /// default noise seed, at rest.
    pub fn new(fs: f64) -> Self {
        Self::with_trimmers(fs, Trimmers::default(), NoiseGenerator::SEED_DEFAULT)
    }

    /// Machine at sample rate `fs` (Hz) with `trimmers` and noise `seed`, at
    /// rest.
    pub fn with_trimmers(fs: f64, trimmers: Trimmers, seed: u64) -> Self {
        let tonal = [
            TonalVoice::Bd,
            TonalVoice::Cl,
            TonalVoice::Lb,
            TonalVoice::Cd,
        ]
        .map(|v| TonalDrum::with_default_gate(fs, &v.params()));
        let hb = TonalDrumD6::new(fs, &TonalParams::HB, Cd4011Gate::VM_DEFAULT)
            .expect("default vm is in range");
        let noise = NoiseVoices::new(fs, trimmers.vr9);
        let mut m = Self {
            fs,
            trimmers,
            tonal,
            hb,
            noise,
            spacing_s: spacing::DEFAULT_S,
            spacing: NoiseSpacing::new(fs, spacing::DEFAULT_S),
            generator: NoiseGenerator::new(seed),
            g_noise: 1.0,
            g_tonal: 1.0,
            stems: [0.0; 6],
            idle_skip: true,
            quiet_samples: ((QUIET_S * fs).round() as usize).max(1),
            doze: [Doze::default(); 6],
            line: (0.0, 0.0),
            noise_iter_max: 0,
            noise_nonconverged: 0,
        };
        m.line = m.noise.hb_line();
        m.apply_trimmers();
        m
    }

    fn apply_trimmers(&mut self) {
        let t = self.trimmers;
        for v in TonalVoice::ALL {
            self.set_vr4(v, t.vr4[v as usize]);
        }
        self.set_vr8(t.vr8);
        self.set_vr9(t.vr9);
    }

    /// Sample rate (Hz).
    pub fn sample_rate(&self) -> f64 {
        self.fs
    }

    /// Change the sample rate: the voices are rebuilt at rest with the same
    /// trimmers; the noise generator keeps its sequence. It allocates nothing
    /// but recomputes every operating point: call it outside the audio
    /// callback.
    pub fn set_sample_rate(&mut self, fs: f64) {
        let generator = self.generator.clone();
        let idle_skip = self.idle_skip;
        let spacing_s = self.spacing_s;
        *self = Self::with_trimmers(fs, self.trimmers, 0);
        self.generator = generator;
        self.idle_skip = idle_skip;
        self.set_noise_spacing(spacing_s);
    }

    /// Least time (s) between the starts of the long cymbal, short cymbal and
    /// maracas gates (default [`spacing::DEFAULT_S`]); 0: gates unchanged, as
    /// in the magazine circuit. See [`spacing`]. Takes effect with all three
    /// gates off.
    pub fn set_noise_spacing(&mut self, seconds: f64) {
        self.spacing_s = seconds;
        self.spacing = NoiseSpacing::new(self.fs, seconds);
    }

    /// Skip the idle voices (default `true`). With `false` every voice is
    /// computed at every sample; switching it wakes all the voices.
    pub fn set_idle_skip(&mut self, on: bool) {
        self.idle_skip = on;
        self.doze = [Doze::default(); 6];
    }

    /// Which voices are awake, in [`STEM_NAMES`] order (bd, cl, lb, cd, hb,
    /// noise).
    pub fn awake(&self) -> [bool; 6] {
        self.doze.map(|d| !d.asleep)
    }

    /// Back to rest, same sample rate, trimmers and noise sequence.
    pub fn reset(&mut self) {
        self.set_sample_rate(self.fs);
    }

    /// Restart the noise generator from `seed`.
    pub fn reseed(&mut self, seed: u64) {
        self.generator.reseed(seed);
    }

    /// Trimmer settings.
    pub fn trimmers(&self) -> Trimmers {
        self.trimmers
    }

    /// Set VR4 of a tonal voice (Ω, the potentiometer alone).
    pub fn set_vr4(&mut self, voice: TonalVoice, vr4: f64) {
        self.trimmers.vr4[voice as usize] = vr4;
        match voice {
            TonalVoice::Hb => self.hb.set_decay(vr4),
            v => self.tonal[v as usize].set_decay(vr4),
        }
    }

    /// Set the VR8 wiper position (0 to 1): level of the noise section.
    pub fn set_vr8(&mut self, pos: f64) {
        self.trimmers.vr8 = pos;
        self.noise.set_vr8(pos);
    }

    /// Set the VR9 wiper position (0 to 1): balance of the snare against the
    /// cymbals and maracas; also changes the bus load gains.
    pub fn set_vr9(&mut self, pos: f64) {
        self.trimmers.vr9 = pos;
        self.noise.set_vr9(pos);
        (self.g_noise, self.g_tonal) = bus_load_gains(pos);
    }

    /// Bus load gains `(g_noise, g_tonal)` in use.
    pub fn bus_gains(&self) -> (f64, f64) {
        (self.g_noise, self.g_tonal)
    }

    /// One sample with the internal noise generator; returns the voltage on
    /// the bus (V).
    #[inline]
    pub fn tick(&mut self, gates: &Gates) -> f64 {
        let noise = self.generator.sample();
        self.tick_with_noise(gates, noise)
    }

    /// One sample with an external unit-variance noise sample; returns the
    /// voltage on the bus (V).
    #[inline]
    pub fn tick_with_noise(&mut self, gates: &Gates, noise: f64) -> f64 {
        let gates = &self.spacing.tick(gates);
        let v = |t: Trigger| if gates[t as usize] { m253::V_ON } else { 0.0 };
        let limit = self.quiet_samples;
        let skip = self.idle_skip;
        // At most one voice goes to sleep per sample: a reset costs up to
        // about 1 µs, and voices that become quiet together would add up in
        // one sample. The others stay awake and sleep in the next ones.
        let mut slept = false;

        for (i, t) in [Trigger::Bd, Trigger::Cl, Trigger::Lb, Trigger::Cd]
            .into_iter()
            .enumerate()
        {
            let gate = gates[t as usize];
            let d = &mut self.doze[i];
            if d.asleep && !gate {
                self.stems[i] = 0.0;
                continue;
            }
            d.asleep = false;
            let drum = &mut self.tonal[i];
            let y = drum.tick(v(t));
            self.stems[i] = y;
            let quiet = !gate
                && y.abs() < QUIET_V
                && (drum.voice.v_out() - drum.voice.v_dc()).abs() < QUIET_DC_V;
            if skip && d.update(quiet, limit) && !slept {
                slept = true;
                drum.reset();
                *d = Doze {
                    asleep: true,
                    quiet: 0,
                };
            }
        }

        // Noise section: the D6 current of the hi bongo of the previous sample.
        let noise_gates =
            [Trigger::Sd, Trigger::Lc, Trigger::Sc, Trigger::Mr].map(|t| gates[t as usize]);
        let i_d6 = self.hb.voice.i_d6();
        let d = &mut self.doze[STEM_NOISE];
        if d.asleep && !noise_gates.contains(&true) && i_d6.abs() < WAKE_I_D6 {
            self.stems[STEM_NOISE] = 0.0;
        } else {
            d.asleep = false;
            let y = self.noise.tick(
                v(Trigger::Sd),
                v(Trigger::Lc),
                v(Trigger::Sc),
                v(Trigger::Mr),
                noise,
                Some(i_d6),
            );
            self.stems[STEM_NOISE] = y;
            self.line = self.noise.hb_line();
            let nv = &self.noise;
            let quiet = !noise_gates.contains(&true)
                && y.abs() < QUIET_V
                && i_d6.abs() < WAKE_I_D6
                && [nv.v_c27(), nv.v_c23(), nv.v_c24(), nv.v_c26()]
                    .iter()
                    .all(|c| c.abs() < QUIET_HOLD_V);
            if skip && d.update(quiet, limit) && !slept {
                slept = true;
                self.noise_iter_max = self.noise_iter_max.max(self.noise.iter_max());
                self.noise_nonconverged += self.noise.nonconverged();
                self.noise = NoiseVoices::new(self.fs, self.trimmers.vr9);
                self.noise.set_vr8(self.trimmers.vr8);
                self.line = self.noise.hb_line();
                *d = Doze {
                    asleep: true,
                    quiet: 0,
                };
            }
        }

        // Hi bongo, with the snare line of this sample.
        let hb = TonalVoice::Hb as usize;
        let gate = gates[Trigger::Hb as usize];
        let d = &mut self.doze[hb];
        if d.asleep && !gate && self.line.0 < LINE_WAKE_V {
            self.stems[hb] = 0.0;
        } else {
            d.asleep = false;
            let y = self.hb.tick(v(Trigger::Hb), Some(self.line));
            self.stems[hb] = y;
            let quiet = !gate
                && self.line.0 < LINE_WAKE_V
                && y.abs() < QUIET_V
                && (self.hb.voice.v_out() - self.hb.voice.v_dc()).abs() < QUIET_DC_V;
            if skip && d.update(quiet, limit) && !slept {
                self.hb.reset();
                *d = Doze {
                    asleep: true,
                    quiet: 0,
                };
            }
        }

        // Sum in the order of the py78drums master bus: bd, cl, lb, cd,
        // noise, hb.
        let s = &self.stems;
        let gt = self.g_tonal;
        s[0] * gt + s[1] * gt + s[2] * gt + s[3] * gt + s[STEM_NOISE] * self.g_noise + s[4] * gt
    }

    /// Raw outputs of the last sample, each on RLoad alone, before the bus
    /// load gains: [`STEM_NAMES`] order (bd, cl, lb, cd, hb, noise).
    pub fn stems(&self) -> &[f64; 6] {
        &self.stems
    }

    /// The tonal voices bd, cl, lb, cd (without D6).
    pub fn tonal(&self) -> &[TonalDrum; 4] {
        &self.tonal
    }

    /// The hi bongo with D6.
    pub fn hi_bongo(&self) -> &TonalDrumD6 {
        &self.hb
    }

    /// The noise voices.
    pub fn noise_voices(&self) -> &NoiseVoices {
        &self.noise
    }

    /// Largest number of Newton iterations so far, over all the roots.
    pub fn iter_max(&self) -> usize {
        self.tonal
            .iter()
            .map(|t| t.voice.root.iter_max())
            .chain([
                self.hb.voice.root.iter_max(),
                self.noise.iter_max(),
                self.noise_iter_max,
            ])
            .max()
            .unwrap_or(0)
    }

    /// Samples whose Newton did not converge so far, over all the roots.
    pub fn nonconverged(&self) -> u64 {
        self.tonal
            .iter()
            .map(|t| t.voice.root.nonconverged())
            .sum::<u64>()
            + self.hb.voice.root.nonconverged()
            + self.noise.nonconverged()
            + self.noise_nonconverged
    }
}

// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real-time sequencer of the PE 1978 drum machine: plays the rhythms of a
//! pattern file on the default audio output, with a numbered menu as the
//! py78drums sequencer (`sequencer/wdf_rithm.py`).
//!
//! ```text
//! cargo run --release --example sequencer -- [options]
//!
//!   --patterns FILE    rhythm file (JSON from py_wrapper/tools/convert_patterns.py);
//!                      default examples/patterns/pe78.json
//!   --bpm N            tempo (default 100)
//!   --gain NAME=G      mix gain of bd, cl, lb, cd, hb or noise (default: py78drums GAIN)
//!   --vr4 VOICE=OHM    VR4 of bd, cl, lb, cd or hb (default: py78drums values)
//!   --vr8 POS          VR8 wiper position 0-1 (noise level, default 0.9)
//!   --vr9 POS          VR9 wiper position 0-1 (snare against cymbals, default 34k/220k)
//!   --volume V         output level, 1 = default
//!   --seed N           noise seed
//!   --sample-rate N    ask the device for N Hz (default: its default rate); the
//!                      machine runs at the rate of the device
//! ```
//!
//! Commands (then Enter): a rhythm number plays it (at the end of the cycle
//! if one is playing); `b N` sets the tempo; `s` stops or restarts; `l`
//! lists the rhythms; `q` quits. Options may be repeated (`--gain bd=0.8
//! --gain noise=1.5`).
//!
//! `--sample-rate` takes a configuration of the device that supports the rate,
//! with the channels and sample format of the default configuration if
//! possible; if no configuration supports it, the error lists the supported
//! ranges. On Windows (WASAPI, shared mode) the device may offer only the rate
//! of its default format, set in the Sound settings.

#![deny(unused_must_use)]

mod engine;
mod patterns;

use std::io::{BufRead, Write};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    FromSample, SampleFormat, SampleRate, SizedSample, StreamConfig, SupportedStreamConfig,
    SupportedStreamConfigRange,
};

use engine::{Engine, Gains, Shared};
use sr1978drums::machine::{Machine, TonalVoice, Trimmers};
use sr1978drums::voices::noise::source::NoiseGenerator;

const DEFAULT_PATTERNS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/patterns/pe78.json");

/// Options from the command line.
struct Options {
    patterns: String,
    bpm: f64,
    gains: Gains,
    trimmers: Trimmers,
    volume: f64,
    seed: u64,
    sample_rate: Option<SampleRate>,
}

fn parse_options() -> Result<Options, String> {
    let mut o = Options {
        patterns: DEFAULT_PATTERNS.to_string(),
        bpm: 100.0,
        gains: Gains::default(),
        trimmers: Trimmers::default(),
        volume: 1.0,
        seed: NoiseGenerator::SEED_DEFAULT,
        sample_rate: None,
    };
    let mut args = std::env::args().skip(1);
    let num = |s: Option<String>, what: &str| -> Result<f64, String> {
        s.ok_or(format!("{what}: value missing"))?
            .parse::<f64>()
            .map_err(|e| format!("{what}: {e}"))
    };
    let pair = |s: Option<String>, what: &str| -> Result<(String, f64), String> {
        let s = s.ok_or(format!("{what}: NAME=VALUE missing"))?;
        let (k, v) = s
            .split_once('=')
            .ok_or(format!("{what}: NAME=VALUE expected, got {s}"))?;
        Ok((
            k.to_string(),
            v.parse::<f64>().map_err(|e| format!("{what} {k}: {e}"))?,
        ))
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--patterns" => o.patterns = args.next().ok_or("--patterns: file missing")?,
            "--bpm" => o.bpm = num(args.next(), "--bpm")?,
            "--volume" => o.volume = num(args.next(), "--volume")?,
            "--vr8" => o.trimmers.vr8 = num(args.next(), "--vr8")?,
            "--vr9" => o.trimmers.vr9 = num(args.next(), "--vr9")?,
            "--seed" => o.seed = num(args.next(), "--seed")? as u64,
            "--sample-rate" => {
                let v = num(args.next(), "--sample-rate")?;
                if !(v >= 1.0 && v <= u32::MAX as f64 && v.fract() == 0.0) {
                    return Err(format!("--sample-rate: positive integer expected, got {v}"));
                }
                o.sample_rate = Some(v as SampleRate);
            }
            "--gain" => {
                let (k, g) = pair(args.next(), "--gain")?;
                if !o.gains.set(&k, g) {
                    return Err(format!(
                        "--gain: unknown voice {k} (bd, cl, lb, cd, hb, noise)"
                    ));
                }
            }
            "--vr4" => {
                let (k, r) = pair(args.next(), "--vr4")?;
                let v = TonalVoice::by_name(&k)
                    .ok_or(format!("--vr4: unknown voice {k} (bd, cl, lb, cd, hb)"))?;
                o.trimmers.vr4[v as usize] = r;
            }
            "-h" | "--help" => {
                println!("see the documentation at the top of examples/sequencer/main.rs");
                std::process::exit(0);
            }
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if o.bpm.is_nan() || o.bpm <= 0.0 {
        return Err("--bpm must be positive".into());
    }
    Ok(o)
}

fn run<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: StreamConfig,
    mut engine: Engine,
) -> Result<cpal::Stream, String> {
    let channels = config.channels as usize;
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| engine.render(data, channels),
            |err| eprintln!("audio: {err}"),
            None,
        )
        .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(stream)
}

/// The configuration for `rate` among the `ranges` of a device: the first
/// range that contains the rate with the channels and sample format of the
/// default configuration, else with its channels, else any; an error listing
/// the ranges if none contains the rate.
fn choose_config(
    ranges: &[SupportedStreamConfigRange],
    default: &SupportedStreamConfig,
    rate: SampleRate,
) -> Result<SupportedStreamConfig, String> {
    let fits = |r: &&SupportedStreamConfigRange| {
        r.min_sample_rate() <= rate && rate <= r.max_sample_rate()
    };
    let same_ch = |r: &&SupportedStreamConfigRange| r.channels() == default.channels();
    let same_fmt = |r: &&SupportedStreamConfigRange| r.sample_format() == default.sample_format();
    let found = ranges
        .iter()
        .filter(fits)
        .find(|r| same_ch(r) && same_fmt(r))
        .or_else(|| ranges.iter().filter(fits).find(same_ch))
        .or_else(|| ranges.iter().find(fits));
    match found {
        Some(r) => Ok(r.with_sample_rate(rate)),
        None => {
            let mut list: Vec<String> = ranges
                .iter()
                .map(|r| {
                    let (lo, hi) = (r.min_sample_rate(), r.max_sample_rate());
                    let hz = if lo == hi {
                        format!("{lo} Hz")
                    } else {
                        format!("{lo}-{hi} Hz")
                    };
                    format!("{hz}, {} channels, {}", r.channels(), r.sample_format())
                })
                .collect();
            list.dedup();
            Err(format!(
                "the device does not support {rate} Hz; supported: {}",
                if list.is_empty() {
                    "none reported".to_string()
                } else {
                    list.join("; ")
                }
            ))
        }
    }
}

fn main() {
    if let Err(e) = try_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn try_main() -> Result<(), String> {
    let o = parse_options()?;
    let patterns = patterns::load(&o.patterns)?;
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or("no audio output device")?;
    let default = device.default_output_config().map_err(|e| e.to_string())?;
    let supported = match o.sample_rate {
        None => default,
        Some(rate) => {
            let ranges: Vec<SupportedStreamConfigRange> = device
                .supported_output_configs()
                .map_err(|e| e.to_string())?
                .collect();
            choose_config(&ranges, &default, rate)?
        }
    };
    let format = supported.sample_format();
    let config: StreamConfig = supported.into();
    let fs = config.sample_rate as f64;
    println!(
        "PE 1978 drum machine - {} - {} Hz, {} channels, {format}",
        device
            .id()
            .map(|d| d.to_string())
            .unwrap_or_else(|_| "output".into()),
        config.sample_rate,
        config.channels
    );
    println!("rhythms: {} ({})", o.patterns, patterns.len());

    let shared = Arc::new(Shared::new(0, o.bpm));
    let machine = Machine::with_trimmers(fs, o.trimmers, o.seed);
    let menu: Vec<(String, usize)> = patterns
        .iter()
        .map(|p| (p.name.clone(), p.steps.len()))
        .collect();
    let engine = Engine::new(machine, patterns, shared.clone(), o.gains, o.volume);
    let _stream = match format {
        SampleFormat::F32 => run::<f32>(&device, config, engine),
        SampleFormat::I16 => run::<i16>(&device, config, engine),
        SampleFormat::I32 => run::<i32>(&device, config, engine),
        SampleFormat::U16 => run::<u16>(&device, config, engine),
        SampleFormat::F64 => run::<f64>(&device, config, engine),
        f => Err(format!("unsupported sample format {f}")),
    }?;

    print_menu(&menu);
    let stdin = std::io::stdin();
    let mut bpm = o.bpm;
    loop {
        print!("> ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let cmd: Vec<&str> = line.split_whitespace().collect();
        match cmd.as_slice() {
            [] => {}
            ["q"] => break,
            ["l"] => print_menu(&menu),
            ["s"] => {
                let now = !shared.playing.load(Ordering::Relaxed);
                shared.playing.store(now, Ordering::Relaxed);
                println!("{}", if now { "play" } else { "stop" });
            }
            ["b", n] => match n.parse::<f64>() {
                Ok(v) if v > 0.0 => {
                    bpm = v;
                    shared.set_bpm(v);
                    println!("{v} BPM");
                }
                _ => println!("b N: N is the tempo in BPM"),
            },
            [n] => match n.parse::<usize>() {
                Ok(i) if (1..=menu.len()).contains(&i) => {
                    shared.pattern.store(i - 1, Ordering::Relaxed);
                    shared.playing.store(true, Ordering::Relaxed);
                    println!("{} - {bpm} BPM", menu[i - 1].0);
                }
                _ => println!("unknown command (l: list)"),
            },
            _ => println!("unknown command (l: list)"),
        }
    }
    shared.playing.store(false, Ordering::Relaxed);
    Ok(())
}

fn print_menu(menu: &[(String, usize)]) {
    println!();
    for (i, (name, steps)) in menu.iter().enumerate() {
        println!("  {:2}. {name:<22} {steps} steps", i + 1);
    }
    println!("\n  number: play   b N: tempo   s: stop/start   l: list   q: quit");
}

// Counting allocator for the test `engine::tests::render_does_not_allocate`:
// counts the allocations of the current thread.
#[cfg(test)]
mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            COUNT.with(|c| c.set(c.get() + 1));
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            COUNT.with(|c| c.set(c.get() + 1));
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    pub fn count() -> usize {
        COUNT.with(|c| c.get())
    }
}

#[cfg(test)]
#[global_allocator]
static ALLOC: counting::Counting = counting::Counting;

#[cfg(test)]
fn alloc_count() -> usize {
    counting::count()
}

#[cfg(test)]
mod rate_tests {
    use super::choose_config;
    use cpal::{
        SampleFormat, SupportedBufferSize, SupportedStreamConfig, SupportedStreamConfigRange,
    };

    fn range(ch: u16, lo: u32, hi: u32, f: SampleFormat) -> SupportedStreamConfigRange {
        SupportedStreamConfigRange::new(ch, lo, hi, SupportedBufferSize::Unknown, f)
    }

    fn default() -> SupportedStreamConfig {
        SupportedStreamConfig::new(2, 48_000, SupportedBufferSize::Unknown, SampleFormat::F32)
    }

    #[test]
    fn prefers_the_channels_and_format_of_the_default() {
        let ranges = [
            range(1, 44_100, 192_000, SampleFormat::F32),
            range(2, 44_100, 192_000, SampleFormat::I16),
            range(2, 44_100, 192_000, SampleFormat::F32),
        ];
        let c = choose_config(&ranges, &default(), 96_000).unwrap();
        assert_eq!(c.sample_rate(), 96_000);
        assert_eq!(c.channels(), 2);
        assert_eq!(c.sample_format(), SampleFormat::F32);
        // Same channels when the format is not available at that rate.
        let ranges = [
            range(1, 96_000, 96_000, SampleFormat::F32),
            range(2, 96_000, 96_000, SampleFormat::I16),
        ];
        let c = choose_config(&ranges, &default(), 96_000).unwrap();
        assert_eq!((c.channels(), c.sample_format()), (2, SampleFormat::I16));
        // Anything that has the rate.
        let ranges = [range(1, 96_000, 96_000, SampleFormat::I32)];
        let c = choose_config(&ranges, &default(), 96_000).unwrap();
        assert_eq!((c.channels(), c.sample_format()), (1, SampleFormat::I32));
    }

    #[test]
    fn lists_the_ranges_when_the_rate_is_not_supported() {
        let ranges = [
            range(2, 48_000, 48_000, SampleFormat::F32),
            range(2, 48_000, 48_000, SampleFormat::F32),
            range(2, 44_100, 48_000, SampleFormat::I16),
        ];
        let e = choose_config(&ranges, &default(), 96_000).unwrap_err();
        assert_eq!(
            e,
            "the device does not support 96000 Hz; supported: 48000 Hz, 2 channels, f32; \
             44100-48000 Hz, 2 channels, i16"
        );
        let e = choose_config(&[], &default(), 96_000).unwrap_err();
        assert!(e.ends_with("supported: none reported"), "{e}");
    }
}

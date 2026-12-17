// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cost per sample of the voices and of the machine: the measurement before
//! and after each optimisation.
//!
//! ```text
//! cargo run --release --example bench_cost -- --label base [--out bench/cost.csv]
//!                                             [--seconds 1] [--repeats 20] [--fs 48000,96000]
//! ```
//!
//! Every scenario is deterministic (fixed gates, fixed noise seed) and runs
//! `repeats + 3` times on a fresh object built outside the timing:
//!
//! * the mean is the total time of one run without per-sample timers,
//!   divided by the samples (best of three runs);
//! * the per-sample cost is timed sample by sample in `repeats` runs; for
//!   each sample the minimum over the runs is kept, which removes the
//!   interruptions of the operating system and leaves the cost of the sample
//!   itself (a Newton with many iterations, a matrix refresh). From these:
//!   the 99.9th percentile and the worst sample, with its time, after the
//!   first millisecond (the first samples of a fresh object run on cold
//!   caches); the worst block of [`BLOCK`] samples, as a fraction of the
//!   time of the block, which is what an audio buffer must fit in. The cost
//!   of the timer, measured on an empty step, is subtracted.
//!
//! One CSV row per scenario and sample rate is appended to `--out`, with date,
//! commit, label, CPU and rustc; `py_wrapper/tools/plot_cost.py` draws the
//! plots. The times are comparable only on the same machine.

#![deny(unused_must_use)]

#[path = "sequencer/patterns.rs"]
#[allow(dead_code)]
mod patterns;

use std::hint::black_box;
use std::io::Write;
use std::process::Command;
use std::time::Instant;

use sr1978drums::machine::{Gates, Machine, Trimmers};
use sr1978drums::voices::noise::NoiseVoices;
use sr1978drums::voices::noise::source::NoiseGenerator;
use sr1978drums::voices::tonal::{TonalDrum, TonalDrumD6, TonalParams};

const V_ON: f64 = 4.85;
const HIT_S: f64 = 0.020;
const HIT_PERIOD_S: f64 = 0.250;
const BPM: f64 = 120.0;
/// Samples of an audio buffer for the block measure.
const BLOCK: usize = 256;
const PATTERNS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/patterns/");

struct Options {
    label: String,
    out: String,
    seconds: f64,
    repeats: usize,
    rates: Vec<f64>,
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        label: String::new(),
        out: "bench/cost.csv".into(),
        seconds: 1.0,
        repeats: 20,
        rates: vec![48_000.0, 96_000.0],
    };
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        let mut v = || a.next().ok_or(format!("{k}: value missing"));
        match k.as_str() {
            "--label" => o.label = v()?,
            "--out" => o.out = v()?,
            "--seconds" => o.seconds = v()?.parse().map_err(|e| format!("--seconds: {e}"))?,
            "--repeats" => o.repeats = v()?.parse().map_err(|e| format!("--repeats: {e}"))?,
            "--fs" => {
                o.rates = v()?
                    .split(',')
                    .map(|s| s.parse::<f64>().map_err(|e| format!("--fs: {e}")))
                    .collect::<Result<_, _>>()?
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if o.label.is_empty() {
        return Err("--label is required (for example: base)".into());
    }
    if o.repeats == 0 || o.seconds <= 0.0 {
        return Err("--repeats and --seconds must be positive".into());
    }
    Ok(o)
}

/// Result of one scenario.
struct Cost {
    mean_ns: f64,
    p999_ns: f64,
    worst_ns: f64,
    worst_at_s: f64,
    block_pct: f64,
}

/// Measure a scenario: `make` builds a fresh object at rest, `step` advances
/// it by sample `k`.
fn measure<S>(
    n: usize,
    fs: f64,
    repeats: usize,
    overhead: f64,
    make: &dyn Fn() -> S,
    step: &dyn Fn(&mut S, usize),
) -> Cost {
    // Mean: whole runs without per-sample timers (best of three).
    let mut mean_ns = f64::INFINITY;
    for _ in 0..3 {
        let mut s = make();
        let t = Instant::now();
        for k in 0..n {
            step(&mut s, k);
        }
        mean_ns = mean_ns.min(t.elapsed().as_nanos() as f64 / n as f64);
        black_box(&s);
    }
    // Per sample: minimum over the repeats.
    let mut best = vec![u64::MAX; n];
    for _ in 0..repeats {
        let mut s = make();
        for (k, b) in best.iter_mut().enumerate() {
            let t = Instant::now();
            step(&mut s, k);
            let d = t.elapsed().as_nanos() as u64;
            *b = (*b).min(d);
        }
        black_box(&s);
    }
    let corrected: Vec<f64> = best
        .iter()
        .map(|&d| (d as f64 - overhead).max(0.0))
        .collect();
    let skip = ((1e-3 * fs) as usize).min(n - 1);
    let (worst_k, &worst_ns) = corrected
        .iter()
        .enumerate()
        .skip(skip)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("n > 0");
    let block_pct = corrected[skip..]
        .chunks_exact(BLOCK)
        .map(|b| b.iter().sum::<f64>())
        .fold(0.0_f64, f64::max)
        / (BLOCK as f64 * 1e9 / fs)
        * 100.0;
    let mut sorted = corrected.clone();
    sorted.sort_by(f64::total_cmp);
    let p999_ns = sorted[((n as f64 * 0.999) as usize).min(n - 1)];
    Cost {
        mean_ns,
        p999_ns,
        worst_ns,
        worst_at_s: worst_k as f64 / fs,
        block_pct,
    }
}

/// Cost of the timer around an empty step (median of the minima).
fn timer_overhead(n: usize, repeats: usize) -> f64 {
    let mut best = vec![u64::MAX; n];
    for _ in 0..repeats {
        for b in best.iter_mut() {
            let t = Instant::now();
            black_box(());
            *b = (*b).min(t.elapsed().as_nanos() as u64);
        }
    }
    best.sort_unstable();
    best[n / 2] as f64
}

fn hit(k: usize, fs: f64) -> bool {
    let period = (HIT_PERIOD_S * fs) as usize;
    k % period < (HIT_S * fs).round() as usize
}

/// Gates of a rhythm file at [`BPM`], as py78drums `synthesize`.
fn rhythm(file: &str, name: &str, n: usize, fs: f64) -> Result<Vec<Gates>, String> {
    let pats = patterns::load(&format!("{PATTERNS_DIR}{file}"))?;
    let p = pats
        .iter()
        .find(|p| p.name == name)
        .ok_or(format!("{file}: no rhythm {name}"))?;
    let step = (60.0 / BPM / 4.0 * fs) as usize;
    let hit = (HIT_S * fs).round() as usize;
    Ok((0..n)
        .map(|i| {
            if i % step < hit {
                p.steps[(i / step) % p.steps.len()]
            } else {
                [false; 9]
            }
        })
        .collect())
}

fn run(command: &str, args: &[&str]) -> String {
    Command::new(command)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn cpu_name() -> String {
    if let Ok(s) = std::env::var("PROCESSOR_IDENTIFIER") {
        return s;
    }
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into())
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn main() {
    if let Err(e) = try_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn try_main() -> Result<(), String> {
    let o = options()?;
    if cfg!(debug_assertions) {
        return Err("build with --release: debug times are meaningless".into());
    }
    let commit = run("git", &["rev-parse", "--short", "HEAD"]);
    // Local changes to tracked files, the CSV of the results excluded.
    let dirty = !run(
        "git",
        &[
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            ".",
            ":(exclude)bench/cost.csv",
        ],
    )
    .is_empty();
    let commit = if dirty {
        format!("{commit}+changes")
    } else {
        commit
    };
    let rustc = run("rustc", &["--version"]);
    let cpu = cpu_name();
    let date = run("git", &["log", "-1", "--format=%cs"]);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    println!(
        "bench_cost: label {}, commit {commit}, cpu {cpu}, {rustc}",
        o.label
    );

    let new_file = !std::path::Path::new(&o.out).exists();
    if let Some(dir) = std::path::Path::new(&o.out).parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&o.out)
        .map_err(|e| format!("{}: {e}", o.out))?;
    if new_file {
        writeln!(
            out,
            "unix_time,commit_date,commit,label,cpu,rustc,fs,family,scenario,samples,repeats,timer_ns,mean_ns,p999_ns,worst_ns,worst_at_s,budget_ns,mean_pct,worst_pct,block_samples,block_worst_pct"
        )
        .map_err(|e| e.to_string())?;
    }

    for &fs in &o.rates {
        let n = (o.seconds * fs) as usize;
        let budget = 1e9 / fs;
        let overhead = timer_overhead(n, o.repeats);
        let mut noise = NoiseGenerator::new(1978);
        let nz: Vec<f64> = (0..n).map(|_| noise.sample()).collect();
        println!(
            "\nfs {fs} Hz: {n} samples, {} repeats, timer {overhead:.0} ns, budget {budget:.0} ns",
            o.repeats
        );
        println!(
            "{:<8} {:<14} {:>9} {:>9} {:>9} {:>8} {:>7}",
            "family", "scenario", "mean ns", "p99.9 ns", "worst ns", "at s", "worst %"
        );

        let mut rows: Vec<(&str, String, Cost)> = Vec::new();
        let tonal = [
            ("bd", TonalParams::BD),
            ("cl", TonalParams::CL),
            ("lb", TonalParams::LB),
            ("cd", TonalParams::CD),
        ];
        for (name, p) in tonal {
            for (sc, gate) in [("idle", false), ("hits", true)] {
                let c = measure(
                    n,
                    fs,
                    o.repeats,
                    overhead,
                    &|| TonalDrum::with_default_gate(fs, &p),
                    &|d, k| {
                        black_box(d.tick(if gate && hit(k, fs) { V_ON } else { 0.0 }));
                    },
                );
                rows.push(("tonal", format!("{name} {sc}"), c));
            }
        }
        for (sc, gate) in [("idle", false), ("hits", true)] {
            let c = measure(
                n,
                fs,
                o.repeats,
                overhead,
                &|| TonalDrumD6::hi_bongo(fs),
                &|d, k| {
                    black_box(d.tick(if gate && hit(k, fs) { V_ON } else { 0.0 }, None));
                },
            );
            rows.push(("tonal", format!("hb(D6) {sc}"), c));
        }
        let noise_cases: [(&str, [bool; 4]); 6] = [
            ("idle", [false; 4]),
            ("sd", [true, false, false, false]),
            ("lc", [false, true, false, false]),
            ("sc", [false, false, true, false]),
            ("mr", [false, false, false, true]),
            ("all", [true; 4]),
        ];
        for (sc, lines) in noise_cases {
            let c = measure(
                n,
                fs,
                o.repeats,
                overhead,
                &|| NoiseVoices::new(fs, NoiseVoices::VR9_POS_DEFAULT),
                &|v, k| {
                    let on = hit(k, fs);
                    let g = |i: usize| if on && lines[i] { V_ON } else { 0.0 };
                    black_box(v.tick(g(0), g(1), g(2), g(3), nz[k], None));
                },
            );
            rows.push(("noise", sc.to_string(), c));
        }
        let dense: Vec<Gates> = (0..n).map(|k| [hit(k, fs); 9]).collect();
        let machine_cases: Vec<(String, Vec<Gates>)> = vec![
            ("idle".into(), vec![[false; 9]; n]),
            (
                "vintage rock".into(),
                rhythm("pe78.json", "Vintage Rock", n, fs)?,
            ),
            (
                "mambo classic".into(),
                rhythm("pe78.json", "Mambo Classic", n, fs)?,
            ),
            ("all lines".into(), dense),
        ];
        for (sc, gates) in &machine_cases {
            let c = measure(
                n,
                fs,
                o.repeats,
                overhead,
                &|| Machine::with_trimmers(fs, Trimmers::default(), 1978),
                &|m, k| {
                    black_box(m.tick(&gates[k]));
                },
            );
            rows.push(("machine", sc.clone(), c));
        }

        for (family, sc, c) in &rows {
            println!(
                "{family:<8} {sc:<14} {:>9.0} {:>9.0} {:>9.0} {:>8.3} {:>7.1}% {:>7.1}%",
                c.mean_ns,
                c.p999_ns,
                c.worst_ns,
                c.worst_at_s,
                100.0 * c.worst_ns / budget,
                c.block_pct
            );
            writeln!(
                out,
                "{now},{date},{commit},{},{},{},{fs},{family},{},{n},{},{overhead:.1},{:.1},{:.1},{:.1},{:.6},{budget:.1},{:.3},{:.3},{BLOCK},{:.3}",
                csv_field(&o.label),
                csv_field(&cpu),
                csv_field(&rustc),
                csv_field(sc),
                o.repeats,
                c.mean_ns,
                c.p999_ns,
                c.worst_ns,
                c.worst_at_s,
                100.0 * c.mean_ns / budget,
                100.0 * c.worst_ns / budget,
                c.block_pct
            )
            .map_err(|e| e.to_string())?;
        }
    }
    println!("\nappended to {}", o.out);
    Ok(())
}

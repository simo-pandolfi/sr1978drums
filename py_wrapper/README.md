# py_wrapper

Python bindings (PyO3 + maturin) of the sr1978drums circuits, the scripts
that compare them with py78drums and the bench (measurements, plots, WAV).

The bindings wrap the production circuits of sr1978drums. The scripts use
only py78drums (`pe78/`, on pywdf-ref) and sr1978drums through these
bindings: there are no Python ports or replicas of the DSP.

This folder is a standalone crate (`sr1978drums_py`): it is not in a
workspace with sr1978drums and it is excluded from the sr1978drums package.

| Python class (`sr1978drums_py`) | Wraps | py78drums |
|---|---|---|
| `Collectors` | `sr1978drums::voices::noise::Collectors` | `NoiseVoices` section C (`_step_collectors`, `set_vr9`, `_V_out`, `_V_col3`, `_V_col4`) |
| `TwinTDrum` | `sr1978drums::voices::tonal::TwinTDrum` | `TwinTDrum` without D6 (`process_sample`, `set_vr4`, `v_out`, `v_n1`, `i_d2`, `v_dc`) |
| `TonalDrum` | `sr1978drums::voices::tonal::TonalDrum` | `TonalDrum` (`tick`, `set_decay`) |
| `TonalDrumD6` | `sr1978drums::voices::tonal::TonalDrumD6` | `TonalDrum(..., d6=True)` (`tick(v, line)`, `voice.i_d6`) |
| `NoiseVoices` | `sr1978drums::voices::noise::NoiseVoices` | `NoiseVoices` (`tick`, `hb_line`, `set_vr9`, `_V_*`, `_Ic3`, `_Ic4`); `set_vr8` is not in py78drums |
| `Machine` | `sr1978drums::machine::Machine` | the voices of `sequencer/wdf_rithm.py` `synthesize` and `bus_load_gains` |
| `NoiseGenerator` | `sr1978drums::voices::noise::source::NoiseGenerator` | (none: py78drums uses numpy) |

## Setup

Requirements: Rust toolchain, Python >= 3.11, checkouts of py78drums and
pywdf-ref.

From the `py_wrapper` folder:

```powershell
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install maturin numpy scipy matplotlib
maturin develop --release
```

`scipy` and `matplotlib` are imported by pywdf. Rebuild with
`maturin develop --release` after any change to sr1978drums or to `src/`.

## Running a comparison

Every script is a module of the `tools` package, run from the `py_wrapper`
folder:

```powershell
python -m tools.compare_collectors
python -m tools.compare_collectors --py78drums C:\path\to\py78drums --pywdf C:\path\to\pywdf-ref
python -m tools.compare_collectors --help
```

Defaults: py78drums from `PY78DRUMS`, then `py78drums` next to sr1978drums;
pywdf from `PYWDF_ROOT`, then `pywdf-ref` next to sr1978drums. The pywdf
folder is passed to pe78 through `PYWDF_ROOT`, the rule py78drums uses for
its own tests and tools. Check out the reference versions first (py78drums
`v0.2.0-rc.2`, pywdf-ref `7cdf940`): the report records the commits.

`compare_noise` applies up to sr1978drums 0.1.1: since 0.2.0 the model of the
noise source TR2 is not the one of py78drums (see the main README).

## Bench

```powershell
python -m tools.bench_tonal [--fs 48000] [--vr4 bd=150e3 ...] [--show]
python -m tools.bench_noise [--fs 48000] [--vr8 0.9] [--vr9 0.364] [--seed N] [--show]
```

The measurements of the py78drums bench (`bench/wdf_twint_test.py`,
`bench/wdf_snare_test.py`, `bench/wdf_cymb_test.py`) on the sr1978drums
voices; they need no py78drums checkout. Output under `results/bench`
(`--out` overrides it):

* `tonal.txt`, `tonal_analysis.png`, `tonal_vr4_range.png`,
  `tonal_<voice>.wav`: frequency of the spectral peak, T40 and T60 of one hit
  at the given VR4; VR4 scan with the useful range (no self-oscillation,
  enough decay);
* `noise.txt`, `noise_analysis.png`, `noise_<voice>.wav`: the four noise
  voices in one format: peak, T40 and T60 on the 5 ms RMS envelope, spectral
  centroid, control voltage (C27, C23, C24, C26) with its time constant.

WAV files are 32-bit float, peak 0.5.

## Cost plots

```powershell
python -m tools.plot_cost [..\bench\cost.csv] [--labels base,F1] [--cpu TEXT]
```

Plots of the CSV written by `cargo run --release --example bench_cost`: one
figure per sample rate (`cost_48000.png`, `cost_96000.png`) with a row per
family (tonal voices, noise voices, machine) and the mean, the worst sample
and the worst 256-sample block, one bar per label; table in `cost.txt`. No
compiled module needed.

## Sample rate and aliasing

```powershell
python -m tools.rate_compare [--only tonal|noise|machine] [--match TEXT] [--wav]
```

The tonal voices, the noise voices (deterministic, without noise, and
with noise) and two rhythms of the machine rendered at 48, 96 and 192 kHz and
compared with 384 kHz: peak, RMS below 20 kHz, dominant frequency in cents,
T40, the largest difference of the 1/3-octave bands up to 20 kHz; for the
deterministic cases also the error below 20 kHz and the energy where the
reference has none (aliasing). Report and JSON in `results/rate`; with
`--wav`, WAV files of every case at each rate, with one level per case so
that they compare by ear. No py78drums checkout needed; about 20 s.

## Rhythm files

```powershell
python -m tools.convert_patterns ..\..\py78drums\sequencer\patterns.py ..\examples\patterns\pe78.json
```

Converts a py78drums pattern file (read with `ast`, not run) to the JSON read
by the `sequencer` example; it needs no compiled module.

## Results

Each script prints its report and writes it to `results/<circuit>/report.txt`
(`--out` overrides the folder). The header records the date, the command, the
commits of py78drums, pywdf and sr1978drums (with `(local changes)` if a
checkout differs from its commit, line endings excluded) and the srwdf source
of `Cargo.lock`. Tolerances are relative to the peak of the reference. The
last line is a summary. The exit status is 0 if every comparison is within
its tolerance, 1 otherwise.

`results/` is not versioned.

## Layout

```
Cargo.toml                    standalone crate sr1978drums_py (cdylib)
src/
  lib.rs                      Python module sr1978drums_py
  machine/py_machine.rs       classes Machine, NoiseGenerator
  noise/py_collectors.rs      class Collectors
  noise/py_noise_voices.rs    class NoiseVoices
  tonal/py_tonal.rs           classes TwinTDrum, TonalDrum, TonalDrumD6
tools/
  compare_engine.py           shared: options, reference loading, metrics, report
  compare_collectors.py       Collectors vs NoiseVoices section C
  compare_tonal.py            TonalDrum, TwinTDrum vs py78drums TonalDrum
  compare_noise.py            (up to version 0.1.1) NoiseVoices, TonalDrumD6 vs py78drums NoiseVoices, TonalDrum(d6=True)
  bench_common.py             shared: output folder, report, WAV, decay times
  bench_tonal.py              bench of the tonal voices
  bench_noise.py              bench of the noise voices
  convert_patterns.py         py78drums pattern file -> JSON for the sequencer example
  plot_cost.py                plots of bench/cost.csv (bench_cost example)
  rate_compare.py             voices and machine at 48/96/192 kHz against 384 kHz
```

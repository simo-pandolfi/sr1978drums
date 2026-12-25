# sr1978drums

Real-time Rust implementation of the drum machine published in *Practical
Electronics*, January 1978 (PE78), modelled with wave digital filters (WDF).
It is the Rust port of [py78drums](https://github.com/simo-pandolfi/py78drums)
(`pe78/`), built on the [srwdf](https://github.com/simo-pandolfi/srwdf) library.

The primary goal of the port is runtime performance (cost per sample). Up to
version 0.1.1 every circuit was checked against py78drums running on the
corrected pywdf ([pywdf-ref](https://github.com/simo-pandolfi/pywdf-ref)),
through the Python bindings in [`py_wrapper/`](py_wrapper/README.md). Since
version 0.2.0 the noise section departs from it: see
[Differences from py78drums](#differences-from-py78drums).

**Status: version 0.2.0.** The whole machine (`machine::Machine`): the five
tonal voices, with the D6 link of the hi bongo to the snare; the four noise
voices (snare, long and short cymbal, maracas) with their collectors and
output; the output bus; the trimmers VR4, VR8, VR9; a noise generator; a
real-time sequencer example; the optimisation (results in
[`BENCH.md`](BENCH.md)); a study of the working sample rate
(`py_wrapper/tools/rate_compare.py`): at 48 kHz the claves is 14 cents flat and
the cymbals lose up to about 9 dB at 16–20 kHz; at 96 kHz the claves is 3.5
cents flat and the deterministic cases stay within 0.7 dB; no aliasing is
measurable.

## References

| Repository | Version | Role |
|---|---|---|
| srwdf | `v0.1.0` | WDF library (dependency) |
| py78drums | `v0.2.0-rc.2` | Python model, reference up to version 0.1.1 |
| pywdf-ref | `7cdf940` | corrected pywdf under py78drums |

## Structure

Modules are organised by layer. Each one comes from a part of py78drums:

| Module | Contents | py78drums |
|---|---|---|
| `nlroot` | R-type root with coupled nonlinear ports (MNA matrices, Newton on the port voltages); `RTypeJunction`, the linear junction alone, for roots with their own Newton | `pe78/wdf_nlroot.py` (`RTypeNLRoot`) |
| `devices::diode` | `lexp`, Shockley law | `pe78/wdf_nlroot.py` (`lexp`, `diode_law`), `NoiseVoices._shockley` |
| `devices::cd4011` | CD4011A gate with the inputs tied (square-law MOS stacks) | `pe78/twint.py` (`_mos`, `CD4011AGate`) |
| `devices::m253` | M253 trigger outputs (switched sources) | `pe78/m253.py` |
| `linalg` | Gaussian elimination with partial pivoting on fixed-size arrays; Cramer's rule for 2×2 and 3×3 systems | (`numpy.linalg`) |
| `voices::tonal` | `TwinTDrum` (edge detector, twin-T, CD4011A), `TwinTDrumD6` and `TonalDrumD6` (hi bongo with D6), `TonalDrum` (with C21), parameters of the five voices | `pe78/twint.py` (`TwinTDrum`), `pe78/drums.py` (`TonalDrum`, `*_PARAMS`) |
| `voices::noise::NoiseVoices` | snare, long and short cymbal, maracas: noise source, snare front end (TR5 + D7), maracas root, bases root (TR3, TR4), collectors | `pe78/noise_voices.py` (`NoiseVoices`), `pe78/noise.py` |
| `voices::noise::Collectors` | collectors of TR3/TR4, VR9, output R55/C31 on RLoad | `pe78/noise_voices.py`, `NoiseVoices` section C |
| `voices::noise::source` | noise source TR2, VR8 and `NoiseGenerator` | `pe78/noise.py`, with another model of TR2 |
| `spacing` | `NoiseSpacing`: cymbals and maracas never start together | (none) |
| `machine` | `Machine`: all the voices in the order of the py78drums sequencer, output bus with `bus_load_gains`, trimmers, sample rate | `sequencer/wdf_rithm.py` (`synthesize`, without the patterns), `pe78/drums.py` (`bus_load_gains`) |

The snare drives the hi bongo line through D6 as in py78drums: at every sample
`NoiseVoices::tick` takes the D6 current of the hi bongo of the previous
sample, then `NoiseVoices::hb_line` goes to `TonalDrumD6::tick` of the same
sample (the order of the py78drums sequencer).

The two variants of the twin-T voice share one generic core (`TwinTCore`):
`TwinTDrum` (13 leaves, 3 nonlinear ports) and `TwinTDrumD6` (14 leaves,
4 ports, the fourth is D6). Both are concrete types, with no dynamic dispatch.

### Differences from py78drums

**TR2 is a voltage source.** The noise comes from the base-emitter junction of
TR2 in avalanche. py78drums, like the LTspice schematic it follows, replaces
it with an ideal current source: the noise node, on the wiper of VR8, then sees
only the 90 kΩ towards +12 V. The attack of the cymbals reached the base of
TR3 through that node and, while the tail of a snare roll kept TR3 close to
conduction, made a loud click. A junction in avalanche holds its voltage, so
the node sees the two parts of VR8 in parallel (9 kΩ at the default) and the
click after the roll is gone. The snare keeps its level; the cymbals and the
maracas are about 6 dB louder, and VR8 acts differently on them (see
[The machine](#the-machine)). The density of the TR2 noise is set to keep the
level of the snare, not measured on a transistor.

**Cymbals and maracas never start together.** They share TR4: when long and
short cymbal start on the same sample, TR4 turns on at once and L2 makes a
click (21 mV on the noise output, 4 mV for the long cymbal alone). `Machine`
delays the gates that coincide so that they start 2 ms apart, in the order long
cymbal, short cymbal, maracas; the click goes down to 5 mV. Each gate keeps
its length, and a line that starts alone is not delayed. This is not in the
magazine circuit: `Machine::set_noise_spacing(0.0)` turns it off. A long cymbal
that starts after a short one still clicks.

`ltspice/PE78_noise_voices_spacing.asc` is the LTspice schematic of the noise
section with this model of TR2; one run plays the two cymbals together, then
2 ms apart.

### The nonlinear root

`nlroot::RTypeNlRoot` keeps the formulation of py78drums: unknowns are the port
voltages, the junction matrices come from the nodal analysis of the linear
leaves, and the Newton iteration has the same step limit and tolerance. The
comparison with py78drums is then limited by the Newton tolerance and by
rounding. It differs where the optimisation made it cheaper (see
[`BENCH.md`](BENCH.md)): the matrices are recomputed only for a set of leaf
resistances not seen recently (a cache of a few sets for the twin-T roots and
the snare front end) or, for the maracas, updated by a rank-one correction; the
Newton starts from a closed-form prediction at a gate edge and from an
extrapolation of the last two samples otherwise, and corrects the final port
currents to first order instead of evaluating the law once more; its step is
solved by Cramer's rule for 2 and 3 ports. A Newton that does not converge
keeps its last iterate and is counted (`nonconverged`) instead of raising an
error; the dense solves use the crate's own `linalg` on fixed-size arrays. Its
tests (`tests/nlroot.rs`) compare it with references computed without the WDF
(bisection, nodal Newton, trapezoidal rule); the tonal voices compare it with
py78drums (`py_wrapper/tools/compare_tonal.py`), and so did the noise voices up to
version 0.1.1 (`py_wrapper/tools/compare_noise.py`).

The snare front end has a two-dimensional Newton of its own, on the TR5 base
current and the D7 voltage (the composite port of py78drums); it uses
`nlroot::RTypeJunction` for the linear part and the iteration of py78drums
(step limit 0.2 V, tolerance 1e-10), except when the D6 current of the hi
bongo is imposed: then the D7 voltage, linear in that case, takes unlimited
steps, and the TR5 base voltage is predicted at the gate edges.

The gate thresholds and DC point of the CD4011A come from a bisection to
machine precision, where py78drums uses `scipy.optimize.brentq`: they agree
to a few ulp.

### The machine

`machine::Machine::tick(&gates)` advances one sample: `gates` is `[bool; 9]`
indexed by `machine::Trigger` (bd, sd, hb, lb, cd, lc, sc, mr, cl); in
py78drums only the threshold of the gate voltage matters. The result is the
voltage on the bus (the pre-amplifier input): the raw voice outputs
(`stems()`) weighted by the mutual load of the two sections. The mix balance
chosen by ear (py78drums `GAIN`) and the output level belong to the
application, not to the machine. `tick_with_noise` takes an external noise
sample, for comparisons.

Trimmers, with the py78drums values as defaults except VR9 (`machine::Trimmers`):

| Trimmer | Setter | Unit | Default |
|---|---|---|---|
| VR4 of each tonal voice | `set_vr4(TonalVoice, ohm)` | Ω, the potentiometer alone | 148–150 kΩ (`*_PARAMS`) |
| VR8, noise level | `set_vr8(pos)` | wiper position 0–1 | 0.9 (VR8U = 90 kΩ) |
| VR9, snare against cymbals and maracas | `set_vr9(pos)` | wiper position 0–1 | 34 kΩ / 220 kΩ (py78drums 80 kΩ) |

VR8 is not adjustable in py78drums (VR8U fixed at 90 kΩ). It sets the level
of the whole noise section, a little more for the cymbals and the maracas than
for the snare: from the default, about +4 dB (snare) and +5 to +6 dB (the
others) at 1, −6 and −8 dB at 0.6, −10 and −13 dB at 0.3 (checked in
`tests/machine.rs`). The gate switching voltage `vm` of the CD4011A is a
chip constant.

`set_sample_rate(fs)` rebuilds the voices at rest with the same trimmers; it
is meant to be called outside the audio callback.

Idle voices are not computed: a voice whose gate is off and whose output has
stayed below 1e-7 V for 10 ms goes back to its state of rest and outputs 0
until its next gate (a self-oscillating voice never sleeps; the hi bongo also
wakes when the snare line rises; the noise section sleeps when its hold
capacitors are below 1e-3 V, seconds after a cymbal). The four tonal voices
without D6 stay within 1e-7 V of a full computation; the noise output differs
momentarily by up to about 2 % of its peak after a sleep (the snare front end
integrates a pA leakage of D6 that a sleep forgets), with the energy unchanged.
`set_idle_skip(false)` computes every voice.

The noise of TR2 is a unit-variance sum of four uniform numbers
(`NoiseGenerator`, xoshiro256++): nearly Gaussian, bounded at ±3.46. The
noise voices respond to its tails through the exponential bases; against a
Gaussian source the output RMS is within 1.5 % and the peaks within about
0.5 dB, at about half the cost.

### Speed rather than adherence to pywdf

Where srwdf offers a faster structure than the one py78drums takes from
pywdf, sr1978drums uses it, and the comparison with py78drums uses a
tolerance instead of bit equality. The first case is the root of the
collectors: an srwdf `RootParallelNAdaptor` (parallel scattering in O(N))
instead of a `RootRTypeAdaptor` with the parallel scattering matrix (`S·a`).
The outputs differ by rounding only (relative difference ~1e-15, see
`tests/collectors.rs` and `py_wrapper/tools/compare_collectors.py`).

## Building

`.cargo/config.toml` builds for x86-64-v3 (AVX2, FMA: Intel Haswell and AMD
Excavator or later); `RUSTFLAGS` replaces this setting, for example
`set RUSTFLAGS=-C target-cpu=x86-64` (cmd) to build for older CPUs:

```powershell
cargo build --release
cargo test
```

## Real-time sequencer

`examples/sequencer` plays the rhythms of a pattern file on the default
audio output (cpal: WASAPI on Windows), with a numbered menu as the
py78drums sequencer:

```powershell
cargo run --release --example sequencer
cargo run --release --example sequencer -- --patterns my_rhythms.json --bpm 120
cargo run --release --example sequencer -- --gain noise=1.5 --vr4 bd=160e3 --vr8 0.7 --volume 1.5
```

Commands, then Enter: a rhythm number plays it (at the end of the cycle if
one is playing), `b N` sets the tempo, `s` stops or restarts, `l` lists the
rhythms, `q` quits. Options: `--patterns FILE`, `--bpm N`, `--gain NAME=G`
(bd, cl, lb, cd, hb, noise; default the py78drums `GAIN`), `--vr4 VOICE=OHM`,
`--vr8 POS`, `--vr9 POS`, `--volume V`, `--seed N`, `--sample-rate N`.

Timing as py78drums `synthesize`: 16th-note steps of `floor(60/bpm/4·fs)`
samples, gates on for the first half of the step, as the M252/M253 outputs
(SGS-ATES Technical Note 131, fig. 13); a snare step also sounds the hi bongo,
through D6 as in the circuit. The machine runs at the rate of the device: its
default rate, or the one asked with `--sample-rate N` (for example 96000), if
the device supports it; otherwise the error lists the rates it supports. On
Windows the device may offer only the rate of its default format, set in the
Sound settings. Output level: a fixed factor (`MASTER_GAIN`), set so that the
rhythms of `pe78.json` peak at 0.09 to 0.28 of full scale, with a margin for
denser ones; `--volume` scales it, and the output is limited to ±1.

Rhythm files (JSON) are made from a py78drums pattern file by
`py_wrapper/tools/convert_patterns.py`; `examples/patterns/pe78.json` comes
from py78drums `sequencer/patterns.py` (original rhythms). `--patterns` plays
any other file of the same form.

## Cost per sample

`examples/bench_cost` measures the cost per sample of each voice and of the
machine (idle, hits, two rhythms, all lines) at 48 and 96 kHz and appends one
CSV row per scenario to `bench/cost.csv`:

```powershell
cargo run --release --example bench_cost -- --label base
python -m tools.plot_cost            # from py_wrapper: plots and table in results/bench
```

For each scenario: the mean cost per sample; the worst sample and the 99.9th
percentile, from the minimum over repeated deterministic runs (which removes
the interruptions of the operating system); the worst block of 256 samples as a
fraction of its duration, the measure that matters for an audio buffer. Each
optimisation step has its own label; times are comparable only on the same
machine. The results of the optimisation are in [`BENCH.md`](BENCH.md).

## Bench

`py_wrapper/tools/bench_tonal.py` and `py_wrapper/tools/bench_noise.py`
measure the voices as the py78drums bench (`bench/`) and write a text
report, PNG plots and WAV files (see [`py_wrapper/README.md`](py_wrapper/README.md)).

## Conventions

* `f64` arithmetic, as srwdf and py78drums.
* No allocation, lock or dynamic dispatch in the per-sample `tick`; the WDF
  trees are concrete types.
* Names, values and signs of voltages and currents as in py78drums.
* Comments and identifiers in English; LF line endings; every `.rs` and `.py`
  file starts with the license header (`scripts/check_repo.py`).

## AI assistance

This project was developed with the help of Claude (Anthropic), an AI
assistant. The author directed the design choices; correctness relies on the
tests and on the comparisons with py78drums described above.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Programs built with sr1978drums contain srwdf, which derives from works under
the MIT and BSD 3-Clause licenses: their notices, in the
[ATTRIBUTION.md](https://github.com/simo-pandolfi/srwdf/blob/v0.1.0/ATTRIBUTION.md)
of srwdf, must accompany the binaries.

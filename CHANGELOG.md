# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.1] - 2026-12-21

### Changed

- `examples/sequencer`: the gates last the first half of the step (they were
  20 ms), as the M252/M253 outputs: in SGS-ATES Technical Note 131, fig. 13, a
  step lasts two clock periods and the output pulse one. Longer maracas and
  cymbals, the more the slower the tempo. The library does not change: the
  gate length is the caller's.
- Default VR9 (`Collectors::VR9_POS_DEFAULT`, `Trimmers::default`): wiper at
  34 kΩ / 220 kΩ (it was 80 kΩ / 220 kΩ, as py78drums).

## [0.1.0] - 2026-12-17

First public release.

### Added

- `machine::Machine`: the whole machine without the sequencer: five tonal
  voices, noise voices, output bus with the mutual load of the two sections,
  trimmers VR4, VR8 and VR9, sample rate; idle voices are not computed
  (`set_idle_skip`).
- `voices::tonal`: the five tonal voices (`TonalDrum`, `TwinTDrum`) and the hi
  bongo with its line driven by the snare through D6 (`TonalDrumD6`,
  `TwinTDrumD6`).
- `voices::noise`: `NoiseVoices` (snare, long and short cymbal, maracas),
  `Collectors`, and `source::NoiseGenerator`.
- `nlroot`: `RTypeNlRoot`, R-type root with coupled nonlinear ports, and
  `RTypeJunction`, its linear junction alone, with an optional matrix cache
  and rank-one updates.
- `devices`: diode (Shockley law), CD4011A gate, M253 outputs; `linalg`:
  dense solves on fixed-size arrays.
- `examples/sequencer`: real-time sequencer with a numbered menu and the
  original rhythms of py78drums (`examples/patterns/pe78.json`).
- `examples/bench_cost`: cost per sample of the voices and of the machine; the
  results of the optimisation are in [BENCH.md](BENCH.md).
- `py_wrapper`: Python bindings (`sr1978drums_py`, not part of the crate
  package), comparisons with py78drums, bench of the voices, study of the
  working sample rate.

[0.1.1]: https://github.com/simo-pandolfi/sr1978drums/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/simo-pandolfi/sr1978drums/releases/tag/v0.1.0

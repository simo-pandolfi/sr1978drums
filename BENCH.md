# Cost per sample: results of the optimisation

The optimisation of sr1978drums went in steps, F1 to F7: one change at a time,
measured before and after on the same machine with `examples/bench_cost`
(see the README, "Cost per sample"), kept only if it improved the mean, the
worst sample or the worst block of a scenario it touches by at least 5 % and
made none worse by more than 5 %, and if the comparisons with py78drums still
passed. All numbers here are from one machine: Intel64 Family 6 Model 142
(Windows), rustc 1.93.1, release build; timer resolution 100 ns. The raw rows
are in [`bench/cost.csv`](bench/cost.csv); `python -m tools.plot_cost` (from
`py_wrapper`) draws them. Times on another machine differ; only the ratios
are meant to carry over.

Each step was measured twice (two runs of 20 repetitions); the tables give the
best of the two. The budget of one sample is 20.8 µs at 48 kHz and 10.4 µs at
96 kHz.

## Steps

| Step | Change |
|---|---|
| base | the port before the optimisation |
| F1 | idle voices are not computed: a voice whose gate is off and whose output has stayed below 1e-7 V for 10 ms rests until its next gate; at most one voice falls asleep per sample |
| F2 | at a gate edge the Newton starts from a prediction: each diode that jumps is solved in closed form on its Thevenin (Wright omega) |
| F3a | the junction matrices of the twin-T roots are cached (4 sets of leaf resistances), equal to the bit to a recomputation |
| F4a | snare front end: unlimited step of the D7 voltage when the D6 current is imposed, prediction of the TR5 base voltage at the edges, matrix cache |
| F5 | cheaper Newton samples: leaf voltages from node pairs, start extrapolated from the last two samples, final currents corrected to first order |
| F3b | the maracas matrices, which change almost every sample, take a rank-one (Sherman–Morrison) update, recomputed every 256 updates |
| F6 | build for x86-64-v3 (AVX2, FMA) in `.cargo/config.toml`, outputs equal to the bit |
| F7 | the Newton step of 2 and 3 ports is solved by Cramer's rule instead of Gaussian elimination with pivoting |

Tried and dropped: a rank-one update for every matrix change of the twin-T
roots (the cache does better); a wave formulation of the nonlinear root and
matrices generated per circuit (no gain in the profile); SIMD across the tonal
voices (in the rhythms usually only one of the four tonal voices without D6 is
awake) and inside one solve (the compiler vectorises the products already;
the `exp` of the platform is hard to beat).

Labels of each step in the CSV, two runs each (the commits in the CSV belong
to the development history, which is not published):

| Step | Labels |
|---|---|
| base | `base20`, `base20b` |
| F1 | `F1c`, `F1cb` |
| F2 | `F2`, `F2b` |
| F3a | `F3a`, `F3ab` |
| F4a | `F4ac`, `F4acb` |
| F5 | `F5c`, `F5cb` |
| F3b | `F3b`, `F3bb` |
| F6 | `F6`, `F6b` |
| F7 | `F7`, `F7b` |

## The machine

The scenarios: idle (no gates), two rhythms at 120 BPM ("Vintage Rock" of
`pe78.json` and a denser "Mambo"), and all nine lines hit every 0.25 s. That
"Mambo" is not distributed with the crate: `bench_cost` now uses "Mambo
Classic" of `pe78.json`, whose times are not comparable with the column below.

Machine at 48 kHz, best of the two runs of each step: mean (ns) / worst sample (µs) / worst block of 256 samples (% of its duration).

| Step | Idle | Vintage rock | Mambo | All lines |
|---|---|---|---|---|
| base | 1882 / 2.0 / 9.1 | 2446 / 10.7 / 13.3 | 2641 / 13.6 / 14.7 | 3238 / 23.2 / 17.9 |
| F1 | 39 / 2.9 / 8.7 | 1620 / 10.6 / 11.9 | 2010 / 13.3 / 13.7 | 3139 / 21.3 / 18.1 |
| F2 | 38 / 2.9 / 8.8 | 1620 / 9.9 / 11.7 | 1989 / 8.2 / 13.8 | 3101 / 17.1 / 18.1 |
| F3a | 38 / 2.6 / 8.6 | 1693 / 11.0 / 11.6 | 1995 / 6.9 / 13.6 | 3204 / 10.5 / 17.9 |
| F4a | 38 / 2.8 / 8.6 | 1630 / 9.2 / 11.8 | 1980 / 6.6 / 13.9 | 3098 / 9.0 / 18.1 |
| F5 | 36 / 3.4 / 8.0 | 1430 / 9.4 / 10.2 | 1718 / 6.3 / 11.8 | 2552 / 8.9 / 15.1 |
| F3b | 36 / 3.1 / 7.9 | 1358 / 9.4 / 9.8 | 1666 / 6.6 / 11.5 | 2452 / 8.8 / 14.8 |
| F6 | 34 / 2.5 / 7.3 | 1329 / 8.4 / 9.3 | 1633 / 5.6 / 11.3 | 2416 / 8.2 / 14.6 |
| F7 | 33 / 2.4 / 6.8 | 1231 / 7.4 / 8.3 | 1449 / 5.0 / 9.6 | 2085 / 7.5 / 12.5 |

Machine at 96 kHz, best of the two runs of each step: mean (ns) / worst sample (µs) / worst block of 256 samples (% of its duration).

| Step | Idle | Vintage rock | Mambo | All lines |
|---|---|---|---|---|
| base | 1892 / 1.9 / 17.8 | 2414 / 11.8 / 26.4 | 2579 / 13.4 / 29.3 | 3146 / 22.1 / 36.6 |
| F1 | 37 / 3.0 / 17.7 | 1610 / 11.5 / 23.9 | 1973 / 14.3 / 27.7 | 3052 / 23.5 / 36.8 |
| F2 | 38 / 2.8 / 17.5 | 1598 / 11.0 / 23.6 | 1959 / 9.6 / 27.7 | 3019 / 17.7 / 36.8 |
| F3a | 37 / 3.0 / 17.3 | 1608 / 12.7 / 23.3 | 2140 / 7.8 / 27.4 | 3172 / 11.9 / 36.3 |
| F4a | 37 / 3.2 / 17.4 | 1604 / 10.4 / 23.7 | 1962 / 7.5 / 27.8 | 3038 / 10.0 / 37.1 |
| F5 | 35 / 3.3 / 15.5 | 1443 / 10.4 / 20.5 | 1691 / 7.1 / 24.1 | 2436 / 9.3 / 30.1 |
| F3b | 35 / 3.3 / 15.6 | 1370 / 10.6 / 19.7 | 1643 / 7.6 / 23.1 | 2348 / 10.3 / 28.9 |
| F6 | 34 / 2.5 / 14.8 | 1328 / 8.8 / 18.9 | 1599 / 6.8 / 22.4 | 2297 / 9.0 / 28.6 |
| F7 | 33 / 2.5 / 13.8 | 1232 / 8.5 / 17.0 | 1432 / 5.9 / 19.5 | 2030 / 8.2 / 24.7 |

From base to F7 the mean cost of a rhythm halves (−45…−50 %), and with all
lines it falls by a third; the worst sample, which comes from the gate edges,
falls from 11–23 µs (more than the budget of one sample at 96 kHz) to 5–8.5 µs;
the worst block of 256 samples, the measure that matters for an audio buffer,
falls from 18 % to 12 % of its duration at 48 kHz and from 37 % to 25 % at
96 kHz. The idle machine costs about 33 ns per sample; its worst sample
(2.4 µs) is the sample where the noise section falls asleep and is rebuilt.

## Every scenario

The voices alone (tonal voices and noise section), idle and hit every 0.25 s,
and the machine.

Every scenario, base against F7, best of the two runs: mean (ns), worst sample (ns), worst block (%).

| Scenario | 48 kHz mean | worst | block | 96 kHz mean | worst | block |
|---|---|---|---|---|---|---|
| bd idle | 215 → 144 | 200 → 200 | 0.96 → 0.54 | 223 → 150 | 200 → 200 | 1.92 → 1.05 |
| bd hits | 427 → 229 | 3200 → 900 | 2.38 → 1.44 | 426 → 223 | 3400 → 900 | 4.80 → 2.88 |
| cl idle | 220 → 148 | 200 → 200 | 0.96 → 0.53 | 218 → 143 | 300 → 200 | 1.92 → 1.05 |
| cl hits | 286 → 178 | 3400 → 900 | 2.37 → 1.46 | 284 → 171 | 3600 → 900 | 4.68 → 2.92 |
| lb idle | 217 → 143 | 200 → 200 | 0.96 → 0.53 | 212 → 147 | 200 → 200 | 1.92 → 1.05 |
| lb hits | 427 → 234 | 3300 → 900 | 2.29 → 1.44 | 402 → 225 | 3500 → 900 | 4.76 → 2.88 |
| cd idle | 217 → 150 | 300 → 200 | 0.96 → 0.52 | 214 → 144 | 200 → 200 | 1.92 → 1.06 |
| cd hits | 442 → 234 | 3300 → 900 | 2.34 → 1.44 | 417 → 222 | 3500 → 900 | 4.77 → 2.88 |
| hb(D6) idle | 302 → 261 | 300 → 300 | 1.44 → 1.44 | 308 → 268 | 300 → 300 | 2.88 → 2.88 |
| hb(D6) hits | 628 → 525 | 6000 → 1500 | 4.04 → 3.33 | 618 → 491 | 6500 → 1700 | 8.03 → 6.21 |
| noise idle | 647 → 558 | 700 → 700 | 3.03 → 2.74 | 647 → 550 | 800 → 700 | 6.09 → 5.49 |
| noise sd | 784 → 667 | 3000 → 1800 | 4.32 → 3.74 | 789 → 671 | 2700 → 2000 | 8.64 → 7.71 |
| noise lc | 939 → 739 | 1300 → 1100 | 4.83 → 3.52 | 960 → 749 | 1500 → 1200 | 9.60 → 7.39 |
| noise sc | 896 → 703 | 1200 → 1000 | 4.81 → 3.61 | 909 → 716 | 1500 → 1000 | 9.60 → 7.55 |
| noise mr | 872 → 669 | 2400 → 1300 | 4.93 → 3.66 | 863 → 689 | 2400 → 1500 | 9.91 → 7.33 |
| noise all | 1007 → 760 | 4400 → 2600 | 5.24 → 3.85 | 985 → 774 | 4700 → 3000 | 10.47 → 7.78 |
| machine idle | 1882 → 33 | 2000 → 2400 | 9.11 → 6.81 | 1892 → 33 | 1900 → 2500 | 17.79 → 13.83 |
| machine vintage rock | 2446 → 1231 | 10700 → 7400 | 13.32 → 8.30 | 2414 → 1232 | 11800 → 8500 | 26.44 → 17.01 |
| machine mambo | 2641 → 1449 | 13600 → 5000 | 14.74 → 9.57 | 2579 → 1432 | 13400 → 5900 | 29.27 → 19.53 |
| machine all lines | 3238 → 2085 | 23200 → 7500 | 17.86 → 12.45 | 3146 → 2030 | 22100 → 8200 | 36.59 → 24.68 |


The tonal voices alone are not put to sleep (that is a matter of the machine),
so their idle cost is the cost of the Newton at rest. The hi bongo with D6 (4
nonlinear ports) gains least: it keeps the Gaussian elimination and is the one
voice whose matrices see six sets of resistances.

## Accuracy

Every step kept the comparisons with py78drums within their tolerances:
tonal voices within 4.7e-10 of the peak (`compare_tonal`, 90 cases), noise
voices within 1.3e-9 (`compare_noise`, 194 cases), collectors 3.6e-15. F3a
and F6 are equal to the bit to the step before. F1 changes the outputs only
around a sleep: the tonal voices without D6 stay within 1e-7 V of a full
computation, the noise output differs momentarily by up to about 2 % of its
peak after the noise section or the hi bongo has slept (energy unchanged;
`set_idle_skip(false)` computes every voice). The other steps change the
outputs within the Newton tolerance (F5: 2.8e-13 of the peak, F3b: 3e-12,
F7: 3e-12).

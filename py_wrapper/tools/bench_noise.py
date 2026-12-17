# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bench of the noise voices (sr1978drums ``NoiseVoices``): snare, long
cymbal, short cymbal, maracas, in one format (py78drums
``bench/wdf_snare_test.py`` and ``bench/wdf_cymb_test.py``, made uniform).

Run from the ``py_wrapper`` folder, after ``maturin develop --release``::

    python -m tools.bench_noise [--fs 48000] [--vr8 0.9] [--vr9 0.364] [--seed N] [--out DIR] [--show]

For each voice, one hit of 20 ms at 10 ms on a fresh ``NoiseVoices`` (the
other gates at 0 V), 2 s long, with the noise of the sr1978drums generator
(``NoiseGenerator``, fixed seed):

* peak of the output; T40 and T60 on the RMS envelope over 5 ms windows
  (time from the start of the gate to the last window above -40/-60 dB of
  the envelope peak); spectral centroid of the first 200 ms after the gate;
* peak of the control voltage and its theoretical time constant: C27 for the
  snare (R50·C27), C23 (R47·C23), C24 (R44·C24), C26 (R46·C26) for the long
  cymbal, the short cymbal and the maracas;
* plot ``noise_analysis.png``, one row per voice: output with its envelope;
  control voltage with the base drive (V_B3 for the snare, V_ENV for the
  others); spectrum (Welch, dB). WAV ``noise_<voice>.wav``.

Report: ``noise.txt``.
"""

import numpy as np
import matplotlib
from scipy import signal as sps

import sr1978drums_py

from tools import bench_common as bc

V_GATE = 4.85
GATE_START_S = 0.010
GATE_S = 0.020
DURATION_S = 2.0
CENTROID_S = 0.200
# voice, name, gate column, control observable, its time constant, base drive
VOICES = [
    ("sd", "Snare", 0, "v_c27", ("R50", "C27"), "v_b3", "tab:blue"),
    ("lc", "Long cymbal", 1, "v_c23", ("R47", "C23"), "v_env", "tab:red"),
    ("sc", "Short cymbal", 2, "v_c24", ("R44", "C24"), "v_env", "tab:orange"),
    ("mr", "Maracas", 3, "v_c26", ("R46", "C26"), "v_env", "tab:green"),
]


def main():
    parser = bc.parse_args(__doc__.splitlines()[0], 48000.0)
    parser.add_argument("--vr8", type=float, default=None, help="VR8 wiper position (default 0.9)")
    parser.add_argument("--vr9", type=float, default=None, help="VR9 wiper position (default 80k/220k)")
    parser.add_argument("--seed", type=int, default=1978, help="noise seed")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs = args.fs
    k = sr1978drums_py.NoiseVoices.constants()
    out = bc.out_dir(args.out)
    n = int(round(DURATION_S * fs))
    k0, k1 = int(round(GATE_START_S * fs)), int(round((GATE_START_S + GATE_S) * fs))
    noise = sr1978drums_py.NoiseGenerator(args.seed).block(n)

    lines = bc.header("sr1978drums noise voices: peak, T40, T60, centroid, control voltage")
    lines.append(f"fs {fs:g} Hz, gate {GATE_S * 1e3:g} ms at {GATE_START_S * 1e3:g} ms, {DURATION_S:g} s, "
                 f"noise seed {args.seed}, VR8 {args.vr8 if args.vr8 is not None else 'default'}, "
                 f"VR9 {args.vr9 if args.vr9 is not None else 'default'}")
    lines.append("T40/T60 on the 5 ms RMS envelope, from the start of the gate")
    lines.append("")
    lines.append(f"{'voice':<13} {'peak (V)':>9} {'T40 (ms)':>9} {'T60 (ms)':>9} {'centroid':>9}"
                 f" {'control':>7} {'peak (V)':>9} {'tau (ms)':>9}  wav")

    fig, axes = plt.subplots(len(VOICES), 3, figsize=(18, 4 * len(VOICES)), constrained_layout=True)
    fig.suptitle("sr1978drums noise voices: output, control voltage, spectrum", fontsize=13)
    t = np.arange(n) / fs * 1e3
    for row, (v, name, col, ctl, (rk, ck), base, colour) in enumerate(VOICES):
        nv = sr1978drums_py.NoiseVoices(fs, args.vr9)
        if args.vr8 is not None:
            nv.set_vr8(args.vr8)
        gates = [np.zeros(n) for _ in range(4)]
        gates[col][k0:k1] = V_GATE
        d = nv.process_block(*gates, noise)
        y = np.asarray(d["out"])
        env = bc.envelope(y, fs)
        t40 = (bc.decay_time(env, fs, -40) - GATE_START_S) * 1e3
        t60 = (bc.decay_time(env, fs, -60) - GATE_START_S) * 1e3
        cen = bc.spectral_centroid(y[k1:k1 + int(round(CENTROID_S * fs))], fs)
        c = np.asarray(d[ctl])
        tau = k[rk] * k[ck] * 1e3
        wav = bc.save_wav(out, f"noise_{v}", y, fs)
        lines.append(f"{name:<13} {np.abs(y).max():>9.4f} {t40:>9.1f} {t60:>9.1f} {cen:>8.0f}Hz"
                     f" {ctl[2:].upper():>7} {np.abs(c).max():>9.4f} {tau:>9.1f}  {wav.name}"
                     f"{'  (non-converged ' + str(nv.nonconverged) + ')' if nv.nonconverged else ''}")

        ax = axes[row, 0]
        ax.plot(t, y, color=colour, lw=0.5, alpha=0.8, label="output")
        ax.plot(t, env * np.sqrt(2), color="k", lw=1.0, label="RMS envelope x sqrt2")
        ax.set_title(f"{name}  peak {np.abs(y).max():.3f} V  T40 {t40:.0f} ms  T60 {t60:.0f} ms", fontsize=9)
        ax.set_xlim(0, min(DURATION_S * 1e3, max(2.0 * t60, 100.0)))
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("V")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.4)
        ax = axes[row, 1]
        ax.plot(t, c, color=colour, lw=1.2, label=f"{ctl[2:].upper()} (tau {tau:.0f} ms)")
        ax.plot(t, np.asarray(d[base]), color="k", lw=0.8, alpha=0.7, label=base[2:].upper())
        ax.axvspan(GATE_START_S * 1e3, (GATE_START_S + GATE_S) * 1e3, color="gray", alpha=0.2, label="gate")
        ax.set_xlim(0, min(DURATION_S * 1e3, max(2.0 * t60, 100.0)))
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("V")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.4)
        ax = axes[row, 2]
        seg = y[k0:k0 + max(int(round(t60 * 1e-3 * fs)), 256)]
        f, p = sps.welch(seg, fs, nperseg=min(2048, len(seg)))
        ax.semilogx(f[1:], 10 * np.log10(p[1:] + 1e-30), color=colour, lw=0.8)
        ax.axvline(cen, color="k", ls="--", lw=0.8, alpha=0.6, label=f"centroid {cen:.0f} Hz")
        ax.set_xlim(20, fs / 2)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("PSD (dB V^2/Hz)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.4, which="both")
    fig.savefig(out / "noise_analysis.png", dpi=120, bbox_inches="tight")

    lines += ["", "plot: noise_analysis.png"]
    bc.write_report(out, "noise", lines)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

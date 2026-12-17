# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bench of the five tonal voices (sr1978drums ``TonalDrum``), with the
measurements of py78drums ``bench/wdf_twint_test.py``.

Run from the ``py_wrapper`` folder, after ``maturin develop --release``::

    python -m tools.bench_tonal [--fs 48000] [--vr4 bd=150e3 ...] [--out DIR] [--show]

For each voice (bass drum, conga, hi bongo, low bongo, claves; without D6),
one hit of 10 ms at the given VR4 (default: the py78drums values):

* frequency of the spectral peak, T40 and T60 (last sample above -40/-60 dB
  of the peak) over a 0.7 s window, as py78drums;
* waveform and spectrum plot (``tonal_analysis.png``), WAV (``tonal_<voice>.wav``).

VR4 scan, 0 to 470 kOhm in 20 steps (as py78drums ``find_vr4_range``): T60
over 1 s and the RMS of the output 0.5 s long after 1 s of decay; a voice is
"useful" where T60 is at least 40 ms (20 ms for the claves) and the residual
RMS is below 1e-4 V (no self-oscillation). Plot ``tonal_vr4_range.png``.

Report: ``tonal.txt``.
"""

import numpy as np
import matplotlib

import sr1978drums_py

from tools import bench_common as bc

VOICES = [("bd", "Bass Drum", "tab:blue"), ("cd", "Conga", "tab:orange"),
          ("hb", "Hi Bongo", "tab:green"), ("lb", "Low Bongo", "tab:red"),
          ("cl", "Claves", "tab:purple")]
V_GATE = 5.0
HIT_S = 0.010
WINDOW_S = 0.7
SCAN_S = 1.0
SILENCE_S = 0.5
SILENCE_THRESHOLD = 1e-4
VR4_SCAN = np.linspace(0.0, 470e3, 20)


def gate(n, fs):
    g = np.zeros(n)
    g[:int(round(HIT_S * fs))] = V_GATE
    return g


def hit(voice, fs, vr4, duration):
    """Output of one hit (DC removed, as py78drums ``simulate`` before the
    normalisation)."""
    d = sr1978drums_py.TonalDrum(fs, voice, vr4=vr4)
    y = np.asarray(d.process_block(gate(int(round(duration * fs)), fs)))
    return y - y.mean(), d


def residual_rms(voice, fs, vr4):
    d = sr1978drums_py.TonalDrum(fs, voice, vr4=vr4)
    n_decay, n_sil = int(round(SCAN_S * fs)), int(round(SILENCE_S * fs))
    g = np.concatenate([gate(n_decay, fs), np.zeros(n_sil)])
    y = np.asarray(d.process_block(g))
    return float(np.sqrt(np.mean(y[n_decay:] ** 2)))


def main():
    parser = bc.parse_args(__doc__.splitlines()[0], 48000.0)
    parser.add_argument("--vr4", nargs="*", default=[], metavar="VOICE=OHM",
                        help="VR4 of a voice, e.g. bd=150e3 (default: py78drums values)")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs = args.fs
    vr4 = {}
    for item in args.vr4:
        k, v = item.split("=")
        vr4[k] = float(v)
    out = bc.out_dir(args.out)
    lines = bc.header("sr1978drums tonal voices: frequency, T40, T60, VR4 range")
    lines.append(f"fs {fs:g} Hz, hit {HIT_S * 1e3:g} ms at {V_GATE:g} V, window {WINDOW_S:g} s")
    lines.append("")
    lines.append(f"{'voice':<10} {'VR4 (kOhm)':>10} {'freq (Hz)':>10} {'T40 (ms)':>9} {'T60 (ms)':>9}  wav")

    fig, axes = plt.subplots(len(VOICES), 2, figsize=(14, 4 * len(VOICES)), constrained_layout=True)
    fig.suptitle("sr1978drums tonal voices: waveform and spectrum", fontsize=13)
    t = np.arange(int(round(WINDOW_S * fs))) / fs * 1e3
    for row, (v, name, col) in enumerate(VOICES):
        y, d = hit(v, fs, vr4.get(v), WINDOW_S)
        f0 = bc.peak_frequency(y, fs)
        t40, t60 = bc.decay_time(y, fs, -40) * 1e3, bc.decay_time(y, fs, -60) * 1e3
        r = vr4.get(v, sr1978drums_py_default_vr4(v))
        wav = bc.save_wav(out, f"tonal_{v}", y, fs)
        lines.append(f"{name:<10} {r / 1e3:>10.1f} {f0:>10.1f} {t40:>9.1f} {t60:>9.1f}  {wav.name}"
                     f"{'  (non-converged ' + str(d.nonconverged) + ')' if d.nonconverged else ''}")
        ax = axes[row, 0]
        ax.plot(t, y, color=col, lw=0.8)
        ax.set_title(f"{name}  VR4 {r / 1e3:.0f} k  {f0:.1f} Hz  T40 {t40:.0f} ms  T60 {t60:.0f} ms", fontsize=9)
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("V")
        ax.set_xlim(0, 300 if t60 < 250 else t[-1])
        ax.grid(alpha=0.4)
        ax = axes[row, 1]
        mag = np.abs(np.fft.rfft(y))
        f = np.fft.rfftfreq(len(y), 1.0 / fs)
        ax.plot(f, mag, color=col, lw=0.8)
        ax.axvline(f0, color="k", ls="--", lw=0.8, alpha=0.6, label=f"peak {f0:.1f} Hz")
        ax.set_xlim(0, min(max(f0 * 3, 1500), 5000))
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("magnitude")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.4)
    fig.savefig(out / "tonal_analysis.png", dpi=120, bbox_inches="tight")

    lines += ["", "VR4 scan: useful range (T60 >= 40 ms, 20 ms for the claves; residual RMS < 1e-4 V)", ""]
    fig2, axes2 = plt.subplots(len(VOICES), 1, figsize=(10, 4 * len(VOICES)), constrained_layout=True)
    fig2.suptitle("sr1978drums: VR4 useful range per voice", fontsize=12)
    rk = VR4_SCAN / 1e3
    for row, (v, name, col) in enumerate(VOICES):
        t60_min = 20.0 if v == "cl" else 40.0
        t60s = np.array([bc.decay_time(hit(v, fs, r, SCAN_S)[0], fs, -60) * 1e3 for r in VR4_SCAN])
        rms = np.array([residual_rms(v, fs, r) for r in VR4_SCAN])
        ok = (t60s >= t60_min) & np.isfinite(rms) & (rms < SILENCE_THRESHOLD)
        if ok.any():
            lo, hi = VR4_SCAN[ok][0], VR4_SCAN[ok][-1]
            lines.append(f"{name:<10} {lo / 1e3:6.0f} - {hi / 1e3:6.0f} kOhm   T60 {t60s[ok][0]:.0f} - {t60s[ok][-1]:.0f} ms")
        else:
            lo = hi = float("nan")
            lines.append(f"{name:<10} no useful range")
        ax = axes2[row]
        ax.plot(rk, t60s, color=col, lw=1.5, label="T60 (ms)")
        ax.set_ylabel("T60 (ms)", color=col)
        ax2 = ax.twinx()
        ax2.plot(rk, np.clip(rms, 0, SILENCE_THRESHOLD * 10) * 1e4, color="gray", ls="--", lw=1.0,
                 label="residual RMS x1e4")
        ax2.axhline(SILENCE_THRESHOLD * 1e4, color="gray", ls=":", lw=0.8)
        ax2.set_ylabel("RMS x1e4", color="gray")
        if ok.any():
            ax.axvspan(lo / 1e3, hi / 1e3, alpha=0.15, color=col, label=f"useful {lo / 1e3:.0f}-{hi / 1e3:.0f} k")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("VR4 (kOhm)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    fig2.savefig(out / "tonal_vr4_range.png", dpi=120, bbox_inches="tight")

    lines += ["", "plots: tonal_analysis.png, tonal_vr4_range.png"]
    bc.write_report(out, "tonal", lines)
    if args.show:
        plt.show()


def sr1978drums_py_default_vr4(voice):
    """Default VR4 of a voice (the py78drums value), read from a Machine."""
    return sr1978drums_py.Machine(48000.0).trimmers()["vr4"][voice]


if __name__ == "__main__":
    main()

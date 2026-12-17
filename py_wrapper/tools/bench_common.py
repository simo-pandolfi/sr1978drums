# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared parts of the bench scripts (``bench_tonal.py``, ``bench_noise.py``).

The bench measures the sr1978drums voices (through ``sr1978drums_py``) as the
py78drums bench (``bench/wdf_twint_test.py``, ``bench/wdf_snare_test.py``,
``bench/wdf_cymb_test.py``) and writes, under ``results/bench`` (``--out``
overrides it): a text report, PNG plots and one WAV file per voice.

WAV files: 32-bit float, mono, DC removed, peak normalised to 0.5 (as the
tonal bench and the sequencer of py78drums).

Decay times (py78drums ``get_t40``/``get_t60``): the time of the last sample
whose level is above -40 dB (-60 dB) of the peak. On the tonal voices the
level is the signal itself; on the noise voices it is the RMS envelope over
5 ms windows (``envelope``), because the noise makes the raw signal unstable.
"""

import argparse
import datetime
import pathlib
import sys

import numpy as np
from scipy.io import wavfile

from tools import compare_engine as ce

ENV_WINDOW_S = 0.005


def parse_args(description, fs_default):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--fs", type=float, default=fs_default, help=f"sample rate (default {fs_default:g})")
    parser.add_argument("--out", type=pathlib.Path, default=None,
                        help="output folder (default: py_wrapper/results/bench)")
    parser.add_argument("--show", action="store_true", help="also show the plots")
    return parser


def out_dir(path):
    d = (path or ce.PY_WRAPPER_DIR / "results" / "bench").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def header(title):
    """Report header: title, date, command, sr1978drums commit, srwdf source."""
    return [
        f"# {title}",
        "",
        f"date:        {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"command:     {' '.join([pathlib.Path(sys.executable).name, *sys.argv])}",
        f"sr1978drums: {ce.SR1978DRUMS_DIR} @ {ce.git_describe(ce.SR1978DRUMS_DIR)}",
        f"srwdf:       {ce.srwdf_source()}",
        "",
    ]


def write_report(directory, name, lines):
    text = "\n".join(lines) + "\n"
    print(text, end="")
    path = directory / f"{name}.txt"
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"report: {path}")


def save_wav(directory, name, signal, fs):
    x = np.asarray(signal, dtype=float)
    x = x - x.mean()
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak * 0.5
    path = directory / f"{name}.wav"
    wavfile.write(path, int(round(fs)), x.astype(np.float32))
    return path


def decay_time(level, fs, db):
    """Time (s) of the last sample of ``level`` above ``db`` dB of its peak;
    0 if the peak is 0."""
    level = np.abs(np.asarray(level, dtype=float))
    peak = level.max()
    if peak == 0.0:
        return 0.0
    idx = np.nonzero(level > peak * 10.0 ** (db / 20.0))[0]
    return idx[-1] / fs if len(idx) else 0.0


def envelope(signal, fs, window_s=ENV_WINDOW_S):
    """RMS over consecutive windows, held over each window (same length as
    ``signal``)."""
    x = np.asarray(signal, dtype=float)
    w = max(1, int(round(window_s * fs)))
    n = len(x) // w * w
    rms = np.sqrt(np.mean(x[:n].reshape(-1, w) ** 2, axis=1))
    env = np.repeat(rms, w)
    if n < len(x):
        tail = np.sqrt(np.mean(x[n:] ** 2))
        env = np.concatenate([env, np.full(len(x) - n, tail)])
    return env


def peak_frequency(signal, fs):
    """Frequency (Hz) of the spectral peak (py78drums ``get_peak_freq``)."""
    mag = np.abs(np.fft.rfft(signal))
    return np.fft.rfftfreq(len(signal), 1.0 / fs)[np.argmax(mag)]


def spectral_centroid(signal, fs):
    """Amplitude-weighted mean frequency (Hz)."""
    mag = np.abs(np.fft.rfft(signal))
    f = np.fft.rfftfreq(len(signal), 1.0 / fs)
    return float(np.sum(f * mag) / np.sum(mag)) if mag.sum() > 0 else 0.0

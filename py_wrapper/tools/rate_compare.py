# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Working sample rate and aliasing.

The same voices rendered by sr1978drums at 48, 96 and 192 kHz and compared
with 384 kHz (the reference), on the model of py78drums
``tools/rate_compare.py`` (which used 192 kHz as the reference).

Cases: the five tonal voices (``TonalDrum``, one hit) and the bass drum at
three VR4 values; the noise voices (``NoiseVoices``) without noise (the
envelopes and bases alone, deterministic) and with noise (band levels only);
two rhythms of the machine (``Machine``, 4 s, internal noise generator).

For every case and rate: output peak, RMS below 20 kHz,
dominant frequency and its offset from the reference in cents (not for the
noise voices), time to
-40 dB of the envelope, the largest difference of the 1/3-octave band levels
from 25 Hz to 20 kHz against the reference (bands within 60 dB of the
strongest). Deterministic cases also:

* ``err<20k``: RMS of the difference from the reference below 20 kHz, best
  lag within +-8 samples at 384 kHz, relative to the RMS of the reference
  below 20 kHz (frequency warping, aliasing and every other rate effect
  together);
* ``spur``: aliasing, as energy where the reference has none. The spectra of
  the signal and of the reference (4-term Blackman-Harris window, same length
  in seconds, so the same bins) are compared below 20 kHz; the bins where the reference is
  more than 80 dB below its strongest bin (and so are the 3 bins on each
  side) are "empty"; ``spur`` is the energy of the signal in the empty bins
  relative to its total energy below 20 kHz, in dB, and ``spur ref`` the same
  for the reference itself (the floor of the method: window leakage).
  Nonlinear stages (the CD4011A gate, the diodes) fold their harmonics above
  fs/2 back into the band; the linear WDF stages do not alias (the bilinear
  transform warps frequency instead).

WAV files (``--wav``): every case and rhythm at each rate, 32-bit float,
mono, DC removed, scaled by one common factor per case (the reference peak to
0.5), so levels compare across rates.

Usage (from py_wrapper):
    python -m tools.rate_compare [--only tonal|noise|machine] [--match TEXT] [--wav] [--out DIR]

Output: ``results/rate/rate_compare.txt`` and ``rate_compare.json``.
"""

import argparse
import json
import pathlib
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, welch
from scipy.signal.windows import blackmanharris

import sr1978drums_py as rd
from tools import bench_common as bc
from tools import compare_engine as ce

RATES = (48000, 96000, 192000)
REF = 384000
ALL = RATES + (REF,)
V_GATE = 4.85
BAND_HZ = 20000.0
EMPTY_DB = 80.0
EMPTY_GUARD = 3
PATTERNS = ce.SR1978DRUMS_DIR / "examples" / "patterns"
RHYTHMS = (("pe78.json", "Vintage Rock"), ("pe78.json", "Mambo Classic"))
BPM = 120.0
HIT_S = 0.020
NOISE_SEED = 42


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", choices=("tonal", "noise", "machine"), default=None)
    p.add_argument("--match", default=None, help="only cases whose name contains this text")
    p.add_argument("--wav", action="store_true", help="also write WAV files")
    p.add_argument("--out", type=pathlib.Path, default=None,
                   help="output folder (default: py_wrapper/results/rate)")
    return p.parse_args()


# -----------------------------------------------------------------------------
# Cases
# -----------------------------------------------------------------------------
def gate(n, fs, pulses, level=V_GATE):
    v = np.zeros(n)
    for a, g in pulses:
        i = int(round(a * fs))
        v[i:i + int(round(g * fs))] = level
    return v


def cases():
    out = []
    for v in ("bd", "cd", "hb", "lb", "cl"):
        out.append((f"tonal_{v}", dict(kind="tonal", voice=v, vr4=None, dur=0.5)))
    for vr4 in (0.0, 180e3, 220e3):
        out.append((f"tonal_bd_vr4_{int(vr4 / 1e3)}k",
                    dict(kind="tonal", voice="bd", vr4=vr4, dur=0.5)))
    for name, voice, g in (("sd", "sd", 0.01), ("lc", "lc", 0.02), ("sc", "sc", 0.02),
                           ("mr", "mr", 0.02)):
        out.append((f"noise_{name}_det", dict(kind="noise", gates={voice: [(0.01, g)]},
                                              noise=False, dur=0.6)))
    out.append(("noise_lc_sd_det", dict(kind="noise", gates={"lc": [(0.01, 0.02)],
                                                             "sd": [(0.25, 0.01)]},
                                        noise=False, dur=0.6)))
    for name, voice, g in (("sd", "sd", 0.01), ("lc", "lc", 0.02)):
        out.append((f"noise_{name}_noise", dict(kind="noise", gates={voice: [(0.01, g)]},
                                                noise=True, dur=0.6)))
    for file, rhythm in RHYTHMS:
        out.append((f"machine_{rhythm.lower().replace(' ', '_')}",
                    dict(kind="machine", file=file, rhythm=rhythm, dur=4.0, noise=True)))
    return out


def rhythm_gates(file, rhythm, n, fs):
    data = json.loads((PATTERNS / file).read_text(encoding="utf-8"))
    p = next(q for q in data["patterns"] if q["name"] == rhythm)
    order = ("bd", "sd", "hb", "lb", "cd", "lc", "sc", "mr", "cl")
    step = int(60.0 / BPM / 4.0 * fs)
    hit = int(round(HIT_S * fs))
    g = np.zeros((n, 9), dtype=bool)
    for k in range(0, n, step):
        s = (k // step) % p["steps"]
        for j, v in enumerate(order):
            if p["voices"].get(v, [0] * p["steps"])[s]:
                g[k:k + hit, j] = True
    return g


def render(cfg, fs):
    n = int(round(cfg["dur"] * fs))
    if cfg["kind"] == "tonal":
        d = rd.TonalDrum(fs, cfg["voice"], vr4=cfg["vr4"])
        return np.asarray(d.process_block(gate(n, fs, [(0.01, 0.01)])))
    if cfg["kind"] == "noise":
        nv = rd.NoiseVoices(fs)
        g = {v: gate(n, fs, cfg["gates"].get(v, [])) for v in ("sd", "lc", "sc", "mr")}
        rng = np.random.default_rng(NOISE_SEED)
        noise = rng.standard_normal(n) if cfg["noise"] else np.zeros(n)
        return np.array([nv.tick(g["sd"][i], g["lc"][i], g["sc"][i], g["mr"][i], noise[i])
                         for i in range(n)])
    m = rd.Machine(fs)
    out, _ = m.process_block(rhythm_gates(cfg["file"], cfg["rhythm"], n, fs))
    return np.asarray(out)


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def lowpass_20k(x, fs):
    """Below 20 kHz: decimated to 48 kHz (polyphase, anti-alias filter)."""
    return resample_poly(x, 1, fs // 48000) if fs != 48000 else x


def basic(x, fs):
    m = {"peak": float(np.max(np.abs(x)))}
    m["rms_20k"] = float(np.sqrt(np.mean(lowpass_20k(x, fs) ** 2)))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), 8 * len(x)))
    f = np.fft.rfftfreq(8 * len(x), 1 / fs)
    m["f_dom"] = float(f[np.argmax(spec)])
    env = np.abs(x)
    w = max(1, int(0.002 * fs))
    env = np.convolve(env, np.ones(w) / w, mode="same")
    idx = np.nonzero(env > env.max() * 10 ** (-40 / 20))[0]
    m["t40_ms"] = float(1e3 * idx[-1] / fs) if len(idx) else 0.0
    return m


def third_octave_levels(x, fs, psd=False):
    if psd:
        f, p = welch(x, fs, nperseg=min(len(x), int(round(0.17 * fs))))
    else:
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(len(x), 1 / fs)
        p = 2.0 * np.abs(X) ** 2 / (len(x) * fs) / (f[1] - f[0])
    centers = 1000 * 2.0 ** (np.arange(-16, 14) / 3)          # 25 Hz ... 20 kHz
    lev = []
    for c in centers:
        sel = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        e = np.sum(p[sel]) * (f[1] - f[0])
        lev.append(10 * np.log10(e + 1e-30))
    return centers, np.array(lev)


def to_ref(x, fs):
    return resample_poly(x, REF // fs, 1) if fs != REF else x


def err_20k(x, fs, ref):
    """Relative RMS difference below 20 kHz, best lag within +-8 samples at REF."""
    y = to_ref(x, fs)
    n = min(len(y), len(ref))
    best = None
    for lag in range(-8, 9):
        a = y[max(0, lag):n + min(0, lag)]
        b = ref[max(0, -lag):n - max(0, lag)]
        a, b = lowpass_20k(a, REF), lowpass_20k(b, REF)
        e = np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2))
        if best is None or e < best[0]:
            best = (float(e), lag)
    return best


def band_spectrum(x, fs, seconds):
    """Energy spectrum below BAND_HZ with bins 1/seconds apart (4-term
    Blackman-Harris window, sidelobes -92 dB)."""
    n = int(round(seconds * fs))
    X = np.fft.rfft(x[:n] * blackmanharris(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    keep = f < BAND_HZ
    return np.abs(X[keep]) ** 2


def spurious(x, fs, ref, seconds):
    """Energy of x where the reference has none (see the module docstring), dB."""
    s, r = band_spectrum(x, fs, seconds), band_spectrum(ref, REF, seconds)
    k = min(len(s), len(r))
    s, r = s[:k], r[:k]
    empty = r < r.max() * 10 ** (-EMPTY_DB / 10)
    for g in range(1, EMPTY_GUARD + 1):                  # leakage guard around the lines
        empty[g:] &= r[:-g] < r.max() * 10 ** (-EMPTY_DB / 10)
        empty[:-g] &= r[g:] < r.max() * 10 ** (-EMPTY_DB / 10)
    if not empty.any():
        return None, None, 0.0
    db = lambda e, t: 10 * np.log10(e / t + 1e-300)
    return (float(db(s[empty].sum(), s.sum())), float(db(r[empty].sum(), r.sum())),
            float(empty.mean()))


def cents(f, f_ref):
    return float(1200 * np.log2(f / f_ref)) if f > 0 and f_ref > 0 else float("nan")


def save_wavs(directory, name, sig, scale):
    for fs, x in sig.items():
        y = (np.asarray(x) - np.mean(x)) * scale
        wavfile.write(directory / f"{name}_{fs // 1000}k.wav", fs, y.astype(np.float32))


# -----------------------------------------------------------------------------
def main():
    a = parse_args()
    out = bc.out_dir(a.out or ce.PY_WRAPPER_DIR / "results" / "rate")
    selected = [c for c in cases()
                if (a.only is None or c[1]["kind"] == a.only) and (a.match is None or a.match in c[0])]
    lines = bc.header("sr1978drums: working sample rate and aliasing")
    lines += [f"rates: {', '.join(str(f) for f in RATES)} Hz against {REF} Hz; bands and errors "
              f"below {BAND_HZ / 1000:.0f} kHz; empty bins {EMPTY_DB:.0f} dB below the strongest", ""]
    report = {}
    for name, cfg in selected:
        t0 = time.time()
        sig = {fs: render(cfg, fs) for fs in ALL}
        ref = sig[REF]
        psd = cfg.get("noise", False)
        c, lref = third_octave_levels(ref, REF, psd=psd)
        keep = lref > lref.max() - 60
        mref = basic(ref, REF)
        r = {"ref": mref}
        for fs in RATES:
            x = sig[fs]
            m = basic(x, fs)
            m["cents"] = cents(m["f_dom"], mref["f_dom"]) if cfg["kind"] != "noise" else None
            _, lev = third_octave_levels(x, fs, psd=psd)
            d = lev - lref
            k = keep & (c < 0.45 * fs)
            m["band_max_db"] = float(np.max(np.abs(d[k])))
            m["band_worst_hz"] = float(c[k][np.argmax(np.abs(d[k]))])
            if not psd:
                m["err_20k"], m["lag_384k"] = err_20k(x, fs, ref)
                m["spur_db"], m["spur_ref_db"], m["empty_frac"] = spurious(x, fs, ref, cfg["dur"])
            r[fs] = m
        report[name] = r
        lines.append(f"{name}  ({time.time() - t0:.0f} s)")
        fref = f"f {mref['f_dom']:8.1f} Hz " if cfg["kind"] != "noise" else ""
        lines.append(f"  ref {REF // 1000} kHz: peak {mref['peak']:.4e} rms<20k {mref['rms_20k']:.4e} "
                     f"{fref}t40 {mref['t40_ms']:7.1f} ms")
        for fs in RATES:
            m = r[fs]
            extra = ""
            if "err_20k" in m:
                spur = ("spur n/a" if m["spur_db"] is None else
                        f"spur {m['spur_db']:6.1f} dB (ref {m['spur_ref_db']:6.1f}, "
                        f"{100 * m['empty_frac']:.0f} % of bins)")
                extra = f"  err<20k {100 * m['err_20k']:6.3f} % (lag {m['lag_384k']:+d})  {spur}"
            freq = (f"f {m['f_dom']:8.1f} Hz ({m['cents']:+6.1f} c) " if m["cents"] is not None
                    else "")
            lines.append(
                f"  {fs // 1000:3d} kHz: peak {m['peak']:.4e} rms<20k {m['rms_20k']:.4e} "
                f"{freq}t40 {m['t40_ms']:7.1f} ms  "
                f"bands max {m['band_max_db']:5.2f} dB @ {m['band_worst_hz']:6.0f} Hz{extra}")
        if a.wav:
            peak = np.max(np.abs(ref - np.mean(ref)))
            save_wavs(out, name, sig, 0.5 / peak if peak > 0 else 1.0)
        print("\n".join(lines[-(len(RATES) + 2):]), flush=True)
    bc.write_report(out, "rate_compare", lines)
    (out / "rate_compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8",
                                           newline="\n")


if __name__ == "__main__":
    main()

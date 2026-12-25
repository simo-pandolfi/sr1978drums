# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare sr1978drums ``voices::noise::NoiseVoices`` and the hi bongo with D6
(``TonalDrumD6``) with py78drums ``NoiseVoices`` (``pe78/noise_voices.py``)
and ``TonalDrum(..., d6=True)``.

Applies to sr1978drums up to version 0.1.1: since 0.2.0 the noise source TR2
is modelled differently and the cases of the noise voices are out of tolerance.

Run from the ``py_wrapper`` folder, after ``maturin develop --release``::

    python -m tools.compare_noise [--py78drums PATH] [--pywdf PATH] [--out DIR]

Both models get the same gates and the same noise samples (``noise`` argument
of ``tick``; seeded generator). Observables: ``out`` (output on RLoad),
``v_c27`` (snare front end), ``v_b3``, ``v_env`` (bases), ``v_c26``
(maracas), ``ic3``, ``ic4`` (collector currents); observables whose reference
peak is 0 are skipped.

Cases, at 48 and 96 kHz:

* each voice alone (sd, lc, sc, mr), 20 ms gate, HB line R21 alone;
* all four voices together, with VR9 at 0, at the default position and at 1;
* retrigger: each voice hit twice, 150 ms apart;
* snare and hi bongo coupled through D6, in the order of the py78drums
  sequencer (``sequencer/wdf_rithm.py``): the noise tick gets the D6 current
  of HB of the previous sample, then ``hb_line()`` goes to the HB tick of the
  same sample. Snare alone (HB driven only through D6) and snare plus an HB
  hit 60 ms later. Extra observables: HB ``out`` and ``i_d6``;
* hi bongo with D6 and an idle snare line (``line=None``).

Tolerance: 1e-9 of the peak of the reference, as the tonal voices,
with a floor of 1e-11 V for the voltages and none for the currents. The
floor is for the voltages that a voice reaches only through the coupling with
the others (``v_c27`` with the snare idle, ``v_c26`` with the maracas idle,
peak about 2 mV): their error, about 2e-12 V and not growing with time, is
the rounding of the snare front end Newton (tolerance 1e-10, as py78drums)
driven by the TR3 base. The report also lists the largest Newton iterations of both models and the
non-converged samples of Rust.
"""

import sys

import numpy as np
import sr1978drums_py

from tools import compare_engine as ce

CIRCUIT = "noise"
SAMPLE_RATES = [48000, 96000]
DURATION_S = 0.6
GATE_START_S = 0.01
GATE_S = 0.02            # trigger length of the py78drums sequencer (HIT_S)
V_GATE = 4.85
VOICES = ["sd", "lc", "sc", "mr"]
RETRIGGER_S = 0.15
HB_DELAY_S = 0.06
TOL_REL = 1e-9
TOL_ABS_V = 1e-11        # [V] floor for the voltages
CURRENTS = {"ic3", "ic4", "i_d6"}
OBSERVABLES = ["out", "v_c27", "v_b3", "v_env", "v_c26", "ic3", "ic4"]
REF_ATTR = {"out": "_V_out", "v_c27": "_V_c27", "v_b3": "_V_b3", "v_env": "_V_env",
            "v_c26": "_V_c26", "ic3": "_Ic3", "ic4": "_Ic4"}


def gate(n, fs, starts):
    g = np.zeros(n)
    for t0 in starts:
        k0 = int(round(t0 * fs))
        g[k0:k0 + int(round(GATE_S * fs))] = V_GATE
    return g


class Case:
    """Gates of the four noise voices and of HB (None: no HB voice), VR9
    position, noise array, and whether HB is coupled to the snare."""

    def __init__(self, label, fs, gates, noise, vr9=None, hb=None, coupled=False):
        self.label, self.fs, self.gates, self.noise = label, fs, gates, noise
        self.vr9, self.hb, self.coupled = vr9, hb, coupled


def ref_iters(nv):
    return max(nv.sd.iter_max, nv._root_mr.iter_max, nv._root_b.iter_max)


def run_reference(drums, nvm, case):
    n = len(case.noise)
    obs = {k: np.empty(n) for k in OBSERVABLES}
    nv = None
    if case.gates is not None:
        nv = nvm.NoiseVoices(case.fs, vr9_pos=case.vr9)
    hb = None
    if case.hb is not None:
        hb = drums.TonalDrum(case.fs, **drums.HBONGO_PARAMS, d6=True)
        obs["hb_out"], obs["i_d6"] = np.empty(n), np.empty(n)
    for k in range(n):
        line = None
        if nv is not None:
            i_d6 = hb.voice.i_d6 if (hb is not None and case.coupled) else None
            g = [float(case.gates[v][k]) for v in VOICES]
            nv.tick(*g, noise=float(case.noise[k]), hb_i_d6=i_d6)
            for name in OBSERVABLES:
                obs[name][k] = getattr(nv, REF_ATTR[name])
            if case.coupled:
                line = nv.hb_line()
        if hb is not None:
            obs["hb_out"][k] = hb.tick(float(case.hb[k]), line=line)
            obs["i_d6"][k] = hb.voice.i_d6
    iters = max(ref_iters(nv) if nv is not None else 0,
                hb.voice.root.iter_max if hb is not None else 0)
    if nv is None:
        obs = {k: v for k, v in obs.items() if k in ("hb_out", "i_d6")}
    return obs, iters


def run_candidate(case):
    n = len(case.noise)
    nv = None
    if case.gates is not None:
        nv = sr1978drums_py.NoiseVoices(float(case.fs), case.vr9)
    if case.hb is None:
        d = nv.process_block(*(np.ascontiguousarray(case.gates[v]) for v in VOICES),
                             np.ascontiguousarray(case.noise))
        obs = {k: np.asarray(d[k]) for k in OBSERVABLES}
        return obs, nv.iter_max, nv.nonconverged
    hb = sr1978drums_py.TonalDrumD6(float(case.fs), "hb")
    obs = {k: np.empty(n) for k in OBSERVABLES + ["hb_out", "i_d6"]}
    for k in range(n):
        line = None
        if nv is not None:
            i_d6 = hb.i_d6 if case.coupled else None
            g = [float(case.gates[v][k]) for v in VOICES]
            obs["out"][k] = nv.tick(*g, float(case.noise[k]), i_d6)
            obs["v_c27"][k], obs["v_b3"][k], obs["v_env"][k] = nv.v_c27, nv.v_b3, nv.v_env
            obs["v_c26"][k], obs["ic3"][k], obs["ic4"][k] = nv.v_c26, nv.ic3, nv.ic4
            if case.coupled:
                line = nv.hb_line()
        obs["hb_out"][k] = hb.tick(float(case.hb[k]), line)
        obs["i_d6"][k] = hb.i_d6
    iters = max(nv.iter_max if nv is not None else 0, hb.iter_max)
    nonconv = (nv.nonconverged if nv is not None else 0) + hb.nonconverged
    if nv is None:
        obs = {k: v for k, v in obs.items() if k in ("hb_out", "i_d6")}
    return obs, iters, nonconv


def cases():
    out = []
    rng = np.random.default_rng(ce.NOISE_SEED)
    for fs in SAMPLE_RATES:
        tag = f"{fs // 1000} kHz"
        n = int(DURATION_S * fs)
        zero = np.zeros(n)
        hit = gate(n, fs, [GATE_START_S])
        two = gate(n, fs, [GATE_START_S, GATE_START_S + RETRIGGER_S])

        def only(v, g):
            return {w: (g if w == v else zero) for w in VOICES}

        for v in VOICES:
            out.append(Case(f"{tag} {v}", fs, only(v, hit), rng.standard_normal(n)))
        everyone = {v: hit for v in VOICES}
        for vr9, name in ((0.0, "0"), (None, "default"), (1.0, "1")):
            out.append(Case(f"{tag} all, VR9 {name}", fs, everyone, rng.standard_normal(n),
                            vr9=vr9))
        for v in VOICES:
            out.append(Case(f"{tag} {v} retrigger", fs, only(v, two), rng.standard_normal(n)))
        hb_late = gate(n, fs, [GATE_START_S + HB_DELAY_S])
        out.append(Case(f"{tag} sd -> hb (D6)", fs, only("sd", hit), rng.standard_normal(n),
                        hb=zero, coupled=True))
        out.append(Case(f"{tag} sd + hb hit (D6)", fs, only("sd", hit), rng.standard_normal(n),
                        hb=hb_late, coupled=True))
        out.append(Case(f"{tag} hb, idle line (D6)", fs, None, np.zeros(n), hb=hit))
    return out


def main():
    args = ce.parse_args(__doc__.splitlines()[0])
    py78, pywdf = ce.resolve_checkouts(args)
    drums = ce.import_pe78(py78, pywdf, "drums")
    nvm = ce.import_pe78(py78, pywdf, "noise_voices")

    results, notes, skipped = [], [], []
    worst_iters = [0, 0]
    total_nonconv = 0
    for case in cases():
        ref, it_r = run_reference(drums, nvm, case)
        cand, it_c, nonconv = run_candidate(case)
        for name, r in ref.items():
            if not np.any(r):
                skipped.append(f"{case.label}: {name}")
                continue
            tol_abs = 0.0 if name in CURRENTS else TOL_ABS_V
            results.append(ce.compare(f"{case.label}: {name}", r, cand[name], TOL_REL, tol_abs))
        worst_iters = [max(worst_iters[0], it_r), max(worst_iters[1], it_c)]
        total_nonconv += nonconv
        print(f"  {case.label}: Newton iterations py78drums {it_r}, Rust {it_c}"
              f"{', non-converged ' + str(nonconv) if nonconv else ''}", flush=True)
    notes.append(f"largest Newton iterations: py78drums {worst_iters[0]}, "
                 f"Rust {worst_iters[1]}; Rust non-converged samples: {total_nonconv}")
    if skipped:
        notes.append("skipped (reference identically 0): " + "; ".join(skipped))
    notes.append("tolerance 1e-9 of the peak, as the tonal voices; "
                 "floor 1e-11 V for the voltages, none for the currents")
    status = ce.write_report(
        CIRCUIT,
        "sr1978drums NoiseVoices and hi bongo with D6 vs py78drums",
        results, py78, pywdf, args.out, notes=notes,
    )
    return status if total_nonconv == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

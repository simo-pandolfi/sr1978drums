# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare sr1978drums ``voices::tonal`` (``TonalDrum``, ``TwinTDrum``) with
py78drums ``TonalDrum`` (``pe78/drums.py``, ``pe78/twint.py``, without D6).

Run from the ``py_wrapper`` folder, after ``maturin develop --release``::

    python -m tools.compare_tonal [--py78drums PATH] [--pywdf PATH] [--out DIR]

Every case drives one py78drums ``TonalDrum`` and the same voice in Rust
(``TonalDrum`` and ``TwinTDrum``, same gate) and compares:

* ``out``: the voltage on the pre-amp input (``TonalDrum.tick``);
* ``n3``: the gate output V_n3 minus the DC point of py78drums;
* ``iD2``: the current of D2.

Cases, at 48 and 96 kHz: the five voices with a 20 ms gate; the bass drum
with VR4 from 0 to 300 kOhm (self-oscillation above about 189.5 kOhm); the
bass drum with the gate switching voltage vm at 1.5 and 3.5 V; VR4 moved
into self-oscillation in the middle of the decay; two hits 150 ms apart.

The Newton of both models stops at 1e-12 V; the threshold shift and DC point
of the gate come from a bisection in Rust and from brentq in py78drums;
the dense solves differ in rounding. Tolerance: 1e-9 of the
peak of the reference. The report also lists the largest number of Newton
iterations of the two models and the non-converged samples of Rust.
"""

import sys

import numpy as np
import sr1978drums_py

from tools import compare_engine as ce

CIRCUIT = "tonal"
SAMPLE_RATES = [48000, 96000]
DURATION_S = 0.5
GATE_START_S = 0.01
GATE_S = 0.02            # trigger length of the py78drums sequencer (HIT_S)
V_GATE = 4.85            # any level above 0.5 V switches the M253 output on
VOICES = {"bd": "BDO_PARAMS", "cd": "CONGA_PARAMS", "hb": "HBONGO_PARAMS",
          "lb": "LBONGO_PARAMS", "cl": "CLAVES_PARAMS"}
VR4_SWEEP = [0.0, 75e3, 180e3, 200e3, 300e3]
VM_SWEEP = [1.5, 3.5]
VR4_MID = (148e3, 220e3)
RETRIGGER_S = 0.15
TOL_REL = 1e-9


def gate(n, fs, starts):
    """M253 gate: V_GATE for GATE_S from each start time (s)."""
    g = np.zeros(n)
    for t0 in starts:
        k0 = int(round(t0 * fs))
        g[k0:k0 + int(round(GATE_S * fs))] = V_GATE
    return g


class Case:
    """One comparison case: voice, sample rate, gate, VR4, vm and an optional
    VR4 change at a sample index."""

    def __init__(self, label, voice, fs, trig, vr4=None, vm=2.5, change=None):
        self.label, self.voice, self.fs, self.trig = label, voice, fs, trig
        self.vr4, self.vm, self.change = vr4, vm, change


def run_reference(drums, case):
    params = dict(getattr(drums, VOICES[case.voice]))
    if case.vr4 is not None:
        params["kick_vr4"] = case.vr4
    td = drums.TonalDrum(case.fs, **params, vm=case.vm)
    v_dc = td.voice.v_dc
    n = len(case.trig)
    out, n3, id2 = np.empty(n), np.empty(n), np.empty(n)
    for k, v in enumerate(case.trig):
        if case.change is not None and k == case.change[0]:
            td.set_decay(case.change[1])
        out[k] = td.tick(float(v))
        n3[k] = td.voice.v_out - v_dc
        id2[k] = td.voice.i_d2
    return out, n3, id2, v_dc, td.voice.root.iter_max


def run_candidate(case, v_dc_ref):
    kw = {"vr4": case.vr4, "vm": case.vm}
    td = sr1978drums_py.TonalDrum(float(case.fs), case.voice, **kw)
    tt = sr1978drums_py.TwinTDrum(float(case.fs), case.voice, **kw)
    trig = np.ascontiguousarray(case.trig)
    if case.change is None:
        out = td.process_block(trig)
        n3, _, id2 = tt.process_block(trig)
    else:
        k, vr4 = case.change
        out_a = td.process_block(trig[:k])
        n3_a, _, id2_a = tt.process_block(trig[:k])
        td.set_decay(vr4)
        tt.set_vr4(vr4)
        out = np.hstack([out_a, td.process_block(trig[k:])])
        n3_b, _, id2_b = tt.process_block(trig[k:])
        n3, id2 = np.hstack([n3_a, n3_b]), np.hstack([id2_a, id2_b])
    iters = max(td.iter_max, tt.iter_max)
    nonconv = td.nonconverged + tt.nonconverged
    return out, np.asarray(n3) - v_dc_ref, id2, iters, nonconv


def cases():
    out = []
    for fs in SAMPLE_RATES:
        tag = f"{fs // 1000} kHz"
        n = int(DURATION_S * fs)
        hit = gate(n, fs, [GATE_START_S])
        for v in VOICES:
            out.append(Case(f"{tag} {v}", v, fs, hit))
        for vr4 in VR4_SWEEP:
            out.append(Case(f"{tag} bd VR4 {vr4 / 1e3:.0f}k", "bd", fs, hit, vr4=vr4))
        for vm in VM_SWEEP:
            out.append(Case(f"{tag} bd vm {vm}", "bd", fs, hit, vm=vm))
        out.append(Case(f"{tag} bd VR4 {VR4_MID[0] / 1e3:.0f}k -> {VR4_MID[1] / 1e3:.0f}k",
                        "bd", fs, hit, vr4=VR4_MID[0], change=(n // 2, VR4_MID[1])))
        two = gate(n, fs, [GATE_START_S, GATE_START_S + RETRIGGER_S])
        for v in ("bd", "hb"):
            out.append(Case(f"{tag} {v} retrigger", v, fs, two))
    return out


def main():
    args = ce.parse_args(__doc__.splitlines()[0])
    py78, pywdf = ce.resolve_checkouts(args)
    drums = ce.import_pe78(py78, pywdf, "drums")

    results, notes = [], []
    worst_iters = [0, 0]
    total_nonconv = 0
    for case in cases():
        out_r, n3_r, id2_r, v_dc, it_r = run_reference(drums, case)
        out_c, n3_c, id2_c, it_c, nonconv = run_candidate(case, v_dc)
        for name, ref, cand in (("out", out_r, out_c), ("n3", n3_r, n3_c),
                                ("iD2", id2_r, id2_c)):
            results.append(ce.compare(f"{case.label}: {name}", ref, cand, TOL_REL))
        worst_iters = [max(worst_iters[0], it_r), max(worst_iters[1], it_c)]
        total_nonconv += nonconv
        print(f"  {case.label}: Newton iterations py78drums {it_r}, Rust {it_c}"
              f"{', non-converged ' + str(nonconv) if nonconv else ''}", flush=True)
    notes.append(f"largest Newton iterations: py78drums {worst_iters[0]}, "
                 f"Rust {worst_iters[1]}; Rust non-converged samples: {total_nonconv}")
    notes.append("tolerance 1e-9 of the peak")
    status = ce.write_report(
        CIRCUIT,
        "sr1978drums tonal voices vs py78drums TonalDrum (without D6)",
        results, py78, pywdf, args.out, notes=notes,
    )
    return status if total_nonconv == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

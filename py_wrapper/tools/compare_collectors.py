# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare sr1978drums ``voices::noise::Collectors`` with py78drums
``NoiseVoices`` section C (``_step_collectors``, ``set_vr9``).

Run from the ``py_wrapper`` folder, after ``maturin develop --release``::

    python -m tools.compare_collectors [--py78drums PATH] [--pywdf PATH] [--out DIR]

The reference drives only the collectors of a ``NoiseVoices`` instance: its
other sections are built but never ticked. For each sample rate (48 and
96 kHz) and each output (``v_out``, ``v_col3``, ``v_col4``):

* impulse of 1 mA on Ic3, then on Ic4 (0.5 s);
* voice hits: decaying envelopes of about 1 mA with noise on Ic3 and Ic4
  (1 s, fixed seed);
* VR9 sweep: the hits at each wiper position, new instances;
* VR9 change in the middle of the hits, on the same instances.

Linear circuit; the roots differ (O(N) parallel root in Rust, ``S·a`` R-type
root in py78drums), so the outputs differ by rounding only. Tolerance:
1e-12 of the peak of the reference.
"""

import sys

import numpy as np
import sr1978drums_py

from tools import compare_engine as ce

CIRCUIT = "collectors"
SAMPLE_RATES = [48000, 96000]
IMPULSE_S = 0.5
HITS_S = 1.0
SWEEP_S = 0.3
VR9_SWEEP = [0.0, 0.1, 80e3 / 220e3, 0.5, 0.9, 1.0]
VR9_MID_CHANGE = (80e3 / 220e3, 0.8)
TOL_REL = 1e-12
OUTPUTS = ["v_out", "v_col3", "v_col4"]


def run_reference(nv, ic3, ic4):
    """Drive ``nv._step_collectors`` sample by sample; returns the three
    outputs as arrays."""
    out = np.empty((3, len(ic3)))
    for k, (i3, i4) in enumerate(zip(ic3, ic4)):
        nv._step_collectors(float(i3), float(i4))
        out[0, k] = nv._V_out
        out[1, k] = nv._V_col3
        out[2, k] = nv._V_col4
    return out


def run_candidate(c, ic3, ic4):
    return np.array(c.process_block(np.ascontiguousarray(ic3), np.ascontiguousarray(ic4)))


def hits(n, fs):
    ic3 = ce.decaying_noise(n, fs, 1e-3, 0.05, seed=ce.NOISE_SEED)
    ic4 = ce.decaying_noise(n, fs, 0.8e-3, 0.3, start=0.02, seed=ce.NOISE_SEED + 1)
    return ic3, ic4


def add(results, label, ref, cand):
    for j, name in enumerate(OUTPUTS):
        results.append(ce.compare(f"{label}: {name}", ref[j], cand[j], TOL_REL))


def main():
    args = ce.parse_args(__doc__.splitlines()[0])
    py78, pywdf = ce.resolve_checkouts(args)
    noise_voices = ce.import_pe78(py78, pywdf, "noise_voices")
    NoiseVoices = noise_voices.NoiseVoices

    results = []
    for fs in SAMPLE_RATES:
        tag = f"{fs // 1000} kHz"

        n = int(IMPULSE_S * fs)
        for which in ("ic3", "ic4"):
            ic3 = ce.impulse(n, 1e-3) if which == "ic3" else np.zeros(n)
            ic4 = ce.impulse(n, 1e-3) if which == "ic4" else np.zeros(n)
            ref = run_reference(NoiseVoices(fs), ic3, ic4)
            cand = run_candidate(sr1978drums_py.Collectors(float(fs)), ic3, ic4)
            add(results, f"{tag} impulse {which}", ref, cand)

        n = int(HITS_S * fs)
        ic3, ic4 = hits(n, fs)
        ref = run_reference(NoiseVoices(fs), ic3, ic4)
        cand = run_candidate(sr1978drums_py.Collectors(float(fs)), ic3, ic4)
        add(results, f"{tag} hits", ref, cand)

        n = int(SWEEP_S * fs)
        ic3, ic4 = hits(n, fs)
        for pos in VR9_SWEEP:
            ref = run_reference(NoiseVoices(fs, vr9_pos=pos), ic3, ic4)
            cand = run_candidate(sr1978drums_py.Collectors(float(fs), pos), ic3, ic4)
            add(results, f"{tag} VR9 {pos:.3f}", ref, cand)

        n = int(HITS_S * fs)
        ic3, ic4 = hits(n, fs)
        pos0, pos1 = VR9_MID_CHANGE
        nv = NoiseVoices(fs, vr9_pos=pos0)
        c = sr1978drums_py.Collectors(float(fs), pos0)
        half = n // 2
        ref_a = run_reference(nv, ic3[:half], ic4[:half])
        cand_a = run_candidate(c, ic3[:half], ic4[:half])
        nv.set_vr9(pos1)
        c.set_vr9(pos1)
        ref_b = run_reference(nv, ic3[half:], ic4[half:])
        cand_b = run_candidate(c, ic3[half:], ic4[half:])
        add(results, f"{tag} VR9 {pos0:.3f} -> {pos1:.3f} mid-run",
            np.hstack([ref_a, ref_b]), np.hstack([cand_a, cand_b]))

    return ce.write_report(
        CIRCUIT,
        "sr1978drums Collectors vs py78drums NoiseVoices section C",
        results,
        py78,
        pywdf,
        args.out,
        notes=["roots differ by design: rounding only"],
    )


if __name__ == "__main__":
    sys.exit(main())

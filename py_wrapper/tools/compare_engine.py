# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Comparison engine shared by the ``compare_<circuit>`` scripts.

The scripts compare a py78drums circuit (``pe78/``, running on pywdf-ref) with
the same sr1978drums circuit, driven through the ``sr1978drums_py`` bindings.
Nothing of the DSP is re-implemented here: this module only loads py78drums,
builds the test signals, computes the error metrics and writes the report.

Reference
    ``--py78drums PATH`` chooses the py78drums checkout (default: the
    ``PY78DRUMS`` environment variable, then ``py78drums`` next to the
    sr1978drums repository). ``--pywdf PATH`` chooses the pywdf checkout, the
    folder that contains the ``pywdf`` package (default: ``PYWDF_ROOT``, then
    ``pywdf-ref`` next to sr1978drums); it is passed to pe78 through
    ``PYWDF_ROOT``, the rule py78drums uses for its own tests and tools.

Report
    ``results/<circuit>/report.txt`` under ``py_wrapper`` (``--out``
    overrides it): header (date, command, commits of py78drums, pywdf,
    sr1978drums and the srwdf source of ``Cargo.lock``), one row per
    comparison and a summary row. Tolerances are relative to the peak of the
    reference, with an optional absolute floor (``tol_abs``, column
    ``abs tol``). The exit status is 0 if every comparison is within its
    tolerance, 1 otherwise.
"""

import argparse
import datetime
import importlib
import math
import os
import pathlib
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

PY_WRAPPER_DIR = pathlib.Path(__file__).resolve().parent.parent
SR1978DRUMS_DIR = PY_WRAPPER_DIR.parent
DEFAULT_PY78DRUMS = SR1978DRUMS_DIR.parent / "py78drums"
DEFAULT_PYWDF = SR1978DRUMS_DIR.parent / "pywdf-ref"

# Seed of the noise in the test signals (fixed, so that runs are reproducible).
NOISE_SEED = 0


# ── Command line and reference loading ──────────────────────────────────────

def parse_args(description):
    """Common options of the comparison scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--py78drums",
        type=pathlib.Path,
        default=None,
        help="py78drums checkout (default: $PY78DRUMS, then ../py78drums next to sr1978drums)",
    )
    parser.add_argument(
        "--pywdf",
        type=pathlib.Path,
        default=None,
        help="pywdf checkout with the pywdf package (default: $PYWDF_ROOT, "
        "then ../pywdf-ref next to sr1978drums)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="report directory (default: py_wrapper/results/<circuit>)",
    )
    return parser.parse_args()


def resolve_checkouts(args):
    """``(py78drums, pywdf)`` directories from the options, the environment
    or the defaults; exits if one is not a checkout of the expected kind."""
    py78 = args.py78drums
    if py78 is None:
        env = os.environ.get("PY78DRUMS")
        py78 = pathlib.Path(env) if env else DEFAULT_PY78DRUMS
    py78 = py78.resolve()
    if not (py78 / "pe78" / "__init__.py").is_file():
        sys.exit(f"not a py78drums checkout: {py78}")
    pywdf = args.pywdf
    if pywdf is None:
        env = os.environ.get("PYWDF_ROOT")
        pywdf = pathlib.Path(env) if env else DEFAULT_PYWDF
    pywdf = pywdf.resolve()
    if not (pywdf / "pywdf" / "core" / "wdf.py").is_file():
        sys.exit(f"not a pywdf checkout: {pywdf}")
    return py78, pywdf


def import_pe78(py78, pywdf, module):
    """Import ``pe78.<module>`` from the py78drums checkout, on the pywdf of
    ``pywdf`` (set through ``PYWDF_ROOT`` before pe78 is imported)."""
    os.environ["PYWDF_ROOT"] = str(pywdf)
    sys.path.insert(0, str(py78))
    return importlib.import_module(f"pe78.{module}")


def git_describe(directory):
    """``<short commit> [<branch or tag>] [(local changes)]`` of a checkout."""
    def run(*args):
        return subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True, text=True, check=False,
        ).stdout.strip()

    commit = run("rev-parse", "--short", "HEAD")
    if not commit:
        return "unknown (not a git checkout)"
    ref = run("describe", "--tags", "--exact-match") or run("rev-parse", "--abbrev-ref", "HEAD")
    # Content changes to tracked files; line-ending differences alone (e.g. a
    # CRLF checkout on Windows) are not reported.
    changed = subprocess.run(
        ["git", "-C", str(directory), "diff", "--ignore-cr-at-eol", "--quiet", "HEAD"],
        capture_output=True, check=False,
    ).returncode != 0
    dirty = " (local changes)" if changed else ""
    return f"{commit} [{ref}]{dirty}"


def srwdf_source():
    """Source of srwdf recorded in the sr1978drums ``Cargo.lock`` (git URL,
    tag and commit), or ``unknown``."""
    lock = SR1978DRUMS_DIR / "Cargo.lock"
    if not lock.is_file():
        return "unknown (no Cargo.lock)"
    lines = lock.read_text(encoding="utf-8").splitlines()
    for k, line in enumerate(lines):
        if line.strip() == 'name = "srwdf"':
            for follow in lines[k + 1:k + 4]:
                if follow.startswith("source = "):
                    return follow.split("=", 1)[1].strip().strip('"')
    return "unknown (srwdf not in Cargo.lock)"


# ── Signals ─────────────────────────────────────────────────────────────────

def impulse(n, amp=1.0):
    """Kronecker delta of length ``n``."""
    x = np.zeros(n)
    if n:
        x[0] = amp
    return x


def decaying_noise(n, fs, amp, tau, start=0.0, depth=0.5, seed=NOISE_SEED):
    """``amp·exp(−(t − start)/tau)·(1 + depth·u)`` from ``start`` (s), zero
    before; ``u`` uniform in [−1, 1) with a fixed seed. A collector current
    of a voice hit: envelope plus noise."""
    t = np.arange(n) / fs - start
    env = np.where(t >= 0.0, amp * np.exp(-np.maximum(t, 0.0) / tau), 0.0)
    u = np.random.default_rng(seed).uniform(-1.0, 1.0, n)
    return env * (1.0 + depth * u)


# ── Comparison and report ───────────────────────────────────────────────────

@dataclass
class Comparison:
    name: str
    max_abs: float
    rms: float
    peak: float
    tol_rel: float
    tol_abs: float = 0.0

    @property
    def rel(self):
        return self.max_abs / self.peak if self.peak > 0.0 else math.inf

    @property
    def passed(self):
        return self.peak > 0.0 and self.max_abs <= max(self.tol_rel * self.peak, self.tol_abs)


def compare(name, reference, candidate, tol_rel, tol_abs=0.0):
    """Error metrics of ``candidate`` (sr1978drums) against ``reference``
    (py78drums). The comparison passes if the largest absolute error is
    within ``max(tol_rel·peak, tol_abs)``: ``tol_rel`` is relative to the
    peak of the reference, ``tol_abs`` (in the unit of the signal, default 0)
    is a floor for signals with a small peak, whose error is set by the
    rounding of larger signals of the same circuit."""
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if reference.shape != candidate.shape:
        raise ValueError(f"{name}: shapes differ, {reference.shape} vs {candidate.shape}")
    err = candidate - reference
    max_abs = float(np.max(np.abs(err))) if err.size else 0.0
    rms = float(math.sqrt(np.mean(err * err))) if err.size else 0.0
    peak = float(np.max(np.abs(reference))) if reference.size else 0.0
    return Comparison(name, max_abs, rms, peak, tol_rel, tol_abs)


def write_report(circuit, title, comparisons, py78, pywdf, out_dir, notes=()):
    """Print and write the report; return the exit status (0 = all passed)."""
    out_dir = (out_dir or PY_WRAPPER_DIR / "results" / circuit).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    py78_commit = git_describe(py78)
    pywdf_commit = git_describe(pywdf)
    lines = [
        f"# {title}",
        "",
        f"date:        {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"command:     {' '.join([pathlib.Path(sys.executable).name, *sys.argv])}",
        f"py78drums:   {py78} @ {py78_commit}",
        f"pywdf:       {pywdf} @ {pywdf_commit}",
        f"sr1978drums: {SR1978DRUMS_DIR} @ {git_describe(SR1978DRUMS_DIR)}",
        f"srwdf:       {srwdf_source()}",
        "",
        f"{'comparison':<46} {'max abs':>10} {'RMS':>10} {'peak':>10} {'rel':>10} {'tol':>8} {'abs tol':>8}  result",
    ]
    for c in comparisons:
        lines.append(
            f"{c.name:<46} {c.max_abs:>10.2e} {c.rms:>10.2e} {c.peak:>10.3g} {c.rel:>10.2e} "
            f"{c.tol_rel:>8.0e} {(f'{c.tol_abs:.0e}' if c.tol_abs else '-'):>8}  "
            f"{'ok' if c.passed else 'FAIL'}"
        )
    worst = max(comparisons, key=lambda c: c.rel)
    all_passed = all(c.passed for c in comparisons)
    lines += [
        *([""] + [f"note: {n}" for n in notes] if notes else []),
        "",
        f"summary: {circuit} | {'passed' if all_passed else 'FAILED'} | worst rel {worst.rel:.1e} "
        f"({worst.name}) | py78drums {py78_commit.split()[0]}, pywdf {pywdf_commit.split()[0]} | "
        f"{len(comparisons)} comparisons",
    ]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    report = out_dir / "report.txt"
    report.write_text(text, encoding="utf-8", newline="\n")
    print(f"report: {report}")
    return 0 if all_passed else 1

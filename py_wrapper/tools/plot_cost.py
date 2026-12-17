# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plots of the cost per sample written by the ``bench_cost`` example.

Run from the ``py_wrapper`` folder (no compiled module needed)::

    python -m tools.plot_cost [../bench/cost.csv] [--labels base,F1,...] [--cpu TEXT] [--out DIR] [--show]

One figure per sample rate (``cost_<fs>.png``): a row per family (tonal
voices, noise voices, machine), three columns: mean cost per sample (ns),
worst sample (ns, with the time of one sample as a dashed line), worst block
of 256 samples (% of the time of the block). Within each scenario one bar per
label (``base``, then one per optimisation), in the order of the CSV, so that
each step is compared with the ones before. When a label was measured
more than once, the last measurement is used. Times are comparable only on
the same machine: with more than one CPU in the file, choose one with
``--cpu``. A text table of the same values is written to ``cost.txt``.
"""

import argparse
import csv
import pathlib
import sys

import matplotlib

from tools import compare_engine as ce

FAMILIES = [("tonal", "Tonal voices"), ("noise", "Noise voices (NoiseVoices)"), ("machine", "Machine")]


def load(path, labels, cpu):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if cpu:
        rows = [r for r in rows if cpu in r["cpu"]]
    cpus = sorted({r["cpu"] for r in rows})
    if len(cpus) > 1:
        sys.exit("more than one CPU in the file, choose one with --cpu:\n  " + "\n  ".join(cpus))
    order = []
    for r in rows:
        if r["label"] not in order:
            order.append(r["label"])
    if labels:
        order = [lab for lab in labels if lab in order]
    last = {}
    for r in rows:
        if r["label"] in order:
            last[(r["label"], r["fs"], r["family"], r["scenario"])] = r
    return order, last, cpus[0] if cpus else "?"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="?", type=pathlib.Path,
                        default=ce.SR1978DRUMS_DIR / "bench" / "cost.csv")
    parser.add_argument("--labels", default="", help="comma-separated labels, in order (default: all)")
    parser.add_argument("--cpu", default="", help="keep the rows whose CPU contains this text")
    parser.add_argument("--out", type=pathlib.Path, default=None,
                        help="output folder (default: py_wrapper/results/bench)")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels, last, cpu = load(args.csv, [s for s in args.labels.split(",") if s], args.cpu)
    if not labels:
        sys.exit(f"{args.csv}: no data")
    out = (args.out or ce.PY_WRAPPER_DIR / "results" / "bench").resolve()
    out.mkdir(parents=True, exist_ok=True)
    rates = sorted({k[1] for k in last}, key=float)
    text = [f"# cost per sample - {args.csv.name} - CPU {cpu}", f"labels: {', '.join(labels)}", ""]
    colours = plt.get_cmap("tab10")

    for fs in rates:
        fig, axes = plt.subplots(len(FAMILIES), 3, figsize=(20, 4.5 * len(FAMILIES)), constrained_layout=True)
        fig.suptitle(f"sr1978drums cost per sample at {float(fs) / 1e3:g} kHz - {cpu}", fontsize=13)
        budget = 1e9 / float(fs)
        text += [f"## {float(fs):g} Hz (one sample {budget:.0f} ns)", "",
                 f"{'family':<8} {'scenario':<14} {'label':<12} {'mean ns':>9} {'p99.9 ns':>9} {'worst ns':>9} {'block %':>8}"]
        for row, (family, title) in enumerate(FAMILIES):
            scen = []
            for (lab, f, fam, sc) in last:
                if f == fs and fam == family and sc not in scen:
                    scen.append(sc)
            x = np.arange(len(scen))
            width = 0.8 / len(labels)
            for col, (key, ylabel) in enumerate([("mean_ns", "mean (ns)"), ("worst_ns", "worst sample (ns)"),
                                                 ("block_worst_pct", "worst 256-sample block (% of its time)")]):
                ax = axes[row, col]
                for i, lab in enumerate(labels):
                    vals = [float(last[(lab, fs, family, sc)][key]) if (lab, fs, family, sc) in last else np.nan
                            for sc in scen]
                    ax.bar(x - 0.4 + width * (i + 0.5), vals, width, label=lab, color=colours(i % 10))
                if key == "worst_ns":
                    ax.axhline(budget, color="k", ls="--", lw=0.8, label="one sample")
                ax.set_xticks(x, scen, rotation=30, ha="right", fontsize=8)
                ax.set_ylabel(ylabel)
                ax.set_title(title, fontsize=10)
                ax.grid(axis="y", alpha=0.4)
                ax.legend(fontsize=7)
            for sc in scen:
                for lab in labels:
                    r = last.get((lab, fs, family, sc))
                    if r:
                        text.append(f"{family:<8} {sc:<14} {lab:<12} {float(r['mean_ns']):>9.0f} "
                                    f"{float(r['p999_ns']):>9.0f} {float(r['worst_ns']):>9.0f} "
                                    f"{float(r['block_worst_pct']):>7.1f}%")
        text.append("")
        name = f"cost_{int(float(fs))}.png"
        fig.savefig(out / name, dpi=110, bbox_inches="tight")
        text.append(f"plot: {name}")
        text.append("")

    report = out / "cost.txt"
    report.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(text))
    print(f"report: {report}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

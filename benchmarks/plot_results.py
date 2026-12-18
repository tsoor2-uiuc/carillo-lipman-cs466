"""Turn the benchmark CSV into the report's figures and tables.

    python benchmarks/plot_results.py                # reads results/benchmarks.csv

Writes PNGs to results/figures/ and Markdown tables to results/summary.md.
Means and standard deviations only cover configurations where every replicate
finished, so a point is never an average over just the easy inputs.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("low", "medium", "high")
ALGORITHMS = ("naive", "carrillo_lipman")
NAMES = {"naive": "Naive DP", "carrillo_lipman": "Carrillo-Lipman"}
ALGORITHM_STYLE = {"naive": ("#f47230", "s"), "carrillo_lipman": ("#257de0", "o")}
GROUP_STYLE = {"low": ("#257de0", "o"), "medium": ("#f47230", "s"), "high": ("#00b894", "^")}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.which": "major", "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            for field in ("k", "n", "replicate"):
                row[field] = int(row[field])
            for field in ("runtime_s", "peak_mb", "cells_processed", "total_cells", "score"):
                row[field] = float(row[field]) if row[field] else None
            rows.append(row)
    return rows


def by_config(rows: list[dict], dataset: str) -> dict[tuple, list[dict]]:
    """(group, algorithm, k, n) -> its rows."""
    configs = defaultdict(list)
    for row in rows:
        if row["dataset"] == dataset:
            configs[row["group"], row["algorithm"], row["k"], row["n"]].append(row)
    return configs


def complete(rows: list[dict] | None) -> bool:
    return bool(rows) and all(row["status"] == "OK" for row in rows)


def outcome(rows: list[dict]) -> str:
    """OK, or the failure that stopped this configuration."""
    statuses = {row["status"] for row in rows}
    for status in ("TIMEOUT", "OOM", "SKIPPED"):
        if status in statuses:
            return status
    return "OK"


def mean_std(values: list[float]) -> tuple[float, float]:
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def pruned(row: dict) -> float:
    """Percentage of the full lattice that was never expanded."""
    return 100 * (1 - row["cells_processed"] / row["total_cells"])


# --------------------------------------------------------------- figures


def grid_figure(configs, field: str, ylabel: str, title: str, path: Path) -> None:
    """One panel per k, pooled over divergence; shading is the min-max range."""
    ks = sorted({key[2] for key in configs})
    ns = sorted({key[3] for key in configs})
    fig, axes = plt.subplots(1, len(ks), figsize=(11, 3.5), sharey=True, sharex=True)
    for ax, k in zip(axes, ks):
        for algorithm in ALGORITHMS:
            color, marker = ALGORITHM_STYLE[algorithm]
            xs, ys, lows, highs = [], [], [], []
            for n in ns:
                groups = [configs.get((g, algorithm, k, n)) for g in GROUPS]
                if algorithm == "naive" and field == "cells_processed":
                    values = [(n + 1) ** k]  # always the whole lattice, finished or not
                elif all(complete(rows) for rows in groups):
                    values = [row[field] for rows in groups for row in rows]
                else:
                    continue
                xs.append(n)
                ys.append(mean(values))
                lows.append(min(values))
                highs.append(max(values))
            ax.fill_between(xs, lows, highs, color=color, alpha=0.15, linewidth=0)
            ax.plot(xs, ys, color=color, marker=marker, markersize=6, linewidth=2)
        ax.set_title(f"k = {k}", fontsize=10, color=INK)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns, [str(n) for n in ns], fontsize=8)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlabel("Sequence length n")
    axes[0].set_ylabel(ylabel)
    handles = [
        Line2D([], [], color=ALGORITHM_STYLE[a][0], marker=ALGORITHM_STYLE[a][1],
               linewidth=2, label=NAMES[a]) for a in ALGORITHMS
    ]
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.legend(handles=handles, loc="upper right", ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def divergence_figure(configs, path: Path) -> None:
    """Cells expanded as a share of the lattice, by divergence level."""
    ks = sorted({key[2] for key in configs})
    ns = sorted({key[3] for key in configs})
    fig, axes = plt.subplots(1, len(ks), figsize=(11, 3.5), sharey=True, sharex=True)
    for ax, k in zip(axes, ks):
        for group in GROUPS:
            color, marker = GROUP_STYLE[group]
            points = [
                (n, mean(100 - pruned(row) for row in configs[group, "carrillo_lipman", k, n]))
                for n in ns if complete(configs.get((group, "carrillo_lipman", k, n)))
            ]
            ax.plot(*zip(*points), color=color, marker=marker, markersize=6, linewidth=2)
        ax.set_title(f"k = {k}", fontsize=10, color=INK)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns, [str(n) for n in ns], fontsize=8)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlabel("Sequence length n")
    axes[0].set_ylabel("Lattice cells expanded (%)")
    handles = [
        Line2D([], [], color=GROUP_STYLE[g][0], marker=GROUP_STYLE[g][1], linewidth=2,
               label=f"{g.capitalize()} divergence") for g in GROUPS
    ]
    fig.suptitle("Lattice cells Carrillo-Lipman expands",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.legend(handles=handles, loc="upper right", ncols=3)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- tables


def seconds(rows: list[dict]) -> str:
    if not complete(rows):
        ok = sum(row["status"] == "OK" for row in rows)
        name = outcome(rows)
        return f"{name} ({ok}/{len(rows)} finished)" if ok else name
    average, spread = mean_std([row["runtime_s"] for row in rows])
    return f"{average:.3g} ± {spread:.2g}"


def agreement(rows: list[dict]) -> tuple[int, int]:
    """(matching scores, inputs both algorithms finished)."""
    scores = defaultdict(dict)
    for row in rows:
        if row["status"] == "OK":
            key = (row["dataset"], row["group"], row["k"], row["n"], row["replicate"])
            scores[key][row["algorithm"]] = row["score"]
    both = [pair for pair in scores.values() if len(pair) == 2]
    return sum(abs(p["naive"] - p["carrillo_lipman"]) < 1e-9 for p in both), len(both)


def summary(rows: list[dict]) -> str:
    limits = sorted({(row["timeout_s"], row["memory_gb"]) for row in rows})
    matched, compared = agreement(rows)
    lines = ["# Benchmark summary", ""]
    lines += [f"Limits per alignment: {t} s, {m} GB" for t, m in limits]
    lines += ["", f"Scores equal on {matched} of {compared} runs finished by both algorithms.", ""]

    configs = by_config(rows, "synthetic")
    lines += [
        "## Synthetic", "",
        "Runtime in seconds, mean ± standard deviation over replicates. Speedup is the",
        "ratio of mean runtimes.", "",
        "| Divergence | k | n | Naive (s) | Carrillo-Lipman (s) | Speedup | CL cells | Pruned (%) | Naive MB | CL MB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group in GROUPS:
        for k, n in sorted({key[2:] for key in configs if key[0] == group}):
            naive = configs.get((group, "naive", k, n), [])
            cl = configs.get((group, "carrillo_lipman", k, n), [])
            cells = share = naive_mb = cl_mb = speedup = "-"
            if complete(cl):
                cells = f"{mean(row['cells_processed'] for row in cl):,.0f}"
                share = f"{mean(map(pruned, cl)):.4f}"
                cl_mb = f"{mean(row['peak_mb'] for row in cl):.0f}"
            if complete(naive):
                naive_mb = f"{mean(row['peak_mb'] for row in naive):.0f}"
            if complete(cl) and complete(naive):
                ratio = mean(r["runtime_s"] for r in naive) / mean(r["runtime_s"] for r in cl)
                speedup = f"{ratio:.3g}x"
            lines.append(
                f"| {group} | {k} | {n} | {seconds(naive) if naive else '-'} | "
                f"{seconds(cl) if cl else '-'} | {speedup} | {cells} | {share} | {naive_mb} | {cl_mb} |")

    configs = by_config(rows, "homstrad")
    lines += [
        "", "## HOMSTRAD", "", "Repeated timings of the same input.", "",
        "| Family | k | Longest | Naive (s) | Carrillo-Lipman (s) | CL cells | Pruned (%) | SP score |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for family, k, n in sorted({(key[0], *key[2:]) for key in configs}):
        naive = configs.get((family, "naive", k, n), [])
        cl = configs.get((family, "carrillo_lipman", k, n), [])
        tail = "- | - | -"
        if complete(cl):
            tail = f"{cl[0]['cells_processed']:,.0f} | {pruned(cl[0]):.5f} | {cl[0]['score']:g}"
        lines.append(f"| {family} | {k} | {n} | {seconds(naive) if naive else '-'} | "
                     f"{seconds(cl) if cl else '-'} | {tail} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "results" / "benchmarks.csv")
    args = parser.parse_args()
    rows = load(args.csv)
    figures = args.csv.parent / "figures"
    figures.mkdir(exist_ok=True)
    configs = by_config(rows, "synthetic")
    grid_figure(configs, "runtime_s", "Runtime (s)",
                "Runtime by sequence count and length", figures / "runtime.png")
    grid_figure(configs, "cells_processed", "Cells processed",
                "Cells processed by sequence count and length", figures / "cells.png")
    divergence_figure(configs, figures / "divergence.png")
    (args.csv.parent / "summary.md").write_text(summary(rows))


if __name__ == "__main__":
    main()

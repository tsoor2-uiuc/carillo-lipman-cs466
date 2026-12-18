"""Benchmark naive k-dimensional DP against Carrillo-Lipman.

Every alignment runs in its own process with a wall-clock timeout and a memory
cap. When a run fails (TIMEOUT or OOM), the rest of that configuration and every
configuration with both k and n at least as large are recorded as SKIPPED for
that algorithm and divergence level.

Rows are appended to the CSV as they finish, so an interrupted run can be
restarted with the same command and picks up where it stopped.

    python benchmarks/run_benchmarks.py                       # full grid
    python benchmarks/run_benchmarks.py --timeout 120 --memory-gb 3 --jobs 2
    python benchmarks/run_benchmarks.py --dataset homstrad --repeats 3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "data" / "synthetic"
HOMSTRAD = ROOT / "data" / "homstrad"
BLOSUM62 = ROOT / "data" / "matrices" / "BLOSUM62"

DIVERGENCES = ("low", "medium", "high")
ALGORITHMS = ("carrillo_lipman", "naive")
DNA_SCORES = {"match": 1, "mismatch": -1, "gap": -2}
PROTEIN_GAP = -4
POLL_SECONDS = 0.02

FIELDS = [
    "dataset", "group", "algorithm", "k", "n", "replicate", "status",
    "runtime_s", "peak_mb", "cells_processed", "total_cells", "score",
    "lower_bound", "upper_bound", "timeout_s", "memory_gb",
]
KEY = ("dataset", "group", "algorithm", "k", "n", "replicate")


# ---------------------------------------------------------------- one run


def run_worker(algorithm: str, dataset: str, path: str) -> None:
    """Align one FASTA file and print the measurements as JSON."""
    from msa.alignment import check_alignment, sp_score
    from msa.carrillo_lipman import carrillo_lipman_msa
    from msa.fasta import read_fasta
    from msa.naive_msa import naive_msa
    from msa.scoring import load_matrix, make_scores, simple_matrix

    seqs = [seq for _, seq in read_fasta(path)]
    if dataset == "homstrad":
        scores = make_scores(load_matrix(BLOSUM62), gap=PROTEIN_GAP)
    else:
        matrix = simple_matrix("ACGT", DNA_SCORES["match"], DNA_SCORES["mismatch"])
        scores = make_scores(matrix, gap=DNA_SCORES["gap"])

    total_cells = math.prod(len(seq) + 1 for seq in seqs)
    result = {"total_cells": total_cells}

    # Only the alignment itself is timed, not imports or file reading.
    start = time.perf_counter()
    if algorithm == "naive":
        score, rows = naive_msa(seqs, scores)
        result["runtime_s"] = time.perf_counter() - start
        result["cells_processed"] = total_cells
    else:
        score, rows, stats = carrillo_lipman_msa(seqs, scores, return_stats=True)
        result["runtime_s"] = time.perf_counter() - start
        result["cells_processed"] = stats.cells_processed
        result["lower_bound"] = stats.heuristic_score
        result["upper_bound"] = stats.pairwise_upper_bound

    check_alignment(rows, seqs)
    if abs(sp_score(rows, scores) - score) > 1e-9:
        raise ValueError("reported score does not match the alignment")
    result["score"] = float(score)
    print(json.dumps(result))


def peak_mb_of(process: psutil.Process) -> float:
    """Highest resident memory seen so far, where the OS records it."""
    info = process.memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20


def run_limited(command: list[str], timeout: float, memory_gb: float) -> dict:
    """Run ``command`` and stop it if it goes over the time or memory limit."""
    limit_mb = memory_gb * 1024
    peak = 0.0
    status = None
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        start = time.perf_counter()
        child = subprocess.Popen(command, stdout=out, stderr=err, text=True)
        try:
            watched = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    peak = max(peak, peak_mb_of(watched))
                except psutil.Error:
                    pass
                if peak > limit_mb:
                    status = "OOM"
                elif time.perf_counter() - start > timeout:
                    status = "TIMEOUT"
                if status:
                    break
                time.sleep(POLL_SECONDS)
        except psutil.NoSuchProcess:
            pass
        finally:
            if child.poll() is None and (status or sys.exc_info()[0]):
                child.kill()
            child.wait()

        out.seek(0)
        err.seek(0)
        result = {"peak_mb": peak}
        if status:
            return {**result, "status": status}
        errors = err.read()
        if child.returncode == 0:
            return {**result, "status": "OK", **json.loads(out.read())}
        # -9 means the operating system killed it, normally for memory.
        if "MemoryError" in errors or child.returncode == -9:
            return {**result, "status": "OOM"}
        raise RuntimeError(f"{' '.join(command)} failed:\n{errors}")


def benchmark_file(algorithm, dataset, path, timeout, memory_gb) -> dict:
    command = [sys.executable, __file__, "--worker", algorithm, dataset, str(path)]
    return run_limited(command, timeout, memory_gb)


# ---------------------------------------------------------------- the grid


def is_cut_off(k: int, n: int, failed: list[tuple[int, int]]) -> bool:
    """True if some failed configuration is no harder than (k, n)."""
    return any(k >= fk and n >= fn for fk, fn in failed)


class ResultFile:
    """CSV that several threads can append to and that remembers old rows."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.done: dict[tuple[str, ...], str] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            with path.open(newline="") as f:
                for row in csv.DictReader(f):
                    self.done[tuple(row[c] for c in KEY)] = row["status"]
        else:
            with path.open("w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()

    def status(self, row: dict) -> str | None:
        return self.done.get(tuple(str(row[c]) for c in KEY))

    def add(self, row: dict) -> None:
        with self.lock:
            with self.path.open("a", newline="") as f:
                csv.DictWriter(f, FIELDS).writerow(row)
            self.done[tuple(str(row[c]) for c in KEY)] = row["status"]
            print(
                f"{row['group']:>7} {row['algorithm']:<15} k={row['k']} n={row['n']:<3} "
                f"r{row['replicate']} {row['status']:<7} {row.get('runtime_s', '')}",
                flush=True,
            )


def run_synthetic_group(group, algorithm, args, results: ResultFile) -> None:
    """All configurations of one algorithm at one divergence level, easiest first."""
    configs: dict[tuple[int, int], list[tuple[int, Path]]] = {}
    for path in (SYNTHETIC / group).glob("*.fasta"):
        k, n, r = map(int, re.fullmatch(r"k(\d+)_n(\d+)_r(\d+)", path.stem).groups())
        if k in args.k and n in args.n and r < args.replicates:
            configs.setdefault((k, n), []).append((r, path))

    failed: list[tuple[int, int]] = []
    for k, n in sorted(configs):
        for replicate, path in sorted(configs[k, n]):
            row = {
                "dataset": "synthetic", "group": group, "algorithm": algorithm,
                "k": k, "n": n, "replicate": replicate,
                "timeout_s": args.timeout, "memory_gb": args.memory_gb,
            }
            status = results.status(row)
            if status is None:
                if is_cut_off(k, n, failed):
                    row["status"] = "SKIPPED"
                else:
                    row.update(benchmark_file(
                        algorithm, "synthetic", path, args.timeout, args.memory_gb))
                results.add(row)
                status = row["status"]
            if status in ("TIMEOUT", "OOM"):
                failed.append((k, n))


def run_homstrad(algorithm, args, results: ResultFile) -> None:
    """Every protein family, timed ``--repeats`` times because there is one input each."""
    from msa.fasta import read_fasta

    for path in sorted(HOMSTRAD.glob("*.faa")):
        seqs = [seq for _, seq in read_fasta(path)]
        failed = False
        for repeat in range(args.repeats):
            row = {
                "dataset": "homstrad", "group": path.stem, "algorithm": algorithm,
                "k": len(seqs), "n": max(map(len, seqs)), "replicate": repeat,
                "timeout_s": args.timeout, "memory_gb": args.memory_gb,
            }
            status = results.status(row)
            if status is None:
                if failed:
                    row["status"] = "SKIPPED"
                else:
                    row.update(benchmark_file(
                        algorithm, "homstrad", path, args.timeout, args.memory_gb))
                results.add(row)
                status = row["status"]
            failed = failed or status in ("TIMEOUT", "OOM")


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        run_worker(*sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("all", "synthetic", "homstrad"), default="all")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    parser.add_argument("--divergence", nargs="+", choices=DIVERGENCES, default=DIVERGENCES)
    parser.add_argument("--k", nargs="+", type=int, default=[2, 3, 4, 5, 6])
    parser.add_argument("--n", nargs="+", type=int, default=[10, 20, 30, 50, 100, 200])
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3, help="timings per HOMSTRAD family")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per alignment")
    parser.add_argument("--memory-gb", type=float, default=16)
    parser.add_argument("--jobs", type=int, default=1, help="alignments to run at once")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmarks.csv")
    args = parser.parse_args()

    results = ResultFile(args.output)
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = []
        for algorithm in args.algorithms:
            if args.dataset != "synthetic":
                futures.append(pool.submit(run_homstrad, algorithm, args, results))
            if args.dataset != "homstrad":
                for group in args.divergence:
                    futures.append(
                        pool.submit(run_synthetic_group, group, algorithm, args, results))
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()

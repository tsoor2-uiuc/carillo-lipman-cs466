import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "run_benchmarks", ROOT / "benchmarks" / "run_benchmarks.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_cutoff_needs_both_k_and_n_at_least_as_large():
    failed = [(4, 50)]
    assert bench.is_cut_off(4, 50, failed)
    assert bench.is_cut_off(5, 100, failed)
    assert not bench.is_cut_off(5, 30, failed)
    assert not bench.is_cut_off(3, 200, failed)


def test_slow_process_is_a_timeout():
    result = bench.run_limited([sys.executable, "-c", "import time; time.sleep(30)"], 0.5, 1)
    assert result["status"] == "TIMEOUT"


def test_big_process_is_oom():
    code = "import time; x = bytearray(b'1') * (300 * 2**20); time.sleep(30)"
    result = bench.run_limited([sys.executable, "-c", code], 20, 0.1)
    assert result["status"] == "OOM"


def test_crash_is_reported_not_recorded():
    with pytest.raises(RuntimeError, match="boom"):
        bench.run_limited([sys.executable, "-c", "raise ValueError('boom')"], 20, 1)


def test_both_algorithms_agree_on_a_real_file():
    path = ROOT / "data" / "synthetic" / "low" / "k3_n10_r0.fasta"
    naive = bench.benchmark_file("naive", "synthetic", path, 60, 2)
    pruned = bench.benchmark_file("carrillo_lipman", "synthetic", path, 60, 2)
    assert naive["status"] == pruned["status"] == "OK"
    assert naive["score"] == pruned["score"]
    assert naive["cells_processed"] == 11**3
    assert pruned["cells_processed"] < naive["cells_processed"]


def test_failure_skips_harder_configs_and_resume_adds_nothing(tmp_path, monkeypatch):
    calls = []

    def fake(algorithm, dataset, path, timeout, memory_gb):
        calls.append(path.stem)
        return {"status": "TIMEOUT" if path.stem.startswith("k3_n20") else "OK"}

    monkeypatch.setattr(bench, "benchmark_file", fake)
    args = Namespace(k=[3, 4], n=[10, 20], replicates=2, timeout=1, memory_gb=1)
    output = tmp_path / "out.csv"
    bench.run_synthetic_group("low", "naive", args, bench.ResultFile(output))
    assert calls == ["k3_n10_r0", "k3_n10_r1", "k3_n20_r0", "k4_n10_r0", "k4_n10_r1"]
    before = output.read_text()
    assert before.count("SKIPPED") == 3
    bench.run_synthetic_group("low", "naive", args, bench.ResultFile(output))
    assert output.read_text() == before

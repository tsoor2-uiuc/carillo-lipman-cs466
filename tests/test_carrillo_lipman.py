import random
from pathlib import Path

import pytest

from msa.alignment import check_alignment, sp_score
from msa.carrillo_lipman import (
    CLStats,
    carrillo_lipman_msa,
    in_carrillo_lipman_bound,
)
from msa.naive_msa import naive_msa
from msa.pairwise import all_pairwise_dp
from msa.scoring import GAP, load_matrix, make_scores, simple_matrix

SCORES = make_scores(simple_matrix("ACGTU", match=1, mismatch=-1), gap=-2)
BLOSUM62 = make_scores(
    load_matrix(Path(__file__).parents[1] / "data" / "matrices" / "BLOSUM62"), gap=-4
)
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"


def solve_cl(seqs, score_table=SCORES):
    """Run carrillo_lipman_msa and verify alignment validity and score bounds."""
    score, rows, stats = carrillo_lipman_msa(seqs, score_table, return_stats=True)
    check_alignment(rows, seqs)
    assert sp_score(rows, score_table) == score
    assert isinstance(stats, CLStats)
    assert stats.heuristic_score <= score + 1e-9
    assert score <= stats.pairwise_upper_bound + 1e-9
    return score, rows, stats


def mutate_sequence(seq: str, alphabet: str, rng: random.Random, rate: float) -> str:
    """Create a synthetic homolog via point substitutions, insertions, and deletions."""
    out: list[str] = []
    for ch in seq:
        r = rng.random()
        if r < rate * 0.6:
            out.append(rng.choice([c for c in alphabet if c != ch]))
        elif r < rate * 0.8:
            continue
        elif r < rate:
            out.append(ch)
            out.append(rng.choice(alphabet))
        else:
            out.append(ch)
    return "".join(out)


# --- hand-worked examples & edge cases ------------------------------------


def test_hand_worked_dna():
    assert solve_cl(["ACGT", "AGT"])[:2] == (1, ["ACGT", "A-GT"])

    nw_scores = make_scores(simple_matrix("ACGTU", match=1, mismatch=-1), gap=-1)
    assert solve_cl(["GATTACA", "GCATGCU"], nw_scores)[0] == 0

    assert solve_cl(["AC", "AC", "A"])[:2] == (0, ["AC", "AC", "A-"])

    score, rows, _ = solve_cl(["ACG", "AG", "CG"])
    assert score == -2
    assert rows in (["ACG", "A-G", "C-G"], ["ACG", "-AG", "-CG"])


def test_hand_worked_protein():
    assert solve_cl(["WHE", "WE"], BLOSUM62)[:2] == (12, ["WHE", "W-E"])
    assert solve_cl(["WAC", "WC", "WAC"], BLOSUM62)[:2] == (56, ["WAC", "W-C", "WAC"])

    score, _, _ = solve_cl(["WXB", "WZ"], BLOSUM62)
    naive_score, _ = naive_msa(["WXB", "WZ"], BLOSUM62)
    assert score == naive_score


def test_edge_cases():
    assert solve_cl(["ACGT"])[:2] == (0, ["ACGT"])
    assert solve_cl(["ACGT"] * 3)[:2] == (12, ["ACGT"] * 3)
    assert solve_cl(["", "", ""])[:2] == (0, ["", "", ""])
    assert solve_cl(["ACG", ""])[:2] == (-6, ["ACG", "---"])
    assert solve_cl(["ACG", "", "AG"])[0] == naive_msa(["ACG", "", "AG"], SCORES)[0]

    with pytest.raises(ValueError):
        carrillo_lipman_msa([], SCORES)

    with pytest.raises(KeyError):
        carrillo_lipman_msa(["ACGN", "ACG"], SCORES)

    bad_scores = dict(SCORES)
    bad_scores[GAP, GAP] = -1
    with pytest.raises(ValueError, match="GAP"):
        carrillo_lipman_msa(["AC", "AC"], bad_scores)


# --- bound correctness ----------------------------------------------------


def test_optimal_path_passes_bound_and_far_cells_pruned():
    seqs = ["ACGTACGTACGT", "ACGTACGTACGT", "ACGTACGTACGT"]
    score, rows, stats = solve_cl(seqs, SCORES)
    fwd, bwd = all_pairwise_dp(seqs, SCORES)

    # Every prefix along the optimal alignment must pass the Carrillo-Lipman bound.
    pos = [0] * len(seqs)
    assert in_carrillo_lipman_bound(tuple(pos), fwd, bwd, stats.heuristic_score)
    for col in zip(*rows):
        for r, ch in enumerate(col):
            if ch != GAP:
                pos[r] += 1
        assert in_carrillo_lipman_bound(tuple(pos), fwd, bwd, stats.heuristic_score)

    # Extreme off-diagonal corner must be pruned for identical sequences.
    assert not in_carrillo_lipman_bound((len(seqs[0]), 0, 0), fwd, bwd, stats.heuristic_score)
    assert score == 36


# --- exact match against naive_msa ----------------------------------------


@pytest.mark.parametrize(
    "alphabet, score_table",
    [("ACGT", SCORES), (AMINO_ACIDS, BLOSUM62)],
    ids=["dna", "protein"],
)
@pytest.mark.parametrize(
    "k, max_len, trials",
    [
        (2, 50, 10),
        (3, 12, 10),
        (4, 6, 8),
    ],
)
def test_matches_naive_msa_random(k, max_len, trials, alphabet, score_table):
    rng = random.Random(4660 + k * 100 + max_len)
    for _ in range(trials):
        seqs = [
            "".join(rng.choices(alphabet, k=rng.randint(0, max_len)))
            for _ in range(k)
        ]
        cl_score, _, _ = solve_cl(seqs, score_table)
        naive_score, _ = naive_msa(seqs, score_table)
        assert cl_score == naive_score, seqs


def test_beats_suboptimal_center_star():
    """Verify the pruned k-D search improves upon suboptimal center-star bounds."""
    rng = random.Random(8888)
    improved_cases = 0
    for _ in range(40):
        seqs = ["".join(rng.choices("ACGT", k=rng.randint(6, 10))) for _ in range(3)]
        cl_score, _, stats = solve_cl(seqs, SCORES)
        naive_score, _ = naive_msa(seqs, SCORES)
        assert cl_score == naive_score
        if cl_score > stats.heuristic_score + 1e-9:
            improved_cases += 1
    assert improved_cases > 0


@pytest.mark.parametrize("k, length, rate", [(3, 25, 0.15), (4, 10, 0.15)])
def test_matches_naive_msa_homologs(k, length, rate):
    rng = random.Random(777 + k)
    root = "".join(rng.choices("ACGT", k=length))
    seqs = [mutate_sequence(root, "ACGT", rng, rate=rate) for _ in range(k)]

    cl_score, _, stats = solve_cl(seqs, SCORES)
    naive_score, _ = naive_msa(seqs, SCORES)
    assert cl_score == naive_score
    assert stats.cells_processed < stats.total_cells


# --- larger k <= 4, n <= 50 pruning checks --------------------------------


@pytest.mark.parametrize("k, length, rate", [(3, 50, 0.10), (4, 50, 0.10), (5, 40, 0.08)])
def test_pruning_on_longer_homologs(k, length, rate):
    rng = random.Random(999 + k)
    root = "".join(rng.choices("ACGT", k=length))
    seqs = [mutate_sequence(root, "ACGT", rng, rate=rate) for _ in range(k)]

    score, _, stats = solve_cl(seqs, SCORES)
    assert stats.pruning_ratio > 0.99
    assert score >= stats.heuristic_score


# --- repository datasets (ROSE & HOMSTRAD) --------------------------------

from msa.fasta import read_fasta

DATA_DIR = Path(__file__).parents[1] / "data"


@pytest.mark.parametrize("divergence", ["low", "medium", "high"])
def test_rose_synthetic_matches_naive(divergence):
    synth_dir = DATA_DIR / "synthetic" / divergence
    for fname in ("k2_n10_r0.fasta", "k3_n10_r0.fasta", "k4_n10_r0.fasta"):
        path = synth_dir / fname
        if not path.exists():
            continue
        seqs = [seq for _, seq in read_fasta(path)]
        cl_score, _, _ = solve_cl(seqs, SCORES)
        naive_score, _ = naive_msa(seqs, SCORES)
        assert cl_score == naive_score, f"mismatch on {path}"


@pytest.mark.parametrize("divergence", ["low", "medium", "high"])
def test_rose_synthetic_n100_runs_cleanly(divergence):
    path = DATA_DIR / "synthetic" / divergence / "k2_n100_r0.fasta"
    if not path.exists():
        pytest.skip(f"{path} not present")
    seqs = [seq for _, seq in read_fasta(path)]
    cl_score, _, _ = solve_cl(seqs, SCORES)
    naive_score, _ = naive_msa(seqs, SCORES)
    assert cl_score == naive_score


@pytest.mark.parametrize("filename", ["squash.faa", "WW.faa", "ChtBD.faa"])
def test_homstrad_protein_subsets_match_naive(filename):
    path = DATA_DIR / "homstrad" / filename
    seqs = [seq for _, seq in read_fasta(path)]

    # Exact check against naive_msa on first 2 full sequences
    cl_score, _, _ = solve_cl(seqs[:2], BLOSUM62)
    naive_score, _ = naive_msa(seqs[:2], BLOSUM62)
    assert cl_score == naive_score

    # Exact check on 3-sequence prefix (keeps naive_msa fast in pytest)
    if len(seqs) >= 3:
        prefix3 = [s[:12] for s in seqs[:3]]
        cl_score3, _, _ = solve_cl(prefix3, BLOSUM62)
        naive_score3, _ = naive_msa(prefix3, BLOSUM62)
        assert cl_score3 == naive_score3
import random
from pathlib import Path

import numpy as np
import pytest

from msa.alignment import check_alignment, sp_score
from msa.naive_msa import naive_msa
from msa.pairwise import all_pairwise_dp, backward_dp, forward_dp, pairwise_traceback
from msa.scoring import load_matrix, make_scores, simple_matrix

SCORES = make_scores(simple_matrix("ACGTU", match=1, mismatch=-1), gap=-2)
BLOSUM62 = make_scores(
    load_matrix(Path(__file__).parents[1] / "data" / "matrices" / "BLOSUM62"), gap=-4
)
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"


def test_pairwise_hand_worked():
    fwd = forward_dp("ACGT", "AGT", SCORES)
    bwd = backward_dp("ACGT", "AGT", SCORES)
    assert fwd[4, 3] == 1
    assert bwd[0, 0] == 1
    assert pairwise_traceback("ACGT", "AGT", SCORES, fwd) == ("ACGT", "A-GT")


@pytest.mark.parametrize(
    "seq_a, seq_b, expected_score",
    [
        ("", "", 0),
        ("ACG", "", -6),
        ("", "GT", -4),
        ("ACGT", "ACGT", 4),
    ],
)
def test_pairwise_edge_cases(seq_a, seq_b, expected_score):
    fwd = forward_dp(seq_a, seq_b, SCORES)
    bwd = backward_dp(seq_a, seq_b, SCORES)
    assert fwd[len(seq_a), len(seq_b)] == expected_score
    assert bwd[0, 0] == expected_score

    aligned_a, aligned_b = pairwise_traceback(seq_a, seq_b, SCORES, fwd)
    check_alignment([aligned_a, aligned_b], [seq_a, seq_b])
    assert sp_score([aligned_a, aligned_b], SCORES) == expected_score


@pytest.mark.parametrize(
    "alphabet, score_table",
    [("ACGT", SCORES), (AMINO_ACIDS, BLOSUM62)],
    ids=["dna", "protein"],
)
def test_forward_backward_and_traceback_match_naive(alphabet, score_table):
    rng = random.Random(101)
    for _ in range(20):
        a = "".join(rng.choices(alphabet, k=rng.randint(0, 20)))
        b = "".join(rng.choices(alphabet, k=rng.randint(0, 20)))
        fwd = forward_dp(a, b, score_table)
        bwd = backward_dp(a, b, score_table)

        opt = fwd[len(a), len(b)]
        naive_opt, _ = naive_msa([a, b], score_table)

        assert np.isclose(opt, naive_opt)
        assert np.isclose(opt, bwd[0, 0])
        assert np.all(fwd + bwd <= opt + 1e-9)

        aligned_a, aligned_b = pairwise_traceback(a, b, score_table, fwd)
        check_alignment([aligned_a, aligned_b], [a, b])
        assert np.isclose(sp_score([aligned_a, aligned_b], score_table), opt)


def test_asymmetric_and_float_scores():
    base = {
        ("A", "A"): 1.5,
        ("A", "C"): -0.25,
        ("C", "A"): -1.25,
        ("C", "C"): 2.0,
    }
    scores = make_scores(base, gap=-1.5)
    a, b = "ACCAA", "CAACA"
    fwd = forward_dp(a, b, scores)
    bwd = backward_dp(a, b, scores)
    naive_opt, _ = naive_msa([a, b], scores)

    assert np.isclose(fwd[len(a), len(b)], naive_opt)
    assert np.isclose(bwd[0, 0], naive_opt)
    assert np.all(fwd + bwd <= naive_opt + 1e-9)


def test_all_pairwise_dp_keys_and_shapes():
    seqs = ["ACG", "AGGT", "A"]
    fwd, bwd = all_pairwise_dp(seqs, SCORES)
    assert set(fwd.keys()) == {(0, 1), (0, 2), (1, 2)}
    assert set(bwd.keys()) == {(0, 1), (0, 2), (1, 2)}
    for (p, q), table in fwd.items():
        assert table.shape == (len(seqs[p]) + 1, len(seqs[q]) + 1)
        assert bwd[p, q].shape == table.shape


def test_pairwise_unknown_char_raises():
    with pytest.raises(KeyError):
        forward_dp("ACGN", "ACG", SCORES)
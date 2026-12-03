import random

import pytest

from msa.alignment import check_alignment, sp_score
from msa.center_star import center_star_msa
from msa.naive_msa import naive_msa
from msa.pairwise import all_pairwise_dp
from msa.scoring import make_scores, simple_matrix

SCORES = make_scores(simple_matrix("ACGT", match=1, mismatch=-1), gap=-2)


def test_center_star_edge_cases():
    assert center_star_msa(["ACGT"], SCORES) == (0.0, ["ACGT"])
    assert center_star_msa(["", "", ""], SCORES) == (0.0, ["", "", ""])
    assert center_star_msa(["ACGT"] * 3, SCORES) == (12.0, ["ACGT"] * 3)

    score, rows = center_star_msa(["ACG", "", "AG"], SCORES)
    check_alignment(rows, ["ACG", "", "AG"])
    assert sp_score(rows, SCORES) == score

    with pytest.raises(ValueError):
        center_star_msa([], SCORES)


def test_center_star_all_centers_never_worse_than_single():
    rng = random.Random(303)
    for _ in range(15):
        seqs = ["".join(rng.choices("ACGT", k=rng.randint(4, 15))) for _ in range(4)]
        fwd, _ = all_pairwise_dp(seqs, SCORES)

        score_all, rows_all = center_star_msa(seqs, SCORES, forward_tables=fwd, try_all_centers=True)
        score_one, rows_one = center_star_msa(seqs, SCORES, forward_tables=fwd, try_all_centers=False)

        check_alignment(rows_all, seqs)
        check_alignment(rows_one, seqs)
        assert sp_score(rows_all, SCORES) == score_all
        assert sp_score(rows_one, SCORES) == score_one
        assert score_all >= score_one - 1e-9


def test_center_star_is_valid_lower_bound_on_opt():
    rng = random.Random(404)
    for _ in range(15):
        seqs = ["".join(rng.choices("ACGT", k=rng.randint(1, 8))) for _ in range(3)]
        cs_score, cs_rows = center_star_msa(seqs, SCORES)
        opt_score, _ = naive_msa(seqs, SCORES)

        check_alignment(cs_rows, seqs)
        assert sp_score(cs_rows, SCORES) == cs_score
        assert cs_score <= opt_score + 1e-9
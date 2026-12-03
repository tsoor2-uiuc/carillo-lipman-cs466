import pytest

from msa.alignment import check_alignment, sp_score
from msa.scoring import make_scores, simple_matrix

SCORES = make_scores(simple_matrix("ACGT", match=1, mismatch=-1), gap=-2)


def test_sp_score_by_hand():
    rows = ["AC-", "A-G", "ACG"]
    # col 1: A,A,A -> 1+1+1 = 3
    # col 2: C,-,C -> -2+1-2 = -3
    # col 3: -,G,G -> -2-2+1 = -3
    assert sp_score(rows, SCORES) == -3


def test_sp_score_empty_alignment():
    assert sp_score(["", ""], SCORES) == 0


def test_check_alignment_accepts_valid():
    check_alignment(["AC-", "A-G"], ["AC", "AG"])


@pytest.mark.parametrize(
    "rows, seqs, message",
    [
        (["AC"], ["AC", "AG"], "rows for"),
        (["AC-", "AG"], ["AC", "AG"], "different lengths"),
        (["A-C", "A-G"], ["AC", "AG"], "all gaps"),
        (["AC", "AT"], ["AC", "AG"], "does not match"),
    ],
)
def test_check_alignment_rejects_invalid(rows, seqs, message):
    with pytest.raises(ValueError, match=message):
        check_alignment(rows, seqs)

import random
from itertools import product

import pytest

from msa.alignment import check_alignment, sp_score
from msa.naive_msa import naive_msa
from msa.scoring import GAP, make_scores, simple_matrix

# match +1, mismatch -1, gap -2, gap/gap 0
SCORES = make_scores(simple_matrix("ACGTU", match=1, mismatch=-1), gap=-2)


def solve(seqs, scores=SCORES):
    """Run naive_msa and check the result is a valid alignment with that score."""
    score, rows = naive_msa(seqs, scores)
    check_alignment(rows, seqs)
    assert sp_score(rows, scores) == score
    return score, rows


def all_alignments(seqs):
    """Every alignment of ``seqs``, built column by column from the front.

    Written independently of dp_grid so it can serve as a brute-force oracle.
    """
    if not any(seqs):
        yield [""] * len(seqs)
        return
    for move in product((0, 1), repeat=len(seqs)):
        if not any(move) or any(step and not seq for step, seq in zip(move, seqs)):
            continue
        column = [seq[0] if step else GAP for seq, step in zip(seqs, move)]
        rest = [seq[1:] if step else seq for seq, step in zip(seqs, move)]
        for tail in all_alignments(rest):
            yield [c + t for c, t in zip(column, tail)]


def brute_force_score(seqs, scores=SCORES):
    return max(sp_score(rows, scores) for rows in all_alignments(seqs))


# --- hand-worked examples -------------------------------------------------


def test_hand_k2():
    # ACGT / A-GT:  A/A +1,  C/- -2,  G/G +1,  T/T +1  = 1
    # Next best, e.g. ACGT / AG-T: +1 -1 -2 +1 = -1, ACGT / -AGT: -2 -1 +1 +1 = -1
    assert solve(["ACGT", "AGT"]) == (1, ["ACGT", "A-GT"])


def test_hand_k2_needleman_wunsch_textbook():
    # Classic Needleman-Wunsch example (match +1, mismatch -1, gap -1): optimum 0
    scores = make_scores(simple_matrix("ACGTU", match=1, mismatch=-1), gap=-1)
    score, _ = solve(["GATTACA", "GCATGCU"], scores)
    assert score == 0


def test_hand_k3_simple():
    # AC / AC / A-:
    #   col 1  A,A,A:  1 + 1 + 1   =  3
    #   col 2  C,C,-:  1 - 2 - 2   = -3      total 0
    # Putting the third A under the Cs instead (AC / AC / -A) gives
    #   A,A,-: 1-2-2 = -3 and C,C,A: 1-1-1 = -1, total -4.
    assert solve(["AC", "AC", "A"]) == (0, ["AC", "AC", "A-"])


def test_hand_k3_with_tie():
    # Three-column alignments (row 1 is always ACG):
    #   ACG / A-G / C-G:  A,A,C=-1   C,-,-=-4   G,G,G=3   -> -2
    #   ACG / -AG / -CG:  A,-,-=-4   C,A,C=-1   G,G,G=3   -> -2
    #   ACG / A-G / -CG:  A,A,-=-3   C,-,C=-3   G,G,G=3   -> -3
    #   the other six placements score -6 or lower,
    # and longer alignments only add more gap pairs. Two optima tie at -2.
    score, rows = solve(["ACG", "AG", "CG"])
    assert score == -2 == brute_force_score(["ACG", "AG", "CG"])
    assert rows in (["ACG", "A-G", "C-G"], ["ACG", "-AG", "-CG"])


# --- edge cases -----------------------------------------------------------


def test_single_sequence():
    assert solve(["ACGT"]) == (0, ["ACGT"])


def test_identical_sequences_align_without_gaps():
    # 3 pairs * 4 matching columns
    assert solve(["ACGT"] * 3) == (12, ["ACGT"] * 3)


def test_all_empty():
    assert solve(["", "", ""]) == (0, ["", "", ""])


def test_one_empty():
    # every column pairs a letter with a gap: 3 columns * -2
    assert solve(["ACG", ""]) == (-6, ["ACG", "---"])


def test_no_sequences():
    with pytest.raises(ValueError):
        naive_msa([], SCORES)


# --- brute force on random small inputs ------------------------------------


@pytest.mark.parametrize("k, max_len", [(2, 5), (3, 3)])
def test_matches_brute_force(k, max_len):
    rng = random.Random(466 + k)
    for _ in range(25):
        seqs = ["".join(rng.choices("ACGT", k=rng.randint(0, max_len))) for _ in range(k)]
        score, _ = solve(seqs)
        assert score == brute_force_score(seqs), seqs

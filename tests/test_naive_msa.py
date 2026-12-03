import random
from itertools import product
from pathlib import Path

import pytest

from msa.alignment import check_alignment, sp_score
from msa.naive_msa import naive_msa
from msa.scoring import GAP, load_matrix, make_scores, simple_matrix

# DNA: match +1, mismatch -1, gap -2, gap/gap 0
SCORES = make_scores(simple_matrix("ACGTU", match=1, mismatch=-1), gap=-2)

# Protein: BLOSUM62, gap -4, gap/gap 0
BLOSUM62 = make_scores(
    load_matrix(Path(__file__).parents[1] / "data" / "matrices" / "BLOSUM62"), gap=-4
)
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"


def solve(seqs, score_table=SCORES):
    """Run naive_msa and check the result is a valid alignment with that score."""
    score, rows = naive_msa(seqs, score_table)
    check_alignment(rows, seqs)
    assert sp_score(rows, score_table) == score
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


def brute_force_score(seqs, score_table=SCORES):
    return max(sp_score(rows, score_table) for rows in all_alignments(seqs))


# --- hand-worked examples -------------------------------------------------


def test_hand_k2():
    # ACGT / A-GT:  A/A +1,  C/- -2,  G/G +1,  T/T +1  = 1
    # Next best, e.g. ACGT / AG-T: +1 -1 -2 +1 = -1, ACGT / -AGT: -2 -1 +1 +1 = -1
    assert solve(["ACGT", "AGT"]) == (1, ["ACGT", "A-GT"])


def test_hand_k2_needleman_wunsch_textbook():
    # Classic Needleman-Wunsch example (match +1, mismatch -1, gap -1): optimum 0
    score_table = make_scores(simple_matrix("ACGTU", match=1, mismatch=-1), gap=-1)
    score, _ = solve(["GATTACA", "GCATGCU"], score_table)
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


# --- protein (BLOSUM62, gap -4) -------------------------------------------


def test_protein_hand_k2():
    # WHE / W-E:  W/W 11,  H/- -4,  E/E 5  = 12
    # WHE / WE-:  W/W 11,  H/E 0,   E/- -4 = 7
    # WHE / -WE:  W/- -4,  H/W -2,  E/E 5  = -1
    assert solve(["WHE", "WE"], BLOSUM62) == (12, ["WHE", "W-E"])


def test_protein_hand_k3():
    # WAC / W-C / WAC:
    #   col 1  W,W,W:  11 + 11 + 11 = 33
    #   col 2  A,-,A:  -4 +  4 + -4 = -4
    #   col 3  C,C,C:   9 +  9 +  9 = 27     total 56
    # Gapping after C instead (WAC / WC- / WAC):
    #   W,W,W = 33,  A,C,A: 0+4+0 = 4,  C,-,C: -4+9-4 = 1   total 38
    seqs = ["WAC", "WC", "WAC"]
    assert solve(seqs, BLOSUM62) == (56, ["WAC", "W-C", "WAC"])
    assert brute_force_score(seqs, BLOSUM62) == 56


def test_protein_ambiguity_codes():
    # X (unknown residue) and B/Z are in BLOSUM62, so they must not raise.
    seqs = ["WXB", "WZ"]
    score, _ = solve(seqs, BLOSUM62)
    assert score == brute_force_score(seqs, BLOSUM62)


def test_unknown_character_raises():
    with pytest.raises(KeyError):
        naive_msa(["ACGN", "ACG"], SCORES)


# --- brute force on random small inputs ------------------------------------


@pytest.mark.parametrize(
    "alphabet, score_table",
    [("ACGT", SCORES), (AMINO_ACIDS, BLOSUM62)],
    ids=["dna", "protein"],
)
@pytest.mark.parametrize("k, max_len", [(2, 5), (3, 3)])
def test_matches_brute_force(k, max_len, alphabet, score_table):
    rng = random.Random(466 + k)
    for _ in range(25):
        seqs = ["".join(rng.choices(alphabet, k=rng.randint(0, max_len))) for _ in range(k)]
        score, _ = solve(seqs, score_table)
        assert score == brute_force_score(seqs, score_table), seqs

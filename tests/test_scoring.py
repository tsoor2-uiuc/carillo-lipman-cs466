from pathlib import Path

import pytest

from msa.scoring import GAP, column_score, load_matrix, make_scores, simple_matrix


def test_simple_matrix():
    matrix = simple_matrix("AC", match=2, mismatch=-1)
    assert matrix == {("A", "A"): 2, ("A", "C"): -1, ("C", "A"): -1, ("C", "C"): 2}


def test_make_scores_adds_gap_entries_without_mutating_input():
    matrix = simple_matrix("AC", match=1, mismatch=-1)
    score_table = make_scores(matrix, gap=-2)
    assert score_table["A", GAP] == score_table[GAP, "A"] == -2
    assert score_table["C", GAP] == score_table[GAP, "C"] == -2
    assert score_table[GAP, GAP] == 0
    assert score_table["A", "C"] == -1
    assert (GAP, GAP) not in matrix


def test_column_score_sums_all_pairs():
    score_table = make_scores(simple_matrix("AC", match=1, mismatch=-1), gap=-2)
    # pairs: (A,A)=1, (A,C)=-1, (A,-)=-2, (A,C)=-1, (A,-)=-2, (C,-)=-2
    assert column_score(("A", "A", "C", GAP), score_table) == -7
    # pairs: (A,-)=-2, (A,-)=-2, (-,-)=0
    assert column_score("A--", score_table) == -4
    assert column_score("A", score_table) == 0


def test_load_matrix_ncbi_format(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text(
        "# a comment\n"
        "   A  R\n"
        "A  4 -1\n"
        "R -1  5\n"
    )
    assert load_matrix(path) == {("A", "A"): 4, ("A", "R"): -1, ("R", "A"): -1, ("R", "R"): 5}


def test_load_matrix_rejects_short_row(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("  A R\nA 4\n")
    with pytest.raises(ValueError):
        load_matrix(path)


def test_load_blosum62():
    blosum62 = load_matrix(Path(__file__).parents[1] / "data" / "matrices" / "BLOSUM62")
    letters = "ARNDCQEGHILKMFPSTWYVBZX*"
    assert set(blosum62) == {(a, b) for a in letters for b in letters}
    assert all(blosum62[a, b] == blosum62[b, a] for a, b in blosum62)
    assert blosum62["A", "A"] == 4
    assert blosum62["W", "W"] == 11
    assert blosum62["C", "C"] == 9
    assert blosum62["W", "N"] == -4
    assert blosum62["X", "*"] == -4

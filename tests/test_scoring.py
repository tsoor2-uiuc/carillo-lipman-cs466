import pytest

from msa.scoring import GAP, column_score, load_matrix, make_scores, simple_matrix


def test_simple_matrix():
    matrix = simple_matrix("AC", match=2, mismatch=-1)
    assert matrix == {("A", "A"): 2, ("A", "C"): -1, ("C", "A"): -1, ("C", "C"): 2}


def test_make_scores_adds_gap_entries_without_mutating_input():
    matrix = simple_matrix("AC", match=1, mismatch=-1)
    scores = make_scores(matrix, gap=-2)
    assert scores["A", GAP] == scores[GAP, "A"] == -2
    assert scores["C", GAP] == scores[GAP, "C"] == -2
    assert scores[GAP, GAP] == 0
    assert scores["A", "C"] == -1
    assert (GAP, GAP) not in matrix


def test_column_score_sums_all_pairs():
    scores = make_scores(simple_matrix("AC", match=1, mismatch=-1), gap=-2)
    # pairs: (A,A)=1, (A,C)=-1, (A,-)=-2, (A,C)=-1, (A,-)=-2, (C,-)=-2
    assert column_score(("A", "A", "C", GAP), scores) == -7
    # pairs: (A,-)=-2, (A,-)=-2, (-,-)=0
    assert column_score("A--", scores) == -4
    assert column_score("A", scores) == 0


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

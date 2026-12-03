"""Substitution matrices, gap scoring and column scores.

All scoring goes through one ``scores`` dict that maps a pair of characters
to a score, with the gap entries already filled in by ``make_scores``:

    scores[a, b]      substitution score for letters a and b
    scores[a, GAP]    gap penalty (and scores[GAP, a])
    scores[GAP, GAP]  0

Scores are similarities (goal is to maximize)
"""

from itertools import combinations
from pathlib import Path

GAP = "-"

Scores = dict[tuple[str, str], float]


def simple_matrix(alphabet: str, match: float, mismatch: float) -> Scores:
    """Build a match/mismatch substitution matrix over ``alphabet``."""
    return {(a, b): match if a == b else mismatch for a in alphabet for b in alphabet}


def load_matrix(path: str | Path) -> Scores:
    """Load a substitution matrix in NCBI format (e.g. BLOSUM62).

    Lines starting with ``#`` are comments. The first remaining line lists the
    column letters; each following line is a row letter and its scores.
    """
    lines = [
        line.split()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    columns, rows = lines[0], lines[1:]

    matrix = {}
    for row in rows:
        letter, values = row[0], row[1:]
        if len(values) != len(columns):
            raise ValueError(f"row {letter!r} has {len(values)} scores, expected {len(columns)}")
        for column, value in zip(columns, values):
            matrix[letter, column] = int(value)
    return matrix


def make_scores(matrix: Scores, gap: float) -> Scores:
    """Return a copy of ``matrix`` with gap entries added.

    Every letter in the matrix gets a score of ``gap`` when matched with ``GAP``,
    ``GAP`` matched with ``GAP`` scores 0 (induced alignment).
    """
    scores = dict(matrix)
    letters = {letter for pair in matrix for letter in pair}
    for letter in letters:
        scores[letter, GAP] = gap
        scores[GAP, letter] = gap
    scores[GAP, GAP] = 0
    return scores


def column_score(column: tuple[str, ...] | str, scores: Scores) -> float:
    """Sum-of-pairs score of one alignment column."""
    return sum(scores[a, b] for a, b in combinations(column, 2))

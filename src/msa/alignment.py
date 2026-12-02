"""Scoring and checking finished alignments.

An alignment is a ``list[str]`` of equal-length gapped rows, one per input
sequence and in the same order.
"""

from msa.scoring import GAP, Scores, column_score


def sp_score(rows: list[str], scores: Scores) -> float:
    """Sum-of-pairs score of a finished alignment."""
    return sum(column_score(column, scores) for column in zip(*rows))


def check_alignment(rows: list[str], seqs: list[str]) -> None:
    """Raise ``ValueError`` if ``rows`` is not a valid alignment of ``seqs``.

    Checks that there is one row per sequence, rows have equal length, no
    column is all gaps, and each row with its gaps removed is its sequence.
    """
    if len(rows) != len(seqs):
        raise ValueError(f"{len(rows)} rows for {len(seqs)} sequences")
    if len({len(row) for row in rows}) > 1:
        raise ValueError("rows have different lengths")
    for i, column in enumerate(zip(*rows)):
        if all(c == GAP for c in column):
            raise ValueError(f"column {i} is all gaps")
    for i, (row, seq) in enumerate(zip(rows, seqs)):
        if row.replace(GAP, "") != seq:
            raise ValueError(f"row {i} does not match its sequence")

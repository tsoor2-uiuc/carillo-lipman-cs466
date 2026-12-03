"""Helpers for dynamic programming over the k-dimensional alignment grid.
"""

from collections.abc import Mapping
from itertools import product

from msa.scoring import GAP

Cell = tuple[int, ...]
Move = tuple[int, ...]


def possible_moves(k: int) -> list[Move]:
    """All 2^k - 1 steps: each coordinate advances by 0 or 1, not all 0."""
    return [move for move in product((0, 1), repeat=k) if any(move)]


def get_alignment_column(seqs: list[str], cell: Cell, move: Move) -> tuple[str, ...]:
    """The column added by stepping into ``cell`` with ``move``.

    The step comes from ``cell - move``, so sequence j contributes the letter
    at index ``cell[j] - 1`` if it advanced and a gap otherwise.
    """
    return tuple(
        seq[i - 1] if step else GAP
        for seq, i, step in zip(seqs, cell, move)
    )


def backtrace(seqs: list[str], moves: list[Move], choices: Mapping) -> list[str]:
    """Rebuild the alignment rows from the end cell back to the origin.

    ``choices[cell]`` is the index in ``moves`` of the step used to reach
    ``cell``.
    """
    cell = tuple(len(seq) for seq in seqs)
    columns = []
    while any(cell):
        move = moves[choices[cell]]
        columns.append(get_alignment_column(seqs, cell, move))
        cell = tuple(i - step for i, step in zip(cell, move))
    columns.reverse()
    return ["".join(column[j] for column in columns) for j in range(len(seqs))]

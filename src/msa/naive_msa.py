"""Naive k-dimensional dynamic programming for sum-of-pairs MSA.

Fills every cell of the grid, so it takes O(2^k * prod(n_i + 1)) time and
O(prod(n_i + 1)) memory. This is the exact baseline that Carrillo-Lipman is
checked against.
"""

import numpy as np

from msa.dp_grid import backtrace, get_alignment_column, possible_moves
from msa.scoring import Scores, column_score


def naive_msa(seqs: list[str], score_table: Scores) -> tuple[float, list[str]]:
    """Optimal sum-of-pairs alignment of ``seqs``.

    Returns ``(score, rows)``. Ties are broken by the first move seen in
    ``possible_moves(k)`` order.
    """
    if not seqs:
        raise ValueError("need at least one sequence")

    k = len(seqs)
    shape = tuple(len(seq) + 1 for seq in seqs)
    moves = possible_moves(k)

    best = np.full(shape, -np.inf)
    choices = np.full(shape, -1, dtype=np.int64)
    best[(0,) * k] = 0

    # iterate in cell - move order
    for cell in np.ndindex(shape):
        for index, move in enumerate(moves):
            prev = tuple(i - step for i, step in zip(cell, move))
            if min(prev) < 0:
                continue
            column = get_alignment_column(seqs, cell, move)
            candidate = best[prev] + column_score(column, score_table)
            if candidate > best[cell]:
                best[cell] = candidate
                choices[cell] = index

    end = tuple(len(seq) for seq in seqs)
    return best[end].item(), backtrace(seqs, moves, choices)

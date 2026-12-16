"""Exact Sum-of-Pairs MSA using Carrillo-Lipman bounds and sparse A* search.

Because ``score_table`` stores similarities (goal: maximize) with
``score_table[GAP, GAP] == 0``, every pairwise backward DP table ``B[p, q]``
provides an admissible and consistent suffix upper bound:

    h(v) = sum_{p < q} B[p, q][v_p, v_q]

Define the pairwise upper bound U = h(0) = sum_{p < q} D_{p, q} and let L be
the SP score of a center-star heuristic alignment (slack delta = U - L >= 0).
Transforming edge scores into non-negative pairwise reduced costs:

    rc_{p, q}(u -> v) = B[p, q][u_p, u_q] - B[p, q][v_p, v_q] - c_{p, q}(u -> v) >= 0

lets A* explore cells in non-decreasing deficit order def(v) = U - (g(v) + h(v))
while pruning both cells and partial move vectors whose deficit exceeds delta.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import overload

import numpy as np

from msa.alignment import sp_score
from msa.center_star import center_star_msa
from msa.pairwise import all_pairwise_dp
from msa.scoring import GAP, Scores

_EPS = 1e-9


@dataclass(frozen=True)
class CLStats:
    """Diagnostics for benchmarking Carrillo-Lipman against naive DP."""

    cells_processed: int
    cells_generated: int
    total_cells: int
    heuristic_score: float
    pairwise_upper_bound: float
    optimal_score: float

    @property
    def pruning_ratio(self) -> float:
        """Fraction of the full k-D lattice avoided."""
        if self.total_cells == 0:
            return 0.0
        return 1.0 - (self.cells_processed / self.total_cells)


def in_carrillo_lipman_bound(
    cell: tuple[int, ...],
    forward_tables: dict[tuple[int, int], np.ndarray],
    backward_tables: dict[tuple[int, int], np.ndarray],
    lower_bound: float,
) -> bool:
    """Return True if ``cell`` passes the Carrillo-Lipman prefix+suffix bound.

    Checks the combined pairwise condition:
        sum_{p < q} (F[p, q][i_p, i_q] + B[p, q][i_p, i_q]) >= lower_bound
    which strictly implies every single-pair Carrillo-Lipman inequality
    ``F[p, q][i_p, i_q] + B[p, q][i_p, i_q] >= D_{p, q} - (U - lower_bound)``.
    """
    k = len(cell)
    optimistic = 0.0
    for p in range(k):
        ip = cell[p]
        for q in range(p + 1, k):
            iq = cell[q]
            optimistic += float(forward_tables[p, q][ip, iq]) + float(
                backward_tables[p, q][ip, iq]
            )
    return optimistic >= lower_bound - _EPS


def _reconstruct_alignment(
    seqs: list[str],
    parent: dict[tuple[int, ...], tuple[int, ...]],
    start: tuple[int, ...],
    end: tuple[int, ...],
) -> list[str]:
    """Trace back from ``end`` to ``start`` through the sparse parent map."""
    k = len(seqs)
    columns: list[list[str]] = []
    cell = end
    while cell != start:
        prev = parent[cell]
        columns.append(
            [seqs[r][prev[r]] if cell[r] > prev[r] else GAP for r in range(k)]
        )
        cell = prev
    columns.reverse()
    return ["".join(col[r] for col in columns) for r in range(k)]


@overload
def carrillo_lipman_msa(
    seqs: list[str],
    score_table: Scores,
    *,
    return_stats: bool = False,
    try_all_centers: bool = True,
) -> tuple[float, list[str]]: ...


@overload
def carrillo_lipman_msa(
    seqs: list[str],
    score_table: Scores,
    *,
    return_stats: bool,
    try_all_centers: bool = True,
) -> tuple[float, list[str], CLStats]: ...


def carrillo_lipman_msa(
    seqs: list[str],
    score_table: Scores,
    *,
    return_stats: bool = False,
    try_all_centers: bool = True,
) -> tuple[float, list[str]] | tuple[float, list[str], CLStats]:
    """Optimal sum-of-pairs alignment of ``seqs`` via Carrillo-Lipman pruning.

    Returns ``(score, rows)``, or ``(score, rows, stats)`` when
    ``return_stats=True``.
    """
    if not seqs:
        raise ValueError("need at least one sequence")
    if abs(score_table.get((GAP, GAP), 0.0)) > _EPS:
        raise ValueError("Carrillo-Lipman requires score_table[GAP, GAP] == 0")

    k = len(seqs)
    lengths = tuple(len(seq) for seq in seqs)
    total_cells = math.prod(n + 1 for n in lengths)

    if k == 1:
        rows = [seqs[0]]
        if return_stats:
            stats = CLStats(
                cells_processed=total_cells,
                cells_generated=total_cells,
                total_cells=total_cells,
                heuristic_score=0.0,
                pairwise_upper_bound=0.0,
                optimal_score=0.0,
            )
            return 0.0, rows, stats
        return 0.0, rows

    # 1. Pairwise forward (prefix) and backward (suffix) DP matrices.
    forward_tables, backward_tables = all_pairwise_dp(seqs, score_table)

    # 2. Pairwise upper bound U and center-star heuristic lower bound L.
    upper_bound = sum(
        float(forward_tables[p, q][lengths[p], lengths[q]])
        for p in range(k)
        for q in range(p + 1, k)
    )
    lower_bound, _ = center_star_msa(
        seqs,
        score_table,
        forward_tables=forward_tables,
        try_all_centers=try_all_centers,
    )
    delta = max(0.0, upper_bound - lower_bound)
    max_def = delta + _EPS

    # Pre-index memoryviews and per-sequence gap penalties for fast inner loops.
    b_views = [
        [
            memoryview(backward_tables[p, q]) if p < q else None
            for q in range(k)
        ]
        for p in range(k)
    ]
    gap_left = [[score_table[ch, GAP] for ch in seq] for seq in seqs]
    gap_right = [[score_table[GAP, ch] for ch in seq] for seq in seqs]

    start = (0,) * k
    end = lengths

    best_def: dict[tuple[int, ...], float] = {start: 0.0}
    parent: dict[tuple[int, ...], tuple[int, ...]] = {}
    closed: set[tuple[int, ...]] = set()

    # Heap entries: (rounded_deficit, -sum(cell), exact_deficit, cell)
    # Secondary key (-sum(cell)) breaks ties toward the goal along zero-deficit paths.
    heap: list[tuple[float, int, float, tuple[int, ...]]] = [(0.0, 0, 0.0, start)]
    cells_processed = 0

    # Reusable per-expansion buffers to avoid per-cell allocations.
    rc10 = [[0.0] * k for _ in range(k)]
    rc01 = [[0.0] * k for _ in range(k)]
    rc11 = [[0.0] * k for _ in range(k)]
    move = [0] * k
    neighbor = [0] * k
    can_step = [False] * k

    while heap:
        _, neg_u_sum, d, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        cells_processed += 1

        if u == end:
            break

        u_sum = -neg_u_sum
        for r in range(k):
            can_step[r] = u[r] < lengths[r]

        # Precompute non-negative pairwise reduced costs for cell u in O(k^2).
        for p in range(k):
            ip = u[p]
            step_p = can_step[p]
            ch_p = seqs[p][ip] if step_p else ""
            gl_p = gap_left[p][ip] if step_p else 0.0
            b_row = b_views[p]
            rc10_p = rc10[p]
            rc01_p = rc01[p]
            rc11_p = rc11[p]
            for q in range(p + 1, k):
                iq = u[q]
                step_q = can_step[q]
                bv = b_row[q]
                bij = bv[ip, iq]
                if step_p:
                    rc10_p[q] = bij - bv[ip + 1, iq] - gl_p
                if step_q:
                    rc01_p[q] = bij - bv[ip, iq + 1] - gap_right[q][iq]
                if step_p and step_q:
                    rc11_p[q] = bij - bv[ip + 1, iq + 1] - score_table[ch_p, seqs[q][iq]]

        # Recursively enumerate only moves m in {0,1}^k \ {0} with def(u+m) <= delta.
        def _expand(q: int, cur_def: float, v_sum: int) -> None:
            if q == k:
                if v_sum == u_sum:
                    return
                nv = tuple(neighbor)
                if nv in closed:
                    return
                prev_best = best_def.get(nv)
                if prev_best is None or cur_def < prev_best - _EPS:
                    best_def[nv] = cur_def
                    parent[nv] = u
                    heapq.heappush(heap, (round(cur_def, 9), -v_sum, cur_def, nv))
                return

            # Branch 1: advance sequence q (explore diagonal moves first).
            if can_step[q]:
                added = 0.0
                for p in range(q):
                    added += rc11[p][q] if move[p] else rc01[p][q]
                next_def = cur_def + added
                if next_def <= max_def:
                    move[q] = 1
                    neighbor[q] = u[q] + 1
                    _expand(q + 1, next_def, v_sum + 1)

            # Branch 2: gap in sequence q.
            added = 0.0
            for p in range(q):
                if move[p]:
                    added += rc10[p][q]
            next_def = cur_def + added
            if next_def <= max_def:
                move[q] = 0
                neighbor[q] = u[q]
                _expand(q + 1, next_def, v_sum)

        _expand(0, d, u_sum)

    rows = _reconstruct_alignment(seqs, parent, start, end)
    optimal_score = float(sp_score(rows, score_table))

    if return_stats:
        stats = CLStats(
            cells_processed=cells_processed,
            cells_generated=len(best_def),
            total_cells=total_cells,
            heuristic_score=lower_bound,
            pairwise_upper_bound=upper_bound,
            optimal_score=optimal_score,
        )
        return optimal_score, rows, stats
    return optimal_score, rows
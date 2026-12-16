"""Pairwise forward (prefix) and backward (suffix) DP for Carrillo-Lipman."""

from __future__ import annotations

import numpy as np

from msa.scoring import GAP, Scores

_EPS = 1e-9


def forward_dp(seq_a: str, seq_b: str, score_table: Scores) -> np.ndarray:
    """Compute the (len(seq_a)+1, len(seq_b)+1) prefix optimal score matrix.

    Entry ``F[i, j]`` is the optimal global alignment score of ``seq_a[:i]``
    and ``seq_b[:j]``.
    """
    m, n = len(seq_a), len(seq_b)
    gap_a = np.array([score_table[a, GAP] for a in seq_a], dtype=np.float64)
    gap_b = np.array([score_table[GAP, b] for b in seq_b], dtype=np.float64)

    f = np.zeros((m + 1, n + 1), dtype=np.float64)
    g_b = np.empty(n + 1, dtype=np.float64)
    g_b[0] = 0.0
    if n > 0:
        np.cumsum(gap_b, out=g_b[1:])
    f[0] = g_b

    if m == 0:
        return f
    if n == 0:
        np.cumsum(gap_a, out=f[1:, 0])
        return f

    # Encode characters into compact integer tables to vectorize substitutions.
    alphabet_a = sorted(set(seq_a))
    alphabet_b = sorted(set(seq_b))
    idx_a_map = {ch: idx for idx, ch in enumerate(alphabet_a)}
    idx_b_map = {ch: idx for idx, ch in enumerate(alphabet_b)}

    sub_lookup = np.array(
        [[score_table[a, b] for b in alphabet_b] for a in alphabet_a],
        dtype=np.float64,
    )
    ia = np.fromiter((idx_a_map[ch] for ch in seq_a), dtype=np.intp, count=m)
    ib = np.fromiter((idx_b_map[ch] for ch in seq_b), dtype=np.intp, count=n)
    sub = sub_lookup[ia[:, None], ib[None, :]]

    cand = np.empty(n + 1, dtype=np.float64)
    for i in range(1, m + 1):
        prev = f[i - 1]
        cand[0] = prev[0] + gap_a[i - 1]
        np.maximum(prev[1:] + gap_a[i - 1], prev[:-1] + sub[i - 1], out=cand[1:])
        # Horizontal gaps: f[i, j] = max_{t <= j} (cand[t] + g_b[j] - g_b[t])
        f[i] = np.maximum.accumulate(cand - g_b) + g_b

    return f


def backward_dp(seq_a: str, seq_b: str, score_table: Scores) -> np.ndarray:
    """Compute the (len(seq_a)+1, len(seq_b)+1) suffix optimal score matrix.

    Entry ``B[i, j]`` is the optimal global alignment score of ``seq_a[i:]``
    and ``seq_b[j:]``.
    """
    f_rev = forward_dp(seq_a[::-1], seq_b[::-1], score_table)
    return np.ascontiguousarray(f_rev[::-1, ::-1])


def pairwise_traceback(
    seq_a: str,
    seq_b: str,
    score_table: Scores,
    forward: np.ndarray,
) -> tuple[str, str]:
    """Reconstruct one optimal pairwise alignment from a forward DP matrix."""
    i, j = len(seq_a), len(seq_b)
    aligned_a: list[str] = []
    aligned_b: list[str] = []

    while i > 0 or j > 0:
        cur = forward[i, j]
        if (
            i > 0
            and j > 0
            and abs(cur - (forward[i - 1, j - 1] + score_table[seq_a[i - 1], seq_b[j - 1]]))
            <= _EPS
        ):
            aligned_a.append(seq_a[i - 1])
            aligned_b.append(seq_b[j - 1])
            i -= 1
            j -= 1
        elif (
            i > 0
            and abs(cur - (forward[i - 1, j] + score_table[seq_a[i - 1], GAP])) <= _EPS
        ):
            aligned_a.append(seq_a[i - 1])
            aligned_b.append(GAP)
            i -= 1
        else:
            aligned_a.append(GAP)
            aligned_b.append(seq_b[j - 1])
            j -= 1

    aligned_a.reverse()
    aligned_b.reverse()
    return "".join(aligned_a), "".join(aligned_b)


def all_pairwise_dp(
    seqs: list[str],
    score_table: Scores,
) -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Compute forward and backward DP matrices for every pair ``(p, q)`` with ``p < q``."""
    k = len(seqs)
    forward_tables: dict[tuple[int, int], np.ndarray] = {}
    backward_tables: dict[tuple[int, int], np.ndarray] = {}

    for p in range(k):
        for q in range(p + 1, k):
            forward_tables[p, q] = forward_dp(seqs[p], seqs[q], score_table)
            backward_tables[p, q] = backward_dp(seqs[p], seqs[q], score_table)

    return forward_tables, backward_tables
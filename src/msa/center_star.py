"""Center-star heuristic MSA for bounding the Carrillo-Lipman search space."""

from __future__ import annotations

import numpy as np

from msa.alignment import sp_score
from msa.pairwise import forward_dp, pairwise_traceback
from msa.scoring import GAP, Scores


def _build_star_alignment(
    seqs: list[str],
    center: int,
    pairwise_alignments: dict[tuple[int, int], tuple[str, str]],
) -> list[str]:
    """Merge optimal pairwise alignments against ``seqs[center]`` (once a gap, always a gap)."""
    k = len(seqs)
    center_seq = seqs[center]
    n_c = len(center_seq)

    # For each other sequence q:
    #   ins[q][pos]       = chars of seqs[q] inserted before center_seq[pos] (pos in 0..n_c)
    #   match_char[q][i]  = char of seqs[q] (or GAP) aligned to center_seq[i]
    ins: dict[int, list[list[str]]] = {}
    match_char: dict[int, list[str]] = {}
    max_ins = [0] * (n_c + 1)

    for q in range(k):
        if q == center:
            continue
        if center < q:
            a_center, a_other = pairwise_alignments[center, q]
        else:
            a_other, a_center = pairwise_alignments[q, center]

        q_ins: list[list[str]] = [[] for _ in range(n_c + 1)]
        q_match: list[str] = []
        pos = 0
        for ch_c, ch_q in zip(a_center, a_other):
            if ch_c == GAP:
                q_ins[pos].append(ch_q)
            else:
                q_match.append(ch_q)
                pos += 1

        for slot in range(n_c + 1):
            if len(q_ins[slot]) > max_ins[slot]:
                max_ins[slot] = len(q_ins[slot])

        ins[q] = q_ins
        match_char[q] = q_match

    rows: list[list[str]] = [[] for _ in range(k)]
    for pos in range(n_c + 1):
        width = max_ins[pos]
        if width > 0:
            rows[center].append(GAP * width)
            for q in range(k):
                if q == center:
                    continue
                inserted = "".join(ins[q][pos])
                rows[q].append(inserted + GAP * (width - len(inserted)))

        if pos < n_c:
            rows[center].append(center_seq[pos])
            for q in range(k):
                if q == center:
                    continue
                rows[q].append(match_char[q][pos])

    return ["".join(parts) for parts in rows]


def center_star_msa(
    seqs: list[str],
    score_table: Scores,
    forward_tables: dict[tuple[int, int], np.ndarray] | None = None,
    *,
    try_all_centers: bool = True,
) -> tuple[float, list[str]]:
    """Compute a center-star heuristic alignment and its SP score (lower bound on OPT).

    If ``forward_tables`` is provided (from ``all_pairwise_dp``), reuses it to
    avoid redundant pairwise DP. When ``try_all_centers`` is True, evaluates
    every sequence as the star center and keeps the highest-scoring alignment.
    """
    if not seqs:
        raise ValueError("need at least one sequence")

    k = len(seqs)
    if k == 1:
        return 0.0, [seqs[0]]

    if forward_tables is None:
        forward_tables = {
            (p, q): forward_dp(seqs[p], seqs[q], score_table)
            for p in range(k)
            for q in range(p + 1, k)
        }

    pairwise_alignments: dict[tuple[int, int], tuple[str, str]] = {}
    pair_scores = np.zeros((k, k), dtype=np.float64)
    for p in range(k):
        for q in range(p + 1, k):
            fwd = forward_tables[p, q]
            score = float(fwd[len(seqs[p]), len(seqs[q])])
            pair_scores[p, q] = score
            pair_scores[q, p] = score
            pairwise_alignments[p, q] = pairwise_traceback(seqs[p], seqs[q], score_table, fwd)

    if try_all_centers:
        candidate_centers = list(range(k))
    else:
        candidate_centers = [int(np.argmax(pair_scores.sum(axis=1)))]

    best_score = -np.inf
    best_rows: list[str] = []
    for center in candidate_centers:
        rows = _build_star_alignment(seqs, center, pairwise_alignments)
        score = float(sp_score(rows, score_table))
        if score > best_score:
            best_score = score
            best_rows = rows

    return best_score, best_rows
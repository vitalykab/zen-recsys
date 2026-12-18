"""Персональная выдача без плотной матрицы пользователь × статья."""

import numpy as np
from numba import njit


@njit
def _topk(ptr, items, values, neighbors, scores, k, popular):
    n = len(ptr) - 1
    result = np.full((n, k), -1, dtype=np.int32)
    seen = np.full(len(neighbors), -1)
    total = np.zeros(len(neighbors))
    touched = np.empty(len(neighbors), dtype=np.int32)
    best = np.zeros(k)
    filled = 0

    for u in range(n):
        start, end = ptr[u], ptr[u + 1]
        for j in items[start:end]:
            seen[j] = u
        count = 0
        for r in range(start, end):
            if values[r] != 1:
                continue
            i = items[r]
            for p, j in enumerate(neighbors[i]):
                w = scores[i, p]
                if j < 0 or w <= 0 or seen[j] == u:
                    continue
                if total[j] == 0:
                    touched[count] = j
                    count += 1
                total[j] += w

        # Вставка в отсортированный top-k. Ничьи решает индекс объекта.
        best[:] = 0
        for j in touched[:count]:
            w = total[j]
            total[j] = 0
            pos = k
            while pos > 0 and (w > best[pos - 1] or
                               (w == best[pos - 1] and j < result[u, pos - 1])):
                pos -= 1
            if pos < k:
                for t in range(k - 1, pos, -1):
                    best[t] = best[t - 1]
                    result[u, t] = result[u, t - 1]
                best[pos] = w
                result[u, pos] = j

        if count < k and len(popular):
            filled += 1
            for j in popular:
                if seen[j] != u and j not in result[u, :count]:
                    result[u, count] = j
                    count += 1
                    if count == k:
                        break
    return result, filled


def recommend(known, neighbors, pair_scores, k, popular=()):
    scores = np.zeros(neighbors.shape, dtype=np.float32)
    scores[neighbors >= 0] = pair_scores
    return _topk(known.indptr, known.indices, known.data, neighbors, scores, k,
                 np.asarray(popular, dtype=np.int32))


def popularity(known, order, k):
    empty = np.empty((known.shape[1], 0), dtype=np.int32)
    return _topk(known.indptr, known.indices, known.data, empty, empty.astype('f4'),
                 k, order)[0]

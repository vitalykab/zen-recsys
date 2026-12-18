"""Два бустинга для оценки связи статей и вероятности положительной оценки."""

import numpy as np
from catboost import CatBoostClassifier
from numba import njit


def classifier(seed, iterations):
    return CatBoostClassifier(iterations=iterations, depth=6, learning_rate=0.1,
                              loss_function='Logloss', random_seed=seed, thread_count=4,
                              verbose=False, allow_writing_files=False)


def relevance(features, neighbors, related, seed, sample=400_000):
    """Два фолда. Для каждой пары используется предсказание на отложенной части."""
    src = np.nonzero(neighbors >= 0)[0]
    dst = neighbors[neighbors >= 0]
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    key = lo * len(neighbors) + hi
    # Один и тот же фолд для (i,j) и (j,i).
    fold = ((key * 1000003 + seed) % 2147483647) % 2
    rng = np.random.default_rng(seed)
    scores = np.empty(len(features), dtype=np.float32)
    for f in (0, 1):
        pool = np.flatnonzero(fold != f)
        train = rng.choice(pool, size=min(sample, len(pool)), replace=False)
        model = classifier(seed, 120)
        model.fit(features.iloc[train], related[train])
        scores[fold == f] = model.predict_proba(features[fold == f], thread_count=4)[:, 1]
    return scores


@njit
def _match(p_ptr, anchors, r_ptr, items, values, neighbors, pair_id):
    """Выбираем только явно оценённых соседей каждой понравившейся статьи."""
    rating = np.full(len(neighbors), -1, dtype=np.int8)
    groups, rows, labels = [], [], []
    for u in range(len(r_ptr) - 1):
        for r in range(r_ptr[u], r_ptr[u + 1]):
            rating[items[r]] = values[r]
        for i in anchors[p_ptr[u]:p_ptr[u + 1]]:
            for pos, j in enumerate(neighbors[i]):
                row = pair_id[i, pos]
                if row >= 0 and rating[j] >= 0:
                    groups.append(u * len(neighbors) + i)
                    rows.append(row)
                    labels.append(rating[j])
        for r in range(r_ptr[u], r_ptr[u + 1]):
            rating[items[r]] = -1
    return np.array(groups), np.array(rows), np.array(labels)


def examples(likes, ratings, neighbors, keep):
    mask = neighbors >= 0
    pair_id = np.full_like(neighbors, -1)
    pair_id[mask] = np.where(keep, np.arange(len(keep)), -1)
    return _match(likes.indptr, likes.indices, ratings.indptr, ratings.indices,
                  ratings.data, neighbors, pair_id)


def attractiveness(features, rel, rows, labels, keep, seed):
    data = features.assign(relevance=rel)
    model = classifier(seed, 160)
    model.fit(data.iloc[rows], labels)
    scores = np.zeros(len(features), dtype=np.float32)
    scores[keep] = model.predict_proba(data[keep], thread_count=4)[:, 1]
    return scores

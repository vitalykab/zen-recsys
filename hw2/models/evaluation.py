"""Оценка персональных рекомендаций и порядка внутри i2i-списков."""

import numpy as np
import pandas as pd
from numba import njit


@njit
def _hits(h_ptr, h_items, t_ptr, t_items, ratings, catalog, top):
    """Метки последнего пользователя экономят память на разреженных историях."""
    n, methods, k = top.shape
    seen = np.full(len(catalog), -1)
    target = np.full(len(catalog), -1)
    shown = np.full(len(catalog), -1)
    hits = np.zeros(top.shape, dtype=np.bool_)
    counts = np.zeros(n, dtype=np.int64)
    outside = repeated = 0
    for u in range(n):
        for i in range(h_ptr[u], h_ptr[u + 1]):
            seen[h_items[i]] = u  # Просмотр с оценкой 0 тоже исключается.
        for i in range(t_ptr[u], t_ptr[u + 1]):
            if ratings[i] != 1:
                continue
            item = t_items[i]
            if not catalog[item]:
                outside += 1
            elif seen[item] == u:
                repeated += 1
            else:
                target[item] = u
                counts[u] += 1

        for method in range(methods):
            slate = u * methods + method
            for rank in range(k):
                item = top[u, method, rank]
                if item == -1:
                    continue
                assert 0 <= item < len(catalog) and catalog[item], "Объект вне каталога"
                assert rank == 0 or top[u, method, rank - 1] != -1, "Разрыв в списке"
                assert seen[item] != u, "Просмотренный объект в выдаче"
                assert shown[item] != slate, "Повтор в выдаче"
                shown[item] = slate
                hits[u, method, rank] = target[item] == u
    return hits, counts, outside, repeated


def _weights(k):
    discount = 1 / np.log2(np.arange(k) + 2)
    return discount, np.r_[0, discount.cumsum()]


def evaluate(truth, known, catalog, predictions, k):
    """Усредняем по пользователям с целями, включая выдачи без попаданий."""
    assert truth.shape == known.shape and truth.shape[1] == len(catalog)
    top = np.stack(list(predictions.values()), axis=1)
    assert top.shape == (truth.shape[0], len(predictions), k)
    hits, n_pos, outside, repeated = _hits(
        known.indptr, known.indices, truth.indptr, truth.indices, truth.data, catalog, top
    )
    valid = n_pos > 0
    discount, ideal = _weights(k)
    denom = n_pos[valid, None]
    metrics = pd.DataFrame({
        f"NDCG@{k}": ((hits[valid] @ discount) / ideal[denom.clip(max=k)]).mean(axis=0),
        f"Recall@{k}": (hits[valid].sum(axis=2) / denom).mean(axis=0),
        "Длина": (top[valid] != -1).sum(axis=2).mean(axis=0),
    }, index=list(predictions))
    counts = pd.Series({
        "Пользователей всего": len(valid),
        "Без допустимых целей": (~valid).sum(),
        "Пользователей в оценке": valid.sum(),
        "Целей всего": np.count_nonzero(truth.data == 1),
        "Вне каталога": outside,
        "В каталоге, уже просмотрены": repeated,
        "Допустимых целей": n_pos.sum(),
    })
    return metrics, counts


def group_ndcg(groups, items, labels, scores, k=10):
    """Обе сортировки используют одни и те же явно оценённые пары."""
    _, group, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    starts = sizes.cumsum() - sizes
    n_pos = np.bincount(group, weights=labels).astype(int)
    valid = n_pos > 0
    mixed = valid & (n_pos < sizes)
    discount, ideal = _weights(k)
    ranks = np.arange(len(labels)) - np.repeat(starts, sizes)
    weights = np.r_[discount, 0][ranks.clip(max=k)]
    results = {}
    for name, score in scores.items():
        order = np.lexsort((items, -np.asarray(score, dtype=float), group))
        dcg = np.add.reduceat(labels[order] * weights, starts)
        ndcg = dcg / ideal[n_pos.clip(1, k)]
        results[name] = [ndcg[valid].mean(), ndcg[mixed].mean()]
    columns = [f"NDCG@{k} · есть 1", f"NDCG@{k} · есть 0 и 1"]
    counts = pd.Series({
        "Оценённых пар": len(labels),
        "Групп всего": len(sizes),
        "Групп без единиц": (~valid).sum(),
        "Групп с единицами": valid.sum(),
        "Групп с 0 и 1": mixed.sum(),
    })
    return pd.DataFrame.from_dict(results, orient="index", columns=columns), counts

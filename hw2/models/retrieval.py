"""Двудольный граф положительных оценок и текстовые признаки статей."""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def item_graph(likes, catalog, limit=80, beta=0.55):
    """Переход статья → читатель → статья с поправкой на популярность (RP3β)."""
    ids = np.flatnonzero(catalog)
    edges = likes[:, ids].astype(np.float64)
    from_user = normalize(edges, norm='l1', axis=1)
    from_item = normalize(edges.T.tocsr(), norm='l1', axis=1)
    penalty = edges.getnnz(axis=0) ** (-beta)
    neighbors = np.full((likes.shape[1], limit), -1, dtype=np.int32)
    weights = np.zeros_like(neighbors, dtype=np.float32)

    for begin in range(0, len(ids), 512):
        block = from_item[begin:begin + 512] @ from_user
        for row in range(block.shape[0]):
            i = begin + row
            span = slice(block.indptr[row], block.indptr[row + 1])
            cols = block.indices[span]
            scores = block.data[span] * penalty[cols]
            scores[cols == i] = 0
            # При равенстве на границе top-L берём меньший индекс статьи.
            cutoff = np.partition(scores, -limit)[-limit] if len(scores) >= limit else 0
            take = np.flatnonzero((scores >= cutoff) & (scores > 0))
            best = take[np.lexsort((cols[take], -scores[take]))[:limit]]
            neighbors[ids[i], :len(best)] = ids[cols[best]]
            weights[ids[i], :len(best)] = scores[best]
    return neighbors, weights


def cosine_on_pairs(matrix, left, right, batch=20000):
    """Скалярные произведения нормированных строк только для соседей графа."""
    out = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(out), batch):
        s = slice(start, start + batch)
        a, b = matrix[left[s]], matrix[right[s]]
        if isinstance(matrix, np.ndarray):
            out[s] = np.einsum('ij,ij->i', a, b)
        else:
            out[s] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return out


def text_signals(meta, src, dst, seed, components=64):
    """Заголовок идёт в признаки, основной текст — только в авторазметку."""
    ids = np.unique(np.r_[src, dst])
    i, j = np.searchsorted(ids, src), np.searchsorted(ids, dst)
    titles = meta.title.iloc[ids]
    chars = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3,
                            dtype=np.float32).fit_transform(titles)
    headline = cosine_on_pairs(chars, i, j)
    words = TfidfVectorizer(token_pattern=r'(?u)\b[а-яёa-z]{4,}\b', min_df=5,
                            max_df=0.15, max_features=50000, sublinear_tf=True,
                            dtype=np.float32).fit_transform(meta.content.iloc[ids].str[:1500])
    lexical = cosine_on_pairs(words, i, j)
    lsa = TruncatedSVD(components, n_iter=5, random_state=seed)
    vectors = normalize(lsa.fit_transform(words))
    semantic = cosine_on_pairs(vectors, i, j)
    return headline, lexical, semantic


def pair_features(meta, history, likes, neighbors, weights, seed):
    mask = neighbors >= 0
    src = np.nonzero(mask)[0].astype('i4')
    dst = neighbors[mask]
    headline, lexical, semantic = text_signals(meta, src, dst, seed)
    n_pos = likes.getnnz(axis=0)
    n_obs = history.getnnz(axis=0)
    prior = likes.nnz / history.nnz
    rate = (n_pos + 50 * prior) / (n_obs + 50)
    lengths = meta.title.str.len().to_numpy()
    features = pd.DataFrame({
        'walk': weights[mask], 'title_cos': headline,
        'likes_i': n_pos[src], 'likes_j': n_pos[dst],
        'rate_i': rate[src], 'rate_j': rate[dst],
        'title_len_i': lengths[src], 'title_len_j': lengths[dst],
    }, dtype=np.float32)
    return features, lexical, semantic

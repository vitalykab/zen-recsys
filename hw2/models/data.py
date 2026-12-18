"""Чтение архива и разбиение оценок внутри пользователя."""

import csv
import gzip
import json
from array import array

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def load_data(path):
    meta = pd.read_csv(path / 'item_meta.gz', usecols=['itemId', 'title', 'content'],
                       dtype=str, keep_default_na=False).set_index('itemId').sort_index()
    assert meta.index.is_unique
    item_index = {item: i for i, item in enumerate(meta.index)}
    users, test_raw = set(), []
    indices, values, offsets = array('i'), array('b'), [0]
    csv.field_size_limit(2**26)
    with gzip.open(path / 'user_ratings.gz', 'rt', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            users.add(row['userId'])
            ratings = json.loads(row['trainRatings'].replace("'", '"'))
            indices.extend(map(item_index.__getitem__, ratings))
            values.extend(ratings.values())
            offsets.append(len(indices))
            test_raw.append(row['testRatings'])

    assert len(users) == len(test_raw)
    train = csr_matrix((np.asarray(values), np.asarray(indices), offsets),
                       shape=(len(users), len(meta)))
    train.sort_indices()
    assert train.has_canonical_format and train.data.min() == 0 and train.data.max() == 1
    return meta, train, test_raw


def read_test(meta, test_raw):
    index = {item: i for i, item in enumerate(meta.index)}
    ids, values, offsets = array('i'), array('b'), [0]
    for row in test_raw:
        ratings = json.loads(row.replace("'", '"'))
        ids.extend(map(index.__getitem__, ratings))
        values.extend(ratings.values())
        offsets.append(len(ids))
    test = csr_matrix((np.asarray(values), np.asarray(ids), offsets),
                      shape=(len(test_raw), len(meta)))
    test.sort_indices()
    assert test.has_canonical_format and test.data.min() == 0 and test.data.max() == 1
    return test


def split_train(train, seed):
    """И явная оценка 0, и оценка 1 занимают место в CSR. Пропуски отсутствуют."""
    rng = np.random.default_rng(seed)
    parts = np.empty(train.nnz, dtype=np.int8)
    for begin, end in zip(train.indptr[:-1], train.indptr[1:]):
        n = end - begin
        order = rng.permutation(n)
        parts[begin:end] = (order >= 3 * n // 5).astype('i1') + (order >= 4 * n // 5)

    def select(mask):
        offsets = np.r_[0, np.cumsum(mask, dtype=np.int32)[train.indptr[1:] - 1]]
        return csr_matrix((train.data[mask], train.indices[mask], offsets), shape=train.shape)

    assert np.diff(train.indptr).min() > 0
    return select(parts == 0), select(parts == 1), select(parts == 2), select(parts != 2)


def positives(ratings):
    result = ratings.copy()
    result.eliminate_zeros()
    return result

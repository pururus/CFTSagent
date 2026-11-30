"""Пакетная валидация CF с общим списком соседей запросов."""

import numpy as np

from rankers.cf_base import CFBaseRanker


def _top_indices(scores, ids, count):
    """Отсечь хвост оценок и разрешить равенство на границе по ID."""
    if count == 0:
        return np.empty(0, dtype=np.intp)
    if count == len(ids):
        return np.lexsort((ids, -scores))
    cut = len(scores) - count
    threshold = np.partition(scores, cut)[cut]
    better = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)
    remaining = count - len(better)
    if remaining < len(tied):
        tied = tied[np.argpartition(ids[tied], remaining - 1)[:remaining]]
    chosen = np.concatenate((better, tied))
    return chosen[np.lexsort((ids[chosen], -scores[chosen]))]


def find_query_neighbors(train_embeddings, train_ids, embeddings, max_neighbors, *, batch_size=128):
    """Найти индексы строк train и их сходство с каждым запросом."""
    if type(max_neighbors) is not int or max_neighbors < 1:
        raise ValueError('Число соседей должно быть положительным целым')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Размер батча должен быть положительным целым')
    train = np.asarray(train_embeddings)
    train_ids = np.asarray(train_ids)
    if (train.ndim != 2 or not train.shape[1] or train.dtype.kind not in 'fiu'
            or train_ids.shape != (len(train),) or train_ids.dtype.kind not in 'iu'
            or len(np.unique(train_ids)) != len(train_ids) or not np.isfinite(train).all()):
        raise ValueError('Несовместимые формы эмбеддингов и train ID')
    queries = np.asarray(embeddings)
    if queries.shape == (0,):
        queries = queries.reshape(0, train.shape[1])
    queries = CFBaseRanker._normalized(queries)
    if train.shape[1] != queries.shape[1]:
        raise ValueError('Несовместимые размерности эмбеддингов')

    count = min(max_neighbors, len(train))
    nearest = np.empty((len(queries), count), dtype=np.intp)
    similarities = np.empty(nearest.shape, dtype=np.result_type(train, queries))
    for start in range(0, len(queries), batch_size):
        scores = queries[start:start + batch_size] @ train.T
        if not np.isfinite(scores).all():
            raise ValueError('Сходства запросов должны быть конечными')
        for row, values in enumerate(scores, start=start):
            selected_rows = _top_indices(values, train_ids, count)
            nearest[row] = selected_rows
            similarities[row] = values[selected_rows]
    return nearest, similarities


def rank_with_neighbors(model, neighbors, top_k, *, candidate_factors=None,
                        candidate_ids=None, batch_size=128):
    """Перевзвесить общих соседей и оценить каталог факторами конкретной модели."""
    model._require_fit()
    if type(top_k) is not int or top_k < 0:
        raise ValueError('Недопустимый top_k')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Размер батча должен быть положительным целым')
    rows, similarity = map(np.asarray, neighbors)
    ids = model.candidate_ids_ if candidate_ids is None else np.asarray(candidate_ids)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu':
        raise ValueError('Ожидается одномерный массив ID каталога')
    if rows.ndim != 2 or similarity.shape != rows.shape or rows.dtype.kind not in 'iu':
        raise ValueError('Некорректный кэш соседей')
    if top_k == 0 or len(ids) == 0:
        return [[] for _ in rows]
    count = min(model.config['n_neighbors'], len(model.query_ids_))
    if rows.shape[1] < count:
        raise ValueError('Кэш поиска не содержит достаточно соседей')
    if ((rows < 0).any() or (rows >= len(model.query_ids_)).any()
            or similarity.dtype.kind not in 'fiu' or not np.isfinite(similarity).all()):
        raise ValueError('Некорректные индексы или сходства соседей')

    known = None
    if candidate_factors is None:
        if candidate_ids is not None and not np.array_equal(ids, model.candidate_ids_):
            raise ValueError('Для другого каталога нужны явно переданные факторы API')
        if model.project_api:
            candidate_factors = model.candidate_factors_
        else:
            known = model.candidate_indices_ >= 0
            candidate_factors = model.item_factors_[model.candidate_indices_[known]]
    candidate_factors = np.asarray(candidate_factors)
    candidate_count = len(ids) if known is None else np.count_nonzero(known)
    if candidate_factors.shape != (candidate_count, model.left_factors_.shape[1]):
        raise ValueError('Несовместимые формы факторов кандидатов')

    rankings = []
    cutoff = min(top_k, len(ids))
    for start in range(0, len(rows), batch_size):
        block = slice(start, start + batch_size)
        weights = np.maximum(similarity[block, :count], 0).astype(
            np.result_type(similarity, np.float32), copy=False,
        )
        if model.config['neighbor_weighting'] == 'uniform':
            weights.fill(1)
        else:
            weights[weights.sum(axis=1) == 0] = 1
        weights /= weights.sum(axis=1, keepdims=True)
        row_factors = model.left_factors_[model.query_rows_[rows[block, :count]]]
        factors = np.einsum('qn,qnf->qf', weights, row_factors)
        # Одинаковый порядок суммирования сохраняет ничьи совпадающих API-факторов.
        scores = np.einsum('qf,if->qi', factors, candidate_factors)
        if known is not None:
            full_scores = np.zeros((len(factors), len(ids)), dtype=np.float32)
            full_scores[:, known] = scores
            scores = full_scores
        if not np.isfinite(scores).all():
            raise ValueError('Оценки кандидатов должны быть конечными')
        rankings.extend(ids[_top_indices(row, ids, cutoff)].tolist() for row in scores)
    return rankings

"""Перенос CF-факторов на новые API через сумму семантических соседей."""

from dataclasses import dataclass
import json

import numpy as np


def api_text(document):
    """Одинаково подготовить имена и описание API для обоих каталогов.

    Для JSON используются непустые tool_name, api_name, api_description.
    Если таких строк нет, сохраняется исходное описание целиком.
    """
    text = document['description']
    try:
        metadata = json.loads(text)
    except (TypeError, ValueError):
        return text
    if not isinstance(metadata, dict):
        return text
    parts = [metadata.get(key) for key in ('tool_name', 'api_name', 'api_description')]
    parts = [part.strip() for part in parts if isinstance(part, str) and part.strip()]
    return '\n'.join(parts) if parts else text


def top_scores(scores, candidate_ids, k):
    """Вернуть top-k ID по оценке с разрешением равенства по возрастанию ID."""
    if type(k) is not int or k < 0:
        raise ValueError('Недопустимый top_k')
    scores = np.asarray(scores)
    ids = np.asarray(candidate_ids)
    if scores.ndim != 1 or ids.ndim != 1 or len(scores) != len(ids):
        raise ValueError('Оценки и ID должны быть одномерными массивами одной длины')
    if not np.isfinite(scores).all():
        raise ValueError('Оценки должны быть конечными')
    count = min(k, len(ids))
    if count == 0:
        return []
    if count == len(ids):
        chosen = np.arange(len(ids))
    else:
        threshold = np.partition(scores, len(scores) - count)[len(scores) - count]
        greater = np.flatnonzero(scores > threshold)
        tied = np.flatnonzero(scores == threshold)
        tied = tied[np.argsort(ids[tied], kind='stable')[:count - len(greater)]]
        chosen = np.concatenate((greater, tied))
    ordered = chosen[np.lexsort((ids[chosen], -scores[chosen]))]
    return ids[ordered].astype(np.int64).tolist()


@dataclass
class APINeighbors:
    """Общая карта соседей, не содержащая факторов конкретной CF-модели."""

    candidate_ids: np.ndarray
    source_ids: np.ndarray
    neighbor_ids: np.ndarray
    similarities: np.ndarray
    exact: np.ndarray
    descriptions: tuple

    def factors_for(self, model):
        """Суммировать факторы пяти соседей внутри пространства данной модели."""
        model._require_fit()
        ids = np.asarray(model.api_ids_)
        if not np.array_equal(np.sort(ids), self.source_ids):
            raise ValueError('Модель обучена на другом наборе исходных API')
        positions = {int(identifier): row for row, identifier in enumerate(ids)}
        rows = np.array([[positions[int(identifier)] for identifier in neighbors]
                         for neighbors in self.neighbor_ids], dtype=np.intp).reshape(self.neighbor_ids.shape)
        factors = model.item_factors_[rows].sum(axis=1)
        for row in np.flatnonzero(self.exact):
            factors[row] = model.item_factors_[positions[int(self.candidate_ids[row])]]
        return factors


def prepare_api_neighbors(model, source_corpus, target_corpus, *, k=5):
    """Найти ровно k ближайших train API по cosine сходству описаний.

    ID target_corpus уже должны быть сопоставлены через align_target.
    Точные известные API сохраняют исходный фактор. Для остальных применяется
    невзвешенная сумма без деления на k и нормализации результата.
    """
    model._require_fit()
    if type(k) is not int or k < 1:
        raise ValueError('k должно быть положительным целым')
    source_ids = np.sort(np.asarray(model.api_ids_, dtype=np.int64))
    if len(source_ids) < k:
        raise ValueError(f'Для k={k} нужны хотя бы {k} API с train-историей')
    candidate_ids = np.array(sorted(target_corpus), dtype=np.int64)
    descriptions = tuple(target_corpus[int(key)]['description'] for key in candidate_ids)
    source_vectors = model.encode_apis([api_text(source_corpus[int(key)]) for key in source_ids])
    exact = np.isin(candidate_ids, source_ids)
    neighbor_ids = np.empty((len(candidate_ids), k), dtype=np.int64)
    similarities = np.full((len(candidate_ids), k), np.nan, dtype=np.float32)
    for row in np.flatnonzero(exact):
        neighbor_ids[row] = candidate_ids[row]
    missing = np.flatnonzero(~exact)
    if len(missing):
        vectors = model.encode_apis([api_text(target_corpus[int(candidate_ids[row])]) for row in missing])
        for row, vector in zip(missing, vectors):
            scores = source_vectors @ vector
            neighbors = top_scores(scores, source_ids, k)
            neighbor_ids[row] = neighbors
            similarities[row] = scores[np.searchsorted(source_ids, neighbors)]
    return APINeighbors(candidate_ids, source_ids, neighbor_ids, similarities, exact, descriptions)


class NeighborSumRanker:
    """Адаптер обученного CF для штатного evaluate_suite без повторного fit."""

    def __init__(self, model, neighbors):
        self.model = model
        self.neighbors = neighbors
        self.candidate_ids_ = neighbors.candidate_ids.copy()
        self.candidate_factors_ = neighbors.factors_for(model)

    def prepare_candidates(self, corpus):
        ids = np.array(sorted(corpus), dtype=np.int64)
        descriptions = tuple(corpus[int(key)]['description'] for key in ids)
        if not np.array_equal(ids, self.neighbors.candidate_ids) or descriptions != self.neighbors.descriptions:
            raise ValueError('Для нового каталога нужно подготовить новую карту соседей API')

    def predict_from_embedding(self, embedding, top_k):
        if type(top_k) is not int or top_k < 0:
            raise ValueError('Недопустимый top_k')
        if top_k == 0 or not len(self.candidate_ids_):
            return []
        vector = np.asarray(embedding)
        if vector.ndim != 1 or len(vector) != self.model.query_embeddings_.shape[1]:
            raise ValueError('Неверная размерность эмбеддинга запроса')
        vector = self.model._normalized(vector[None, :])[0]
        factor = self.model._query_factor(vector)
        return top_scores(self.candidate_factors_ @ factor, self.candidate_ids_, top_k)

    def predict(self, query, top_k):
        if not isinstance(query, str):
            raise ValueError('Запрос должен быть строкой')
        if type(top_k) is not int or top_k < 0:
            raise ValueError('Недопустимый top_k')
        if top_k == 0 or not len(self.candidate_ids_):
            return []
        return self.predict_from_embedding(self.model.encode_queries([query])[0], top_k)

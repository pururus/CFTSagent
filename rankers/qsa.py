"""Sampled (All) Query-Shot Augmentation без графового расширения."""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from os import PathLike
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base_ranker import BaseRanker, Corpus, Encoder, ModelPath, Qrels, Queries
from .bge import ZeroShotBGERanker


Vectors = NDArray[np.float32]
Indices = NDArray[np.int64]
Digests = NDArray[np.str_]
EmbeddingCache = Mapping[int, ArrayLike]


@dataclass(frozen=True)
class _Documents:
    ids: Indices
    digests: Digests
    vectors: Vectors


@dataclass(frozen=True)
class _TrainState:
    documents: _Documents
    centers: Vectors
    offsets: Indices
    counts: Indices


@dataclass(frozen=True)
class _CandidateIndex:
    documents: _Documents
    prototypes: Vectors
    offsets: Indices
    log_p: NDArray[np.float64]


def _ids_valid(value: int) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _offsets(lengths: ArrayLike) -> Indices:
    return np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))


def _description_digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', errors='surrogatepass')).hexdigest()


def _lloyd(x: NDArray[np.floating], centers: NDArray[np.floating],
           max_iter: int) -> tuple[Vectors, Indices]:
    """Обновить сферические центроиды и сохранить поддержку последнего шага."""
    previous = None
    for _ in range(max_iter):
        labels = (x @ centers.T).argmax(axis=1)
        if previous is not None and np.array_equal(previous, labels):
            break
        counts = np.bincount(labels, minlength=len(centers))
        sums = np.zeros(centers.shape, dtype=np.float64)
        np.add.at(sums, labels, x)
        occupied = counts > 0
        centers = ZeroShotBGERanker._normalize_rows(sums[occupied])
        counts = counts[occupied]
        previous = np.cumsum(occupied)[labels] - 1
    return centers.astype(np.float32), counts.astype(np.int64, copy=False)


def _cluster(x: Vectors, k_max: int, gamma: float, max_iter: int) -> tuple[Vectors, Indices]:
    """Выбрать первый K, покрывающий порог на центрах до слияния с описанием."""
    # Храним эмбеддинги в float32, а сходства для выбора K считаем в float64.
    x = x.astype(np.float64, copy=False)
    if np.all(x == x[0]):
        # У совпадающих единичных шотов c(1)=1 даже при округлении скалярного
        # произведения чуть ниже 1, которое могло бы повлиять на gamma=1.
        return x[:1].astype(np.float32), np.array([len(x)], dtype=np.int64)
    mean = x.mean(axis=0)
    seeds = [int(np.argmax(x @ mean))]
    nearest = x @ x[seeds[0]]
    used = np.zeros(len(x), dtype=bool)
    used[seeds[0]] = True
    for k in range(1, min(k_max, len(x)) + 1):
        if k == 1:
            centers = ZeroShotBGERanker._normalize_rows(mean[None, :]).astype(np.float32)
            counts = np.array([len(x)], dtype=np.int64)
        else:
            seed = int(np.argmin(np.where(used, np.inf, nearest)))
            seeds.append(seed)
            used[seed] = True
            np.maximum(nearest, x @ x[seed], out=nearest)
            # Для каждого K заново запускаем Lloyd с префиксом исходных семян.
            centers, counts = _lloyd(x, x[seeds], max_iter)
        unit_centers = ZeroShotBGERanker._normalize_rows(centers)
        coverage = np.clip(np.max(x @ unit_centers.T, axis=1), -1.0, 1.0).mean()
        if coverage >= gamma:
            break
    return centers, counts


def _finite_real(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('Ожидается конечное вещественное число')
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError('Ожидается конечное вещественное число') from exc
    if not math.isfinite(result):
        raise ValueError('Ожидается конечное вещественное число')
    return result


class QSARanker(BaseRanker):
    """Ранжировать API по описаниям и намерениям из позитивных train-связей."""

    def __init__(
        self, *, model_path: ModelPath | None = None, revision: str | None = None,
        encoder: Encoder | None = None, device: str = 'cuda', query_instruction: str = '',
        max_length: int = 512, batch_size: int = 32, score_block_size: int = 1024,
        alpha: float = 0.25, k_max: int = 8, gamma: float = 0.95,
        kappa: float = 12.5, max_iter: int = 30,
    ) -> None:
        self.alpha, self.gamma, self.kappa = map(_finite_real, (alpha, gamma, kappa))
        if not (0 <= self.alpha <= 1 and 0 <= self.gamma <= 1 and self.kappa > 0):
            raise ValueError('Неверные alpha, gamma или kappa')
        if any(type(size) is not int or size < 1
               for size in (k_max, max_iter, max_length, batch_size, score_block_size)):
            raise ValueError('Размеры и число итераций должны быть положительными целыми')
        if (not isinstance(query_instruction, str) or not isinstance(device, str)
                or (revision is not None and not isinstance(revision, str))
                or (model_path is not None and not isinstance(model_path, (str, PathLike)))):
            raise ValueError('Неверные настройки энкодера')

        self.model_path = str(model_path) if model_path is not None else None
        self.revision, self.device = revision, device
        self.query_instruction = query_instruction
        self.max_length, self.batch_size = max_length, batch_size
        self.k_max, self.max_iter, self.score_block_size = k_max, max_iter, score_block_size
        self._injected_encoder = encoder
        self._embedder = ZeroShotBGERanker(
            model_path=self.model_path, revision=revision, encoder=encoder, device=device,
            query_instruction=query_instruction, max_length=max_length, batch_size=batch_size,
        )
        self._train: _TrainState | None = None
        self._index: _CandidateIndex | None = None

    @property
    def encoder(self) -> Encoder | None:
        """Текущий энкодер без принудительной загрузки локальных весов."""
        return self._embedder.encoder

    def _encode(self, texts: Sequence[str], *, query: bool, dimension: int = 0) -> Vectors:
        prefix = self.query_instruction if query else ''
        vectors = None
        for start in range(0, len(texts), self.batch_size):
            batch = [prefix + text for text in texts[start:start + self.batch_size]]
            encoded = self._embedder._encode(batch)
            if vectors is None:
                vectors = np.empty((len(texts), dimension or encoded.shape[1]), dtype=np.float32)
            if encoded.shape[1] != vectors.shape[1]:
                raise ValueError('Несогласованные размерности эмбеддингов')
            vectors[start:start + len(batch)] = encoded
        return vectors if vectors is not None else np.empty((0, dimension), dtype=np.float32)

    @staticmethod
    def _cached_rows(ids: Sequence[int], cache: EmbeddingCache) -> Vectors:
        if (not isinstance(cache, Mapping) or any(not _ids_valid(key) for key in cache)
                or set(cache) != set(ids)):
            raise ValueError('ID в кэше должны совпадать с train ID')
        if not ids:
            return np.empty((0, 0), dtype=np.float32)
        # Проверяем тип каждого вектора до приведения всех строк к общему dtype.
        values = [cache[key] for key in ids]
        if any(isinstance(vector, (list, tuple))
               and any(isinstance(value, (bool, np.bool_)) for value in vector)
               for vector in values):
            raise ValueError('Булевы компоненты векторов в кэше недопустимы')
        rows = [np.asarray(vector) for vector in values]
        if any(row.ndim != 1 or row.dtype.kind not in 'fiu' for row in rows):
            raise ValueError('В кэше ожидаются вещественные векторы')
        return ZeroShotBGERanker._normalize_rows(rows).astype(np.float32)

    def _shot_rows(
        self, positive_ids: list[int], queries: Queries, cache: EmbeddingCache | None,
        dimension: int,
    ) -> tuple[Vectors, dict[int, int]]:
        if cache is not None:
            query_ids = sorted(queries)
            vectors = self._cached_rows(query_ids, cache)
            rows = {key: row for row, key in enumerate(query_ids)}
            if dimension and vectors.shape[1] and dimension != vectors.shape[1]:
                raise ValueError('Несогласованные размерности кэшей')
            return vectors, rows
        # Один и тот же текст может давать несколько разных train-связей.
        text_rows: dict[str, int] = {}
        rows = {}
        for key in positive_ids:
            text = queries[key]
            rows[key] = text_rows.setdefault(text, len(text_rows))
        return self._encode(list(text_rows), query=True, dimension=dimension), rows

    def fit(
        self, corpus: Corpus, train_qrels: Qrels, *, train_queries: Queries | None = None,
        train_query_embeddings: EmbeddingCache | None = None,
        train_api_embeddings: EmbeddingCache | None = None,
    ) -> None:
        """Собрать позитивные train-связи и сразу активировать train-кандидатов."""
        self.validate_input(corpus, train_qrels)
        queries = {} if train_queries is None else train_queries
        if not isinstance(queries, Mapping) or any(
            not _ids_valid(key) or not isinstance(text, str) for key, text in queries.items()
        ):
            raise ValueError('train_queries должны сопоставлять int64 ID строкам')
        positive_ids = [key for key in sorted(train_qrels)
                        if any(value > 0 for value in train_qrels[key].values())]
        if any(key not in queries for key in positive_ids):
            raise ValueError('Нет текста для запроса с позитивной связью')

        api_ids = sorted(corpus)
        texts = [corpus[key]['description'] for key in api_ids]
        if train_api_embeddings is None:
            documents = self._encode(texts, query=False)
        else:
            documents = self._cached_rows(api_ids, train_api_embeddings)
        shots, query_rows = self._shot_rows(
            positive_ids, queries, train_query_embeddings, documents.shape[1],
        )
        if documents.shape[1] == 0:
            documents = np.empty((0, shots.shape[1]), dtype=np.float32)

        api_rows = {key: row for row, key in enumerate(api_ids)}
        groups: list[list[int]] = [[] for _ in api_ids]
        for key in positive_ids:
            for api_id, relevance in train_qrels[key].items():
                if relevance > 0:
                    groups[api_rows[api_id]].append(query_rows[key])
        group_bounds = _offsets([len(group) for group in groups])
        flat_rows = np.fromiter((row for group in groups for row in group), dtype=np.int64)
        centers, counts, lengths = [], [], []
        for lo, hi in zip(group_bounds[:-1], group_bounds[1:], strict=True):
            x = shots[flat_rows[lo:hi]]
            x = x[np.any(x != 0, axis=1)]
            if len(x):
                api_centers, api_counts = _cluster(x, self.k_max, self.gamma, self.max_iter)
                centers.append(api_centers)
                counts.append(api_counts)
                lengths.append(len(api_centers))
            else:
                lengths.append(0)
        train = _TrainState(
            _Documents(np.array(api_ids, dtype=np.int64),
                       np.array([_description_digest(text) for text in texts], dtype='U64'),
                       documents),
            np.concatenate(centers) if centers else np.empty((0, documents.shape[1]), dtype=np.float32),
            _offsets(lengths),
            np.concatenate(counts) if counts else np.empty(0, dtype=np.int64),
        )
        index = self._build_index(train, train.documents)
        self._train, self._index = train, index

    def _active(self) -> _CandidateIndex:
        if self._index is None:
            raise RuntimeError('Сначала выполните fit или load')
        return self._index

    @property
    def candidate_ids_(self) -> Indices:
        """ID API в порядке строк активного каталога."""
        return self._active().documents.ids.copy()

    def _build_index(self, train: _TrainState, documents: _Documents) -> _CandidateIndex:
        """Упаковать непрерывные сегменты прототипов и их априорных весов."""
        n = len(documents.ids)
        if self.alpha == 1:
            return _CandidateIndex(documents, documents.vectors,
                                   np.arange(n + 1, dtype=np.int64), np.zeros(n))

        rows = {int(key): row for row, key in enumerate(train.documents.ids)}
        train_lengths = np.diff(train.offsets)
        source_rows = [rows.get(int(key), -1) for key in documents.ids]
        lengths = np.array([max(1, train_lengths[row]) if row >= 0 else 1
                            for row in source_rows], dtype=np.int64)
        offsets = _offsets(lengths)
        prototypes = np.empty((int(offsets[-1]), documents.vectors.shape[1]), dtype=np.float32)
        log_p = np.zeros(offsets[-1], dtype=np.float64)
        for pos, row in enumerate(source_rows):
            target = slice(offsets[pos], offsets[pos + 1])
            doc = documents.vectors[pos]
            if row < 0 or train_lengths[row] == 0:
                prototypes[target] = doc
                continue
            source = slice(train.offsets[row], train.offsets[row + 1])
            vectors = (self.alpha * doc.astype(np.float64)
                       + (1 - self.alpha) * train.centers[source].astype(np.float64))
            prototypes[target] = ZeroShotBGERanker._normalize_rows(vectors)
            counts = train.counts[source].astype(np.float64)
            log_p[target] = np.log(counts / counts.sum())
        return _CandidateIndex(documents, prototypes, offsets, log_p)

    def prepare_candidates(self, corpus: Corpus) -> None:
        """Заменить каталог, сохранив историю и центры стабильных ID."""
        previous = self._active().documents
        train = self._train
        assert train is not None
        self.validate_input(corpus)
        ids = np.array(sorted(corpus), dtype=np.int64)
        texts = [corpus[int(key)]['description'] for key in ids]
        digests = np.array([_description_digest(text) for text in texts], dtype='U64')
        sources = {
            (int(key), digest): vector
            for docs in (train.documents, previous)
            for key, digest, vector in zip(docs.ids, docs.digests, docs.vectors, strict=True)
        }
        rows = [sources.get((int(key), digest)) for key, digest in zip(ids, digests, strict=True)]
        missing = [row for row, vector in enumerate(rows) if vector is None]
        dimension = train.documents.vectors.shape[1] or previous.vectors.shape[1]
        encoded = self._encode([texts[row] for row in missing], query=False, dimension=dimension)
        vectors = np.empty((len(ids), encoded.shape[1]), dtype=np.float32)
        for row, vector in enumerate(rows):
            if vector is not None:
                vectors[row] = vector
        vectors[missing] = encoded
        index = self._build_index(train, _Documents(ids, digests, vectors))
        self._index = index

    def _score_matrix(self, q: Vectors, index: _CandidateIndex) -> NDArray[np.float64]:
        """Оценить блок запросов Q[B,d] по сегментам API, не разбивая сегменты."""
        n = len(index.documents.ids)
        scores = np.empty((len(q), n), dtype=np.float64)
        for lo in range(0, n, self.score_block_size):
            hi = min(n, lo + self.score_block_size)
            a, b = index.offsets[lo], index.offsets[hi]
            bounds = index.offsets[lo:hi + 1] - a
            starts = bounds[:-1]
            owner = np.repeat(np.arange(hi - lo), np.diff(bounds))
            # U[B,P_block], затем две редукции по прототипам каждого API.
            u = q @ index.prototypes[a:b].T
            weights = u.astype(np.float64)
            # Первый сдвиг до масштабирования предотвращает +inf при больших kappa.
            weights -= np.maximum.reduceat(weights, starts, axis=1)[:, owner]
            with np.errstate(over='ignore', under='ignore'):
                weights *= self.kappa
                weights += index.log_p[None, a:b]
                weights -= np.maximum.reduceat(weights, starts, axis=1)[:, owner]
                np.exp(weights, out=weights)
            denom = np.add.reduceat(weights, starts, axis=1)
            weights *= u
            scores[:, lo:hi] = np.add.reduceat(weights, starts, axis=1) / denom
        return scores

    def _scores(self, queries: Sequence[str], index: _CandidateIndex) -> NDArray[np.float64]:
        if any(not isinstance(query, str) for query in queries):
            raise ValueError('Ожидается текст запроса')
        if not len(index.documents.ids):
            return np.empty((len(queries), 0), dtype=np.float64)
        nonempty = [row for row, query in enumerate(queries) if query]
        dimension = index.prototypes.shape[1]
        q = np.zeros((len(queries), dimension), dtype=np.float32)
        q[nonempty] = self._encode([queries[row] for row in nonempty], query=True, dimension=dimension)
        return self._score_matrix(q, index)

    def score_candidates(self, query: str) -> dict[int, float]:
        """Вернуть исходные оценки всех API для встраивания в гибрид."""
        index = self._active()
        scores = self._scores([query], index)[0]
        return dict(zip(index.documents.ids.tolist(), scores.tolist(), strict=True))

    def predict(self, query: str, top_k: int) -> list[int]:
        return self.predict_batch([query], top_k)[0]

    def predict_batch(self, queries: Sequence[str], top_k: int) -> list[list[int]]:
        """Ранжировать батчи, освобождая оценки перед следующим батчем."""
        index = self._active()
        if type(top_k) is not int or top_k < 0:
            raise ValueError('Недопустимый top_k')
        if isinstance(queries, str):
            raise ValueError('Ожидается последовательность запросов')
        if not top_k:
            return [[] for _ in queries]
        ids = index.documents.ids
        results = []
        for lo in range(0, len(queries), self.batch_size):
            scores = self._scores(queries[lo:lo + self.batch_size], index)
            for row in scores:
                order = np.lexsort((ids, -row))[:top_k]
                results.append(ids[order].tolist())
        return results

    _CONFIG_FIELDS = (
        'model_path', 'revision', 'device', 'query_instruction', 'max_length', 'batch_size',
        'score_block_size', 'alpha', 'k_max', 'gamma', 'kappa', 'max_iter',
    )

    def save(self, path: ModelPath) -> None:
        """Сохранить только train-состояние в новый каталог."""
        self._active()
        train = self._train
        assert train is not None
        path = Path(path)
        path.mkdir()
        config = {name: getattr(self, name) for name in self._CONFIG_FIELDS}
        metadata = {'version': 1, 'type': 'qsa', 'config': config}
        (path / 'model.json').write_text(json.dumps(metadata, allow_nan=False), encoding='utf-8')
        np.savez(
            path / 'prototypes.npz', api_ids=train.documents.ids,
            description_hashes=train.documents.digests, documents=train.documents.vectors,
            centers=train.centers, offsets=train.offsets, counts=train.counts,
        )

    def _read_train(self, path: Path) -> _TrainState:
        fields = {'api_ids', 'description_hashes', 'documents', 'centers', 'offsets', 'counts'}
        with np.load(path / 'prototypes.npz', allow_pickle=False) as archive:
            if len(archive.files) != len(fields) or set(archive.files) != fields:
                raise ValueError('Неверные поля архива прототипов')
            ids, hashes, docs, centers, offsets, counts = (
                archive[key] for key in ('api_ids', 'description_hashes', 'documents', 'centers', 'offsets', 'counts')
            )
        if any(not isinstance(value, np.ndarray)
               for value in (ids, hashes, docs, centers, offsets, counts)):
            raise ValueError('В архиве прототипов ожидаются массивы NumPy')
        if (ids.dtype != np.int64 or ids.ndim != 1 or (ids < 0).any()
                or (ids[1:] <= ids[:-1]).any()):
            raise ValueError('Неверные train API_id')
        if (hashes.dtype != np.dtype('U64') or hashes.shape != ids.shape
                or any(len(h) != 64 or set(h) - set('0123456789abcdef') for h in hashes)):
            raise ValueError('Неверные хеши описаний')
        if (docs.ndim != 2 or len(docs) != len(ids)
                or centers.ndim != 2 or centers.shape[1] != docs.shape[1]
                or (len(ids) and not docs.shape[1])):
            raise ValueError('Неверные размеры train-эмбеддингов')
        for vectors in (docs, centers):
            if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
                raise ValueError('Неверные train-эмбеддинги')
            norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
            if np.any((norms != 0) & ~np.isclose(norms, 1, rtol=0, atol=1e-6)):
                raise ValueError('Ненормированные train-эмбеддинги')
        if (offsets.dtype != np.int64 or offsets.shape != (len(ids) + 1,)
                or offsets[0] != 0 or offsets[-1] != len(centers)
                or (offsets[1:] < offsets[:-1]).any() or (np.diff(offsets) > self.k_max).any()):
            raise ValueError('Неверные границы сегментов')
        if counts.dtype != np.int64 or counts.shape != (len(centers),) or (counts <= 0).any():
            raise ValueError('Неверные размеры кластеров')
        return _TrainState(_Documents(ids, hashes, docs), centers, offsets, counts)

    def load(self, path: ModelPath) -> None:
        """Восстановить train-каталог после проверки всех артефактов."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            metadata = json.loads((path / 'model.json').read_text(encoding='utf-8'))
            if (metadata['type'] != 'qsa' or type(metadata['version']) is not int
                    or metadata['version'] != 1
                    or not isinstance(metadata['config'], dict)
                    or set(metadata['config']) != set(self._CONFIG_FIELDS)):
                raise ValueError('Несовместимый формат QSA')
            candidate = type(self)(encoder=self._injected_encoder, **metadata['config'])
            train = candidate._read_train(path)
            candidate._index = candidate._build_index(train, train.documents)
            candidate._train = train
        except (KeyError, TypeError, ValueError, OSError, EOFError, BadZipFile) as exc:
            raise ValueError('Повреждённые или несовместимые артефакты QSA') from exc
        self.__dict__.update(candidate.__dict__)

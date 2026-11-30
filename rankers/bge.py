"""Семантический ранжировщик на замороженном локальном энкодере."""
import json
import numpy as np
from collections.abc import Callable, Sequence
from pathlib import Path
from numpy.typing import ArrayLike, NDArray
from .base_ranker import BaseRanker, Corpus, Encoder, ModelPath, Qrels, Queries


BatchProgress = Callable[[int, int], None]


class ZeroShotBGERanker(BaseRanker):
    """Cosine-поиск с локальным BGE или внедрённым энкодером."""
    def __init__(self, model_path: ModelPath | None = None, revision: str | None = None, query_instruction: str = '', max_length: int = 512, batch_size: int = 32, encoder: Encoder | None = None, device: str = 'cuda') -> None:
        if type(batch_size) is not int or batch_size < 1 or type(max_length) is not int or max_length < 1:
            raise ValueError('Недопустимый размер')
        self.model_path, self.revision = str(model_path) if model_path else None, revision
        self.query_instruction, self.max_length, self.batch_size = query_instruction, max_length, batch_size
        self.device = device
        self._injected_encoder = encoder
        self.encoder, self.vectors = encoder, None

    def _encoder(self) -> Encoder:
        if self.encoder is None:
            if not self.model_path or not Path(self.model_path).is_dir():
                raise FileNotFoundError('Локальные веса не найдены')
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.model_path, local_files_only=True, revision=self.revision, device=self.device)
            self.encoder.max_seq_length = self.max_length
        return self.encoder

    @staticmethod
    def _normalize_rows(values: ArrayLike) -> NDArray[np.float64]:
        matrix = np.asarray(values)
        if matrix.dtype.kind not in 'fiu' or matrix.ndim != 2 or not matrix.shape[1]:
            raise ValueError('Ожидается вещественная матрица эмбеддингов')
        matrix = matrix.astype(np.float64, copy=False)
        if not np.isfinite(matrix).all():
            raise ValueError('Неверный вектор')
        scale = np.max(np.abs(matrix), axis=1, keepdims=True)
        scaled = np.divide(matrix, scale, out=np.zeros_like(matrix), where=scale != 0)
        norm = np.linalg.norm(scaled, axis=1, keepdims=True)
        return np.divide(scaled, norm, out=np.zeros_like(scaled), where=norm != 0)

    @staticmethod
    def _normalize(vector: ArrayLike) -> NDArray[np.float64]:
        np_vector = np.asarray(vector)
        if np_vector.dtype.kind not in 'fiu' or np_vector.ndim != 1:
            raise ValueError('Ожидается вещественный вектор')
        np_vector = np_vector.astype(np.float64, copy=False)
        if not np.isfinite(np_vector).all():
            raise ValueError('Неверный вектор')
        scale = np.max(np.abs(np_vector), axis=0, keepdims=True)
        scaled = np.divide(np_vector, scale, out=np.zeros_like(np_vector), where=scale != 0)
        norm = np.linalg.norm(scaled, axis=0, keepdims=True)
        return np.divide(scaled, norm, out=np.zeros_like(scaled), where=norm != 0)

    def _encode(self, texts: list[str]) -> NDArray[np.float64]:
        encoded = self._encoder().encode(texts)
        if not hasattr(encoded, '__len__'):
            encoded = list(encoded)
        matrix = self._normalize_rows(encoded)
        if len(matrix) != len(texts):
            raise ValueError('Неверное число векторов')
        return matrix

    def _build_vectors(self, rows: Sequence[str | NDArray[np.float64]], dimension: int = 0,
                       *, progress_callback: BatchProgress | None = None) -> NDArray[np.float64]:
        if not rows:
            if progress_callback is not None:
                progress_callback(0, 0)
            return np.empty((0, dimension), dtype=np.float64)

        pending = []
        vectors = np.empty((len(rows), dimension), dtype=np.float64) if dimension else None
        for index, row in enumerate(rows):
            if isinstance(row, str):
                pending.append((index, row))
            else:
                if vectors is None:
                    vectors = np.empty((len(rows), len(row)), dtype=np.float64)
                vectors[index] = row

        total = (len(pending) + self.batch_size - 1) // self.batch_size
        if progress_callback is not None:
            progress_callback(0, total)
        for step, offset in enumerate(range(0, len(pending), self.batch_size), start=1):
            indices, texts = zip(*pending[offset:offset + self.batch_size])
            batch = self._encode(list(texts))
            if vectors is None:
                vectors = np.empty((len(rows), batch.shape[1]), dtype=np.float64)
            if vectors.shape[1] != batch.shape[1]:
                raise ValueError('Несогласованные размерности')
            vectors[list(indices)] = batch
            if progress_callback is not None:
                progress_callback(step, total)
        return vectors

    def _set_train_vectors(self, ids: NDArray[np.int64], vectors: NDArray[np.float64],
                           descriptions: dict[int, str] | None = None) -> None:
        self.api_ids_, self.vectors = ids, vectors
        self.candidate_ids_ = ids
        self._train_rows = {(identifier, text): index
                            for index, (identifier, text) in enumerate((descriptions or {}).items())}
        self._candidate_descriptions = descriptions
        self._candidate_train_rows = None
        self._extra_rows = {}
        self._extra_vectors = np.empty((0, vectors.shape[1]), dtype=np.float64)

    def fit(self, corpus: Corpus, train_qrels: Qrels, *, train_queries: Queries | None = None,
            progress_callback: BatchProgress | None = None) -> None:
        self.validate_input(corpus, train_qrels)
        descriptions = {identifier: data['description'] for identifier, data in corpus.items()}
        ids = np.array(list(descriptions), dtype=np.int64)
        vectors = self._build_vectors(list(descriptions.values()), progress_callback=progress_callback)
        self._set_train_vectors(ids, vectors, descriptions)

    def prepare_candidates(self, corpus: Corpus) -> None:
        if self.vectors is None:
            raise RuntimeError('Модель не подготовлена')
        self.validate_input(corpus)
        descriptions = {identifier: data['description'] for identifier, data in corpus.items()}
        ids = np.array(list(descriptions), dtype=np.int64)
        if descriptions == self._candidate_descriptions and np.array_equal(ids, self.candidate_ids_):
            return

        train_rows = np.full(len(ids), -1, dtype=np.intp)
        extra_rows = {}
        extra_data = []
        for index, key in enumerate(descriptions.items()):
            train_row = self._train_rows.get(key)
            if train_row is not None:
                train_rows[index] = train_row
                continue
            previous_row = self._extra_rows.get(key)
            extra_rows[key] = len(extra_data)
            extra_data.append(key[1] if previous_row is None else self._extra_vectors[previous_row])

        extra_vectors = self._build_vectors(extra_data, self.vectors.shape[1])
        self.candidate_ids_ = ids
        self._candidate_descriptions = descriptions
        self._candidate_train_rows = train_rows
        self._extra_rows, self._extra_vectors = extra_rows, extra_vectors

    @property
    def candidates(self) -> NDArray[np.float64]:
        """Эмбеддинги в порядке candidate_ids_; сборка нужна только при чтении."""
        if self._candidate_train_rows is None:
            return self.vectors
        known = self._candidate_train_rows >= 0
        if not known.any():
            return self._extra_vectors
        vectors = np.empty((len(known), self.vectors.shape[1]), dtype=np.float64)
        vectors[known] = self.vectors[self._candidate_train_rows[known]]
        vectors[~known] = self._extra_vectors
        return vectors

    def _candidate_scores(self, query: NDArray[np.float64]) -> NDArray[np.float64]:
        def dot(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
            # Один порядок суммирования для строк из обеих матриц сохраняет ничьи.
            return np.einsum('ij,j->i', vectors, query)

        if self._candidate_train_rows is None:
            return dot(self.vectors)
        known = self._candidate_train_rows >= 0
        if not known.any():
            return dot(self._extra_vectors)

        positions = np.flatnonzero(known)
        train_rows = self._candidate_train_rows[known]
        scores = np.empty(len(known), dtype=np.float64)
        if 2 * len(train_rows) >= len(self.vectors):
            scores[positions] = dot(self.vectors)[train_rows]
        else:
            # Для небольшого подмножества ограничиваем размер временной выборки.
            for offset in range(0, len(train_rows), 1024):
                batch = slice(offset, offset + 1024)
                scores[positions[batch]] = dot(self.vectors[train_rows[batch]])
        scores[~known] = dot(self._extra_vectors)
        return scores

    def predict(self, query: str, top_k: int) -> list[int]:
        if self.vectors is None:
            raise RuntimeError('Модель не подготовлена')
        if type(top_k) is not int or top_k < 0:
            raise ValueError('Недопустимый top_k')
        if not top_k or not len(self.candidate_ids_):
            return []
        scores = self._scores(query)
        order = np.lexsort((self.candidate_ids_, -scores))[:top_k]
        return self.candidate_ids_[order].tolist()

    def _scores(self, query: str) -> NDArray[np.float64]:
        if query:
            matrix = self._encode([self.query_instruction + query])
            dimension = self.vectors.shape[1] or self._extra_vectors.shape[1]
            if matrix.shape[1] != dimension:
                raise ValueError('Несогласованные размерности')
            return self._candidate_scores(matrix[0])
        return np.zeros(len(self.candidate_ids_), dtype=np.float64)

    def score_candidates(self, query: str) -> dict[int, float]:
        if self.vectors is None:
            raise RuntimeError('Модель не подготовлена')
        if not len(self.candidate_ids_):
            return {}
        return dict(zip(self.candidate_ids_.tolist(), self._scores(query).tolist(), strict=True))

    def save(self, path: ModelPath) -> None:
        data = self._model_data()
        path = Path(path)
        path.mkdir()
        (path / 'model.json').write_text(json.dumps(data, allow_nan=False), encoding='utf-8')

    def _model_data(self) -> dict:
        if self.vectors is None:
            raise RuntimeError('Модель не подготовлена')
        return {'version': 2, 'type': 'bge', 'model_path': self.model_path, 'revision': self.revision, 'query_instruction': self.query_instruction, 'max_length': self.max_length, 'batch_size': self.batch_size, 'device': self.device, 'vectors': [[int(key), row.tolist()] for key, row in zip(self.api_ids_, self.vectors)]}

    def _restore_vectors(self, pairs) -> None:
        if not isinstance(pairs, list) or any(
            not isinstance(pair, list) or len(pair) != 2
            or type(pair[0]) is not int or not 0 <= pair[0] < 2**63 for pair in pairs
        ):
            raise ValueError('Недопустимые ID')
        ids = np.array([pair[0] for pair in pairs], dtype=np.int64)
        if len(np.unique(ids)) != len(ids):
            raise ValueError('Повтор ID')
        vectors = self._normalize_rows([pair[1] for pair in pairs]) if pairs else np.empty((0, 0))
        self._set_train_vectors(ids, vectors)

    def load(self, path: ModelPath) -> None:
        try:
            data = json.loads((Path(path) / 'model.json').read_text(encoding='utf-8'))
            if data['version'] != 2 or data['type'] != 'bge' or not isinstance(data['vectors'], list):
                raise ValueError('Неверное состояние')
            candidate = ZeroShotBGERanker(data['model_path'], data['revision'], data['query_instruction'], data['max_length'], data['batch_size'], self._injected_encoder, data.get('device', 'cuda'))
            if candidate.encoder is None and (not candidate.model_path or not Path(candidate.model_path).is_dir()):
                raise FileNotFoundError('Локальные веса не найдены')
            candidate._restore_vectors(data['vectors'])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError('Неверное состояние') from exc
        self.__dict__.update(candidate.__dict__)

"""Общий проектор замороженных эмбеддингов запросов и описаний API."""

from collections.abc import Mapping
from copy import copy
import json
import logging
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from .base_ranker import Corpus, Encoder, ModelPath, Qrels, Queries
from .bge import BatchProgress, ZeroShotBGERanker
from .cf_training import NegativeSampler


logger = logging.getLogger(__name__)


def _resolve_projected_device(choice):
    from experiments.model_suite import resolve_device
    import torch

    if choice == 'auto':
        return resolve_device(choice)
    device = torch.device(choice)
    if device.type in ('cpu', 'cuda', 'mps'):
        resolve_device(device.type)
    return str(device)


class ProjectedBGERanker(ZeroShotBGERanker):
    """Обучить линейную проекцию для косинусного поиска в общем пространстве.

    Каждый позитив сравнивается с одним допустимым train API.
    Энкодер вычисляет исходные эмбеддинги один раз перед оптимизацией.
    """

    def __init__(self, model_path: ModelPath | None = None, *, revision: str | None = None,
                 query_instruction: str = '', max_length: int = 512, batch_size: int = 32,
                 encoder: Encoder | None = None, device: str = 'cpu', projection_dim: int = 64,
                 epochs: int = 5, learning_rate: float = .01, temperature: float | None = .05,
                 seed: int = 42, loss: str = 'bpr', negative_sampling: str = 'random',
                 semantic_pool_size: int = 20, encoder_device: str | None = None) -> None:
        self.encoder_device = device if encoder_device is None else encoder_device
        self.optimizer_device = device
        super().__init__(model_path, revision, query_instruction, max_length, batch_size, encoder,
                         self.encoder_device)
        if any(type(value) is not int or value < 1 for value in (projection_dim, epochs)):
            raise ValueError('Размерность проекции и число эпох должны быть положительными целыми')
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError('Недопустимый seed')
        if (loss, negative_sampling) not in (('mse', 'random'), ('bpr', 'random'), ('bpr', 'semantic')):
            raise ValueError('Допустимые пары loss и negative_sampling: mse/random, bpr/random, bpr/semantic')
        active_rates = (learning_rate, temperature) if loss == 'bpr' else (learning_rate,)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in active_rates):
            raise ValueError('Шаг обучения и температура должны быть конечными и положительными')
        if negative_sampling == 'semantic' and (type(semantic_pool_size) is not int or semantic_pool_size < 1):
            raise ValueError('Размер семантического пула должен быть положительным целым')
        if not isinstance(query_instruction, str):
            raise ValueError('Инструкция должна быть строкой')
        self.projection_dim, self.epochs = projection_dim, epochs
        self.learning_rate, self.seed = learning_rate, seed
        self.temperature = temperature if loss == 'bpr' else None
        self.loss, self.negative_sampling = loss, negative_sampling
        self.semantic_pool_size = semantic_pool_size if negative_sampling == 'semantic' else None
        self.projection_ = None

    def _encoder(self) -> Encoder:
        if self.encoder is None:
            self.device = _resolve_projected_device(self.encoder_device)
        return super()._encoder()

    def _project(self, embeddings: NDArray[np.float64]) -> NDArray[np.float64]:
        if embeddings.shape[1] != self.projection_.shape[0]:
            raise ValueError('Эмбеддинги не совпадают с входной размерностью проектора')
        return self._normalize_rows(embeddings @ self.projection_)

    def _encode(self, texts: list[str]) -> NDArray[np.float64]:
        vectors = super()._encode(texts)
        return vectors if self.projection_ is None else self._project(vectors)

    def fit(self, corpus: Corpus, train_qrels: Qrels, *, train_queries: Queries | None = None,
            progress_callback: BatchProgress | None = None) -> None:
        if (not isinstance(train_queries, Mapping) or not isinstance(train_qrels, Mapping)
                or not set(train_qrels) <= set(train_queries)
                or any(type(key) is not int or not 0 <= key < 2**63 or not isinstance(text, str)
                       for key, text in train_queries.items())):
            raise ValueError('Для обучения проектора нужны тексты всех запросов из qrels')
        self.validate_input(corpus, train_qrels)
        descriptions = {identifier: corpus[identifier]['description'] for identifier in sorted(corpus)}
        api_ids = list(descriptions)
        api_columns = {identifier: col for col, identifier in enumerate(api_ids)}
        queries, rows, columns = [], [], []
        for query_id, links in sorted(train_qrels.items()):
            positives = [api_columns[api] for api, rel in sorted(links.items()) if rel > 0]
            if 0 < len(positives) < len(api_ids):
                rows.extend([len(queries)] * len(positives))
                columns.extend(positives)
                queries.append(self.query_instruction + train_queries[query_id])
        skipped_rows = len(train_queries) - len(queries)
        logger.info('Projected BGE — пропущено строк без допустимых пар: %d', skipped_rows)
        if not rows:
            raise ValueError('Для дообучения нужен запрос с позитивом и допустимым негативом')
        targets = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)),
                                    shape=(len(queries), len(api_ids)))
        candidate = copy(self)
        candidate.projection_ = None
        candidate.skipped_rows_ = skipped_rows
        query_embeddings = candidate._build_vectors(queries)
        api_embeddings = candidate._build_vectors(list(descriptions.values()), query_embeddings.shape[1])
        candidate.projection_, candidate.loss_history_ = candidate._learn_projection(
            query_embeddings, api_embeddings, targets, progress_callback,
        )
        candidate._set_train_vectors(np.asarray(api_ids, dtype=np.int64),
                                     candidate._project(api_embeddings), descriptions)
        self.__dict__.update(candidate.__dict__)

    def _learn_projection(self, queries, apis, targets, progress_callback):
        import torch
        from torch.nn import functional as F

        optimizer_device = _resolve_projected_device(self.optimizer_device)
        rng = np.random.default_rng(self.seed)
        if self.negative_sampling == 'semantic':
            sampler = NegativeSampler(targets, 'semantic', rng, queries, apis,
                                      hard_pool_size=self.semantic_pool_size)
        else:
            sampler = NegativeSampler(targets, 'random', rng)
        pairs = targets.tocoo(copy=False)
        query_vectors = torch.as_tensor(queries, dtype=torch.float32, device=optimizer_device)
        api_vectors = torch.as_tensor(apis, dtype=torch.float32, device=optimizer_device)
        initial = rng.normal(0, queries.shape[1] ** -.5, (queries.shape[1], self.projection_dim))
        projection = torch.nn.Parameter(torch.as_tensor(initial, dtype=torch.float32, device=optimizer_device))
        optimizer = torch.optim.Adam([projection], lr=self.learning_rate)
        history = []
        total_steps = self.epochs * ((pairs.nnz + self.batch_size - 1) // self.batch_size)
        step = 0
        if progress_callback is not None:
            progress_callback(step, total_steps)
        for _ in range(self.epochs):
            order = rng.permutation(pairs.nnz)
            total_loss = 0.0
            for start in range(0, pairs.nnz, self.batch_size):
                batch = order[start:start + self.batch_size]
                rows, positives = pairs.row[batch], pairs.col[batch]
                negatives = [sampler.sample(int(row)) for row in rows]
                query = F.normalize(query_vectors[rows.tolist()] @ projection, dim=1)
                positive = F.normalize(api_vectors[positives.tolist()] @ projection, dim=1)
                negative = F.normalize(api_vectors[negatives] @ projection, dim=1)
                if self.loss == 'bpr':
                    # Порядок операций соответствует прежнему температурному BPR.
                    loss = F.softplus((query * (negative - positive)).sum(dim=1) / self.temperature).mean()
                else:
                    positive_scores = (query * positive).sum(dim=1)
                    negative_scores = (query * negative).sum(dim=1)
                    loss = .5 * ((positive_scores - 1).square() + negative_scores.square()).mean()
                loss_value = loss.detach().item()
                if not math.isfinite(loss_value):
                    raise ValueError('Неконечная функция потерь проектора BGE')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += loss_value * len(batch)
                step += 1
                if progress_callback is not None:
                    progress_callback(step, total_steps)
            history.append(total_loss / pairs.nnz)
        return projection.detach().cpu().numpy().astype(np.float64), history

    def _model_data(self) -> dict:
        data = super()._model_data()
        data.update(version=2, type='projected_bge', projection=self.projection_.tolist(),
                    projection_dim=self.projection_dim, epochs=self.epochs, seed=self.seed,
                    learning_rate=self.learning_rate, loss=self.loss, negative_sampling=self.negative_sampling,
                    loss_history=self.loss_history_, skipped_rows=self.skipped_rows_,
                    device=self.optimizer_device, encoder_device=self.encoder_device)
        if self.loss == 'bpr':
            data['temperature'] = self.temperature
        if self.negative_sampling == 'semantic':
            data['semantic_pool_size'] = self.semantic_pool_size
        return data

    def load(self, path: ModelPath) -> None:
        try:
            data = json.loads((Path(path) / 'model.json').read_text(encoding='utf-8'))
            if data['version'] not in (1, 2) or data['type'] != 'projected_bge':
                raise ValueError('Несовместимый артефакт Projected BGE')
            options = {}
            if data['version'] == 2:
                options = dict(loss=data['loss'], negative_sampling=data['negative_sampling'],
                               encoder_device=data['encoder_device'])
                if data['negative_sampling'] == 'semantic':
                    options['semantic_pool_size'] = data['semantic_pool_size']
            candidate = type(self)(
                model_path=data['model_path'], revision=data['revision'], encoder=self._injected_encoder,
                query_instruction=data['query_instruction'], max_length=data['max_length'],
                batch_size=data['batch_size'], device=data['device'], projection_dim=data['projection_dim'],
                epochs=data['epochs'], seed=data['seed'], learning_rate=data['learning_rate'],
                temperature=data.get('temperature'), **options,
            )
            if candidate.encoder is None and (not candidate.model_path or not Path(candidate.model_path).is_dir()):
                raise FileNotFoundError('Локальные веса не найдены')
            projection = np.asarray(data['projection'])
            if (projection.dtype.kind not in 'fiu' or projection.ndim != 2 or not projection.shape[0]
                    or projection.shape[1] != candidate.projection_dim or not np.isfinite(projection).all()):
                raise ValueError('Некорректная матрица проекции BGE')
            candidate.projection_ = projection.astype(np.float64)
            candidate._restore_vectors(data['vectors'])
            if not len(candidate.vectors) or candidate.vectors.shape[1] != candidate.projection_dim:
                raise ValueError('Размерность каталога не совпадает с проектором BGE')
            history = data['loss_history']
            if (not isinstance(history, list) or len(history) != candidate.epochs
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) or value < 0 for value in history)):
                raise ValueError('Некорректная история обучения проектора BGE')
            candidate.loss_history_ = history
            skipped_rows = data['skipped_rows'] if data['version'] == 2 else None
            if skipped_rows is not None and (type(skipped_rows) is not int or skipped_rows < 0):
                raise ValueError('Некорректное число строк без допустимых пар')
            candidate.skipped_rows_ = skipped_rows
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError('Неверный формат Projected BGE') from exc
        self.__dict__.update(candidate.__dict__)

"""Ранжировщики с инференсом для новых запросов и API."""

import json
import logging
import math
from collections.abc import Mapping
from copy import copy
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg.blas import dsyrk
from scipy.sparse.linalg import LinearOperator, svds
from sklearn.feature_extraction.text import TfidfVectorizer

from .base_ranker import BaseRanker
from .bge import ZeroShotBGERanker
from .cf_training import NegativeSampler


_LOG = logging.getLogger(__name__)
_QUERY_INSTRUCTION = 'Represent this sentence for searching relevant passages: '


def _validate_number(name, value, *, minimum=0, strict=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum or (strict and value == minimum)):
        raise ValueError(f'Недопустимый параметр {name}')


def _ridge_fold_in(decoder, ridge):
    decoder = np.asarray(decoder, dtype=np.float64)
    system = decoder @ decoder.T + ridge * np.eye(len(decoder))
    return np.linalg.solve(system, decoder).T


def _interaction_loss(positive, negative, loss):
    from torch.nn import functional as F

    if loss == 'mse':
        return .5 * ((positive - 1).square() + negative.square()).mean()
    return F.softplus(negative - positive).mean()


def _torch_features(matrix, rows, factors, bias, with_interactions):
    """Посчитать компоненты разреженного батча через gather и index_add."""
    import torch

    batch = matrix[rows].tocoo()
    indices = torch.as_tensor(batch.col, dtype=torch.long, device=factors.device)
    row_indices = torch.as_tensor(batch.row, dtype=torch.long, device=factors.device)
    weights = torch.as_tensor(batch.data, dtype=torch.float32, device=factors.device)
    weighted = weights[:, None] * factors[indices]
    vectors = factors.new_zeros((len(rows), factors.shape[1])).index_add(0, row_indices, weighted)
    offsets = bias.new_zeros(len(rows)).index_add(0, row_indices, weights * bias[indices])
    if with_interactions:
        squares = offsets.new_zeros(len(rows)).index_add(0, row_indices, weighted.square().sum(dim=1))
        offsets = offsets + .5 * (vectors.square().sum(dim=1) - squares)
    return vectors, offsets


def _gram_powers(features, weight):
    """Операторы степеней ±1/2 матрицы I + weight * F Fᵀ."""
    if weight == 0:
        return lambda values: values, lambda values: values
    features = np.asarray(features, dtype=np.float64)
    row_gram = features.shape[0] <= features.shape[1]
    gram = dsyrk(1., features, trans=int(not row_gram))
    eigenvalues, basis = np.linalg.eigh(gram, UPLO='U')
    roots = np.sqrt(1 + weight * np.maximum(eigenvalues, 0))

    def apply(coefficients):
        if row_gram:
            return lambda values: values + basis @ (coefficients[:, None] * (basis.T @ values))
        # (sqrt(1 + α λ) - 1) / λ = α / (sqrt(1 + α λ) + 1).
        # Эта форма работает и при λ = 0.
        directions = features @ basis
        return lambda values: values + directions @ (coefficients[:, None] * (directions.T @ values))

    if row_gram:
        return apply(roots - 1), apply(1 / roots - 1)
    return apply(weight / (roots + 1)), apply(-weight / (roots * (roots + 1)))


def _spectral_decomposition(interactions, x, y, alpha, factors, seed):
    """Решить SVD для K½ R S½ и восстановить обобщённые факторы."""
    left, inv_left = _gram_powers(x, alpha)
    right, inv_right = _gram_powers(y, alpha)
    r = interactions.astype(np.float64).tocsr()
    rt = r.T.tocsr()

    def forward(values):
        return left(r @ right(values))

    def backward(values):
        return right(rt @ left(values))

    operator = LinearOperator(r.shape, matvec=lambda v: forward(v.reshape(-1, 1)).ravel(),
                              rmatvec=lambda v: backward(v.reshape(-1, 1)).ravel(),
                              matmat=forward, rmatmat=backward, dtype=np.float64)
    limit = min(r.shape)
    k = min(factors, limit)
    try:
        a, sigma, bt = svds(operator, k=k, solver='propack' if k == limit else 'arpack',
                            random_state=seed)
    except np.linalg.LinAlgError:
        if k != limit:
            raise
        # PROPACK может остановиться на инвариантном подпространстве при нулевых σ.
        # При полном ранге запроса плотный резерв требует O(k * max(R.shape)).
        dense = (forward(np.eye(limit)) if r.shape[1] == limit
                 else backward(np.eye(limit)).T)
        a, sigma, bt = np.linalg.svd(dense, full_matrices=False)
    order = np.argsort(-sigma, kind='stable')
    return inv_left(a[:, order]), sigma[order], inv_right(bt[order].T)


class ColdStartRanker(BaseRanker):
    """Парное обучение с общим циклом Adam и сериализацией train-состояния."""

    uses_embeddings = False

    def __init__(self, *, factors=32, epochs=5, batch_size=128, learning_rate=.01,
                 regularization=.1, encoder=None, encoder_device=None, device='cpu',
                 seed=42, max_length=512, encoder_batch_size=32, loss='bpr',
                 negative_sampling='random', semantic_pool_size=20, model_path=None,
                 revision=None, query_instruction=_QUERY_INSTRUCTION):
        if (loss, negative_sampling) not in {('mse', 'random'), ('bpr', 'random'), ('bpr', 'semantic')}:
            raise ValueError('Недопустимая комбинация цели и семплинга')
        counts = dict(factors=factors, epochs=epochs, batch_size=batch_size,
                      max_length=max_length, encoder_batch_size=encoder_batch_size)
        if negative_sampling == 'semantic':
            counts['semantic_pool_size'] = semantic_pool_size
        for name, value in counts.items():
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} должен быть положительным целым')
        if type(seed) is not int or seed < 0:
            raise ValueError('seed должен быть неотрицательным целым')
        _validate_number('learning_rate', learning_rate, strict=True)
        _validate_number('regularization', regularization)
        if not isinstance(query_instruction, str):
            raise ValueError('Инструкция должна быть строкой')
        self.config = dict(**counts, learning_rate=learning_rate, regularization=regularization,
                           seed=seed, loss=loss, negative_sampling=negative_sampling,
                           model_path=str(model_path) if model_path is not None else None,
                           revision=revision, query_instruction=query_instruction, device=device,
                           encoder_device=encoder_device)
        self._encoder_override = encoder
        self._encoder_device_override = encoder_device
        self._model_path_override = self.config['model_path']
        self._embedder = None
        self._arrays = None
        self.candidate_ids_ = np.empty(0, dtype=np.int64)

    def _encode(self, texts, *, query=False):
        from experiments.model_suite import resolve_device

        config = self.config
        if self._embedder is None:
            encoder_device = self._encoder_device_override or config['encoder_device'] or config['device']
            self._embedder = ZeroShotBGERanker(
                model_path=self._model_path_override or config['model_path'],
                revision=config['revision'],
                device=resolve_device(encoder_device) if self._encoder_override is None else 'cpu',
                max_length=config['max_length'], batch_size=config['encoder_batch_size'],
                encoder=self._encoder_override,
            )
        prefix = config['query_instruction'] if query else ''
        texts = [prefix + text for text in texts]
        return self._embedder._build_vectors(texts).astype(np.float32)

    def fit(self, corpus, train_qrels, *, train_queries=None, progress_callback=None):
        self.validate_input(corpus, train_qrels)
        if not corpus or not isinstance(train_queries, Mapping) or not train_queries:
            raise ValueError('Нужны непустые train_queries и train-корпус')
        if any(type(i) is not int or not 0 <= i < 2**63 or not isinstance(text, str)
               for i, text in train_queries.items()):
            raise ValueError('train_queries должны сопоставлять int64 ID строкам')
        if not set(train_qrels) <= train_queries.keys():
            raise ValueError('В qrels присутствует запрос вне train_queries')

        # Формируем новое состояние отдельно, чтобы ошибка fit не портила предыдущую модель.
        candidate = copy(self)
        api_ids = np.array(sorted(corpus), dtype=np.int64)
        query_ids = sorted(train_queries)
        api_positions = {api_id: offset for offset, api_id in enumerate(api_ids)}
        positive_links = [(row, api_positions[api_id])
                          for row, query_id in enumerate(query_ids)
                          for api_id, weight in train_qrels.get(query_id, {}).items() if weight > 0]
        pairs = np.asarray(positive_links, dtype=np.int64).reshape(-1, 2)
        targets = sparse.csr_matrix((np.ones(len(pairs), dtype=np.float32), pairs.T),
                                    shape=(len(query_ids), len(api_ids)))
        warm = np.flatnonzero(targets.getnnz(axis=0))
        candidate._warm_ids = api_ids[warm]
        candidate._warm_index = {api_id: index for index, api_id in enumerate(candidate._warm_ids)}
        queries = [train_queries[i] for i in query_ids]
        descriptions = [corpus[i]['description'] for i in api_ids]
        x = y = None
        config = self.config
        if self.uses_embeddings or config['negative_sampling'] == 'semantic':
            x = candidate._encode(queries, query=True)
            y = candidate._encode(descriptions)
            if x.shape[1] != y.shape[1]:
                raise ValueError('Размерности эмбеддингов train API и запросов различаются')

        rng = np.random.default_rng(config['seed'])
        sampler = NegativeSampler(targets, config['negative_sampling'], rng, x, y,
                                  config.get('semantic_pool_size', 20), config['batch_size'])
        counts = np.diff(targets.indptr)
        eligible_rows = (counts > 0) & (counts < len(api_ids))
        candidate.skipped_rows = int((~eligible_rows).sum())
        _LOG.info('%s: пропущено строк без допустимой пары: %d', type(self).__name__, candidate.skipped_rows)
        entries = targets.tocoo()
        eligible = np.flatnonzero(eligible_rows[entries.row])
        if not len(eligible):
            raise ValueError('Нужна хотя бы одна train-строка с допустимой парой')
        model_rng = np.random.default_rng(config['seed'])
        candidate._learn(targets, queries, descriptions, api_ids, warm, x, y, model_rng,
                         (entries, eligible, sampler, progress_callback))
        candidate.prepare_candidates(corpus)
        self.__dict__.update(candidate.__dict__)

    def _optimize(self, training, build_scorer):
        import torch
        from experiments.model_suite import resolve_device

        entries, eligible, sampler, progress = training
        config = self.config
        device = resolve_device(config['device'])

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        params, score, auxiliary = build_scorer(tensor)
        optimizer = torch.optim.Adam(list(params.values()), lr=config['learning_rate'])
        self.loss_history = []
        for epoch in range(config['epochs']):
            order = sampler.rng.permutation(eligible)
            total = 0.
            for offset in range(0, len(order), config['batch_size']):
                batch = order[offset:offset + config['batch_size']]
                rows = entries.row[batch]
                positive = entries.col[batch]
                negative = np.array([sampler.sample(int(row)) for row in rows], dtype=np.int64)
                pos_score, neg_score = score(rows, positive, negative)
                loss = _interaction_loss(pos_score, neg_score, config['loss'])
                if auxiliary is not None:
                    loss = loss + auxiliary(len(batch))
                if config['regularization']:
                    loss = loss + config['regularization'] * sum(
                        p.square().mean() for p in params.values() if p.numel()
                    )
                if not bool(torch.isfinite(loss)):
                    raise ValueError('Обучение дало неконечную функцию потерь')
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach().cpu()) * len(batch)
            self.loss_history.append(total / len(eligible))
            if progress is not None:
                progress(epoch + 1, self.loss_history[-1])
        arrays = {name: p.detach().cpu().numpy() for name, p in params.items()}
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise ValueError('Обучение дало неконечные параметры')
        return arrays

    def prepare_candidates(self, corpus):
        self._require_fit()
        self.validate_input(corpus)
        ids = sorted(corpus)
        prepared = self._prepare(ids, [corpus[i]['description'] for i in ids])
        self._candidate_state = prepared
        self.candidate_ids_ = np.array(ids, dtype=np.int64)

    def _require_fit(self):
        if self._arrays is None:
            raise RuntimeError('Сначала вызовите fit или load')

    def _scores(self, query):
        scores = self._score(query)
        if scores.shape != self.candidate_ids_.shape or not np.isfinite(scores).all():
            raise ValueError('Недопустимые оценки кандидатов')
        return scores

    def score_candidates(self, query):
        self._require_fit()
        if not isinstance(query, str):
            raise ValueError('Запрос должен быть строкой')
        if not len(self.candidate_ids_):
            return {}
        return dict(zip(self.candidate_ids_.tolist(), self._scores(query).tolist(), strict=True))

    def predict(self, query, top_k):
        self._require_fit()
        if type(top_k) is not int or top_k < 0 or not isinstance(query, str):
            raise ValueError('Ожидаются текст запроса и неотрицательный целый top_k')
        if not top_k or not len(self.candidate_ids_):
            return []
        scores = self._scores(query)
        order = np.lexsort((self.candidate_ids_, -scores))[:top_k]
        return self.candidate_ids_[order].tolist()

    def save(self, path):
        self._require_fit()
        path = Path(path)
        path.mkdir()
        meta = dict(version=1, type=type(self).__name__, config=self.config,
                    loss_history=self.loss_history, skipped_rows=self.skipped_rows,
                    state=self._metadata())
        np.savez_compressed(path / 'factors.npz', warm_ids=self._warm_ids, **self._arrays)
        (path / 'model.json').write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False), encoding='utf-8')

    def load(self, path):
        path = Path(path)
        try:
            meta = json.loads((path / 'model.json').read_text(encoding='utf-8'))
            if meta['version'] != 1 or meta['type'] != type(self).__name__:
                raise ValueError('Несовместимый тип или версия модели')
            state = type(self)(**meta['config'], encoder=self._encoder_override)
            state._model_path_override = self._model_path_override
            state._encoder_device_override = self._encoder_device_override
            with np.load(path / 'factors.npz', allow_pickle=False) as archive:
                state._arrays = dict(archive.items())
            state._warm_ids = state._arrays.pop('warm_ids')
            ids = state._warm_ids
            if (ids.dtype != np.int64 or ids.ndim != 1 or not len(ids)
                    or ids[0] < 0 or (np.diff(ids) <= 0).any()):
                raise ValueError('Недопустимые ID API')
            state._warm_index = {api_id: index for index, api_id in enumerate(ids)}
            state.loss_history = meta['loss_history']
            state.skipped_rows = meta['skipped_rows']
            if (not isinstance(state.loss_history, list) or not len(state.loss_history) == state.config['epochs']
                    or not all(math.isfinite(value) for value in state.loss_history)
                    or type(state.skipped_rows) is not int or state.skipped_rows < 0):
                raise ValueError('Недопустимая статистика обучения')
            if not all(array.dtype.kind == 'f' and np.isfinite(array).all() for array in state._arrays.values()):
                raise ValueError('Недопустимые параметры модели')
            state._restore(meta['state'])
        except (KeyError, TypeError, IndexError, AttributeError) as error:
            raise ValueError('Недопустимый формат модели') from error
        self.__dict__.update(state.__dict__)

    def _metadata(self):
        return {}


def _vectorizer(vocabulary=None):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20_000,
                           sublinear_tf=True, norm='l2', dtype=np.float32,
                           vocabulary=vocabulary)


def _fit_vectorizer(texts):
    vectorizer = _vectorizer()
    if len(texts) < 2:
        return None
    try:
        vectorizer.fit(texts)
    except ValueError as error:
        if 'empty vocabulary' not in str(error) and 'After pruning, no terms remain' not in str(error):
            raise
        # min_df остаётся неизменным. В этом корпусе нет подходящих признаков.
        return None
    return vectorizer


def _text_features(vectorizer, texts):
    if vectorizer is None or not texts:
        dimension = 0 if vectorizer is None else len(vectorizer.vocabulary_)
        return sparse.csr_matrix((len(texts), dimension), dtype=np.float32)
    return vectorizer.transform(texts).tocsr()


class _TextFactorRanker(ColdStartRanker):
    """Раздельные словари для текста запроса и описания API."""

    with_interactions = False

    def __init__(self, *, use_api_id=True, **kwargs):
        super().__init__(**kwargs)
        if type(use_api_id) is not bool:
            raise ValueError('use_api_id должен быть bool')
        self.config['use_api_id'] = use_api_id

    def _query_features(self, texts):
        return _text_features(self._query_vectorizer, texts)

    def _api_features(self, ids, descriptions):
        features = _text_features(self._api_vectorizer, descriptions)
        if not self.config['use_api_id']:
            return features
        known = [(row, self._warm_index[i]) for row, i in enumerate(ids) if i in self._warm_index]
        indices = np.asarray(known, dtype=np.int64).reshape(-1, 2)
        api_ids = sparse.csr_matrix(
            (np.ones(len(indices), dtype=np.float32), indices.T), shape=(len(ids), len(self._warm_ids)),
        )
        return sparse.hstack((features, api_ids), format='csr')

    def _learn(self, targets, queries, descriptions, api_ids, warm, x, y, rng, training):
        import torch

        self._query_vectorizer = _fit_vectorizer(queries)
        self._api_vectorizer = _fit_vectorizer(descriptions)
        q_features = self._query_features(queries)
        a_features = self._api_features(api_ids, descriptions)
        q_dim = q_features.shape[1]
        n_features = q_dim + a_features.shape[1]
        k = self.config['factors']

        def build_scorer(tensor):
            factors = torch.nn.Parameter(tensor(rng.normal(0, .1, (n_features, k))))
            bias = torch.nn.Parameter(tensor(np.zeros(n_features)))
            params = dict(factors=factors, bias=bias)
            intercept = 0.
            if self.with_interactions:
                intercept = params['intercept'] = torch.nn.Parameter(tensor(0.))

            def score(rows, positive, negative):
                q, q_base = _torch_features(q_features, rows, factors[:q_dim], bias[:q_dim], self.with_interactions)
                items = np.concatenate((positive, negative))
                a, a_base = _torch_features(a_features, items, factors[q_dim:], bias[q_dim:], self.with_interactions)
                a_pos, a_neg = a.chunk(2)
                b_pos, b_neg = a_base.chunk(2)
                return ((q * a_pos).sum(dim=1) + q_base + b_pos + intercept,
                        (q * a_neg).sum(dim=1) + q_base + b_neg + intercept)

            return params, score, None

        self._arrays = self._optimize(training, build_scorer)

    def _components(self, features, side):
        q_width = 0 if self._query_vectorizer is None else len(self._query_vectorizer.vocabulary_)
        segment = slice(None, q_width) if side == 'query' else slice(q_width, None)
        factors, bias = self._arrays['factors'][segment], self._arrays['bias'][segment]
        vectors = features @ factors
        terms = features @ bias
        if self.with_interactions:
            squares = features.power(2) @ np.square(factors).sum(axis=1)
            terms = terms + .5 * (np.square(vectors).sum(axis=1) - squares)
        return vectors, terms

    def _prepare(self, ids, descriptions):
        return self._components(self._api_features(ids, descriptions), 'api')

    def _score(self, query):
        vector, terms = self._components(self._query_features([query]), 'query')
        api_vectors, api_terms = self._candidate_state
        cross = np.einsum('nk,k->n', api_vectors, vector[0])
        return cross + api_terms + terms[0] + self._arrays.get('intercept', 0.)

    def _metadata(self):
        def metadata(vectorizer):
            if vectorizer is None:
                return None
            return dict(vocabulary={key: int(i) for key, i in vectorizer.vocabulary_.items()},
                        idf=vectorizer.idf_.tolist())

        return dict(query=metadata(self._query_vectorizer), api=metadata(self._api_vectorizer))

    def _restore(self, metadata):
        def restore(data):
            if data is None:
                return None
            vocabulary = data['vocabulary']
            idf = np.asarray(data['idf'], dtype=np.float32)
            if (not isinstance(vocabulary, dict) or not 1 <= len(vocabulary) <= 20_000
                    or any(type(i) is not int for i in vocabulary.values())
                    or sorted(vocabulary.values()) != list(range(len(vocabulary)))
                    or idf.shape != (len(vocabulary),) or not np.isfinite(idf).all() or (idf < 1).any()):
                raise ValueError('Недопустимый словарь TF-IDF')
            vectorizer = _vectorizer(vocabulary)
            vectorizer.idf_ = idf
            return vectorizer

        self._query_vectorizer = restore(metadata['query'])
        self._api_vectorizer = restore(metadata['api'])
        n_features = sum(len(metadata[key]['vocabulary']) for key in ('query', 'api') if metadata[key])
        if self.config['use_api_id']:
            n_features += len(self._warm_ids)
        expected = dict(factors=(n_features, self.config['factors']), bias=(n_features,))
        if self.with_interactions:
            expected['intercept'] = ()
        if {name: value.shape for name, value in self._arrays.items()} != expected:
            raise ValueError('Недопустимые размеры параметров TF-IDF модели')


class LightFMRanker(_TextFactorRanker):
    """Скалярное произведение взвешенных факторов запроса и API со смещениями."""


class FMRanker(_TextFactorRanker):
    """FM второго порядка с предвычисленными взаимодействиями признаков API."""

    with_interactions = True


class _FoldInRanker(ColdStartRanker):
    """Текстовый fold-in для запросов и API без положительной истории."""

    uses_embeddings = True

    def __init__(self, *, ridge=.1, **kwargs):
        super().__init__(**kwargs)
        _validate_number('ridge', ridge, strict=True)
        self.config['ridge'] = ridge

    def _transform_query(self, query):
        return self._encode([query], query=True) @ self._arrays['query_map']

    def _prepare(self, ids, descriptions):
        warm_factors = self._arrays['warm_factors']
        vectors = np.empty((len(ids), warm_factors.shape[1]), dtype=warm_factors.dtype)
        cold = []
        for row, api_id in enumerate(ids):
            index = self._warm_index.get(api_id)
            if index is None:
                cold.append(row)
            else:
                vectors[row] = warm_factors[index]
        if cold:
            embeddings = self._encode([descriptions[row] for row in cold])
            vectors[cold] = np.einsum('nd,dk->nk', embeddings, self._arrays['api_map'])
        return vectors

    def _score(self, query):
        # Одинаковые строки должны получить равную оценку независимо от выравнивания BLAS.
        return np.einsum('nk,k->n', self._candidate_state, self._transform_query(query)[0])

    def _restore(self, metadata):
        q_map = self._arrays['query_map']
        a_map = self._arrays['api_map']
        warm = self._arrays['warm_factors']
        if (q_map.ndim != 2 or not (1 <= q_map.shape[1] <= self.config['factors'])
                or not q_map.shape[0] or a_map.shape != q_map.shape
                or warm.shape != (len(self._warm_ids), q_map.shape[1])
                or set(self._arrays) != self._array_names):
            raise ValueError('Несогласованные размеры факторов и fold-in')


class HybridSVDRanker(_FoldInRanker):
    """HybridSVD с замороженными fold-in и обучаемыми трансформациями A, B."""

    _array_names = {'query_map', 'api_map', 'warm_factors', 'root_sigma', 'A', 'B'}

    def __init__(self, *, similarity_weight=1., **kwargs):
        super().__init__(**kwargs)
        _validate_number('similarity_weight', similarity_weight)
        self.config['similarity_weight'] = similarity_weight

    @staticmethod
    def _transform(factors, root_sigma, transform):
        return np.einsum('nk,kl->nl', factors * root_sigma, transform)

    def _learn(self, targets, queries, descriptions, api_ids, warm, x, y, rng, training):
        import torch

        config = self.config
        x, y = x.astype(np.float64), y.astype(np.float64)
        alpha = config['similarity_weight']
        u, sigma, v = _spectral_decomposition(targets, x, y, alpha, config['factors'], config['seed'])
        # Uᵀ K X = (U + α X (Xᵀ U))ᵀ X.
        query_decoder = (u + alpha * (x @ (x.T @ u))).T @ x
        api_decoder = (v + alpha * (y @ (y.T @ v))).T @ y
        query_map = _ridge_fold_in(query_decoder, config['ridge'])
        api_map = _ridge_fold_in(api_decoder, config['ridge'])
        root_sigma = np.sqrt(sigma)
        query_vectors = x @ query_map
        api_vectors = y @ api_map
        api_vectors[warm] = v[warm]

        def build_scorer(tensor):
            query_base = tensor(query_vectors * root_sigma)
            api_base = tensor(api_vectors * root_sigma)
            params = {name: torch.nn.Parameter(tensor(np.eye(len(sigma)))) for name in ('A', 'B')}

            def score(rows, positive, negative):
                q = query_base[rows] @ params['A']
                p = api_base[positive] @ params['B']
                n = api_base[negative] @ params['B']
                return (q * p).sum(dim=1), (q * n).sum(dim=1)

            return params, score, None

        self._arrays = dict(query_map=query_map, api_map=api_map, warm_factors=v[warm],
                            root_sigma=root_sigma, **self._optimize(training, build_scorer))

    def _prepare(self, ids, descriptions):
        vectors = super()._prepare(ids, descriptions)
        return self._transform(vectors, self._arrays['root_sigma'], self._arrays['B'])

    def _transform_query(self, query):
        return self._transform(super()._transform_query(query), self._arrays['root_sigma'], self._arrays['A'])

    def _restore(self, metadata):
        super()._restore(metadata)
        k = self._arrays['query_map'].shape[1]
        if (self._arrays['root_sigma'].shape != (k,) or (self._arrays['root_sigma'] < 0).any()
                or any(self._arrays[name].shape != (k, k) for name in ('A', 'B'))):
            raise ValueError('Недопустимые параметры HybridSVD')


class CMFRanker(_FoldInRanker):
    """Совместная факторизация связей и реконструкций двух модальностей."""

    _array_names = {'query_map', 'api_map', 'warm_factors'}

    def __init__(self, *, aux_weight=1., **kwargs):
        super().__init__(**kwargs)
        _validate_number('aux_weight', aux_weight)
        self.config['aux_weight'] = aux_weight

    def _learn(self, targets, queries, descriptions, api_ids, warm, x, y, rng, training):
        import torch

        config = self.config
        k = config['factors']
        aux_weight = config['aux_weight']

        def build_scorer(tensor):
            widths = dict(P=len(x), Q=len(y), G=x.shape[1], H=y.shape[1])
            params = {name: torch.nn.Parameter(tensor(rng.normal(0, .1, (width, k))))
                      for name, width in widths.items()}
            p, q, g, h = (params[name] for name in ('P', 'Q', 'G', 'H'))
            x_tensor, y_tensor = tensor(x), tensor(y)

            def score(rows, positive, negative):
                vectors = p[rows]
                return (vectors * q[positive]).sum(dim=1), (vectors * q[negative]).sum(dim=1)

            def auxiliary(batch_size):
                query_rows = rng.integers(len(x), size=batch_size)
                api_rows = rng.integers(len(y), size=batch_size)
                query_error = (p[query_rows] @ g.T - x_tensor[query_rows]).square().mean()
                api_error = (q[api_rows] @ h.T - y_tensor[api_rows]).square().mean()
                return .5 * aux_weight * (query_error + api_error)

            return params, score, auxiliary if aux_weight else None

        arrays = self._optimize(training, build_scorer)
        self._arrays = dict(query_map=_ridge_fold_in(arrays['G'].T, config['ridge']),
                            api_map=_ridge_fold_in(arrays['H'].T, config['ridge']),
                            warm_factors=arrays['Q'][warm].astype(np.float64))

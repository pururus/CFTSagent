"""Сетки ранжировщиков и выбор конфигураций на групповой validation."""

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from functools import partial
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import resource
import sys
from time import perf_counter
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from experiments.api_neighbors import NeighborSumRanker, prepare_api_neighbors
from experiments.batched_knn import find_query_neighbors, rank_with_neighbors
from experiments.dataset_io import CachedEncoder, Dataset
from experiments.evaluation import CUTOFFS, METRICS, evaluate_suite, metric_matrix, paired_intervals
from experiments.model_suite import OBJECTIVES, QUERY_INSTRUCTION, resolve_device
from experiments.trial_archive import TrialArchive, fingerprints
from rankers.cold_start import LightFMRanker, FMRanker, HybridSVDRanker, CMFRanker
from rankers.bge import ZeroShotBGERanker
from rankers.bm25 import BM25Ranker
from rankers.cf_base import CFBaseRanker
from rankers.family_query_knn_cf import FamilyQueryKNNCFRanker
from rankers.hybrid import HybridRanker
from rankers.popularity import PopularityRanker
from rankers.projected_api_cf import ProjectedAPIFamilyCFRanker, ProjectedAPIQueryKNNCFRanker
from rankers.projected_bge import ProjectedBGERanker
from rankers.projected_query_cf import ProjectedQueryCFRanker
from rankers.query_knn_cf import QueryKNNCFRanker


FACTORIES = {
    'Popularity': PopularityRanker,
    'BM25': BM25Ranker,
    'BGE': ZeroShotBGERanker,
    'Projected BGE': ProjectedBGERanker,
    'Query-KNN CF': QueryKNNCFRanker,
    'Family CF': FamilyQueryKNNCFRanker,
    'Projected CF': ProjectedQueryCFRanker,
    'Query-KNN CF + API projection': ProjectedAPIQueryKNNCFRanker,
    'Family CF + API projection': ProjectedAPIFamilyCFRanker,
}
MODEL_NAMES = tuple(FACTORIES)
COLD_MODELS = {'LightFM': LightFMRanker, 'FM': FMRanker, 'CMF': CMFRanker,
               'HybridSVD + refinement': HybridSVDRanker}
FACTORIES.update(COLD_MODELS)
BGE_MODELS = ('BGE', 'Projected BGE')
CF_MODELS = tuple(name for name, factory in FACTORIES.items() if issubclass(factory, CFBaseRanker))
DEFAULT_EMBEDDING_CACHE = Path(__file__).resolve().parents[1] / 'output' / 'embedding_cache'
INFERENCE_ONLY = {'n_neighbors', 'neighbor_weighting', 'api_neighbor_k', 'api_neighbor_weighting'}
SELECTION = ('FullCoverage@10', 'Recall@10', 'NDCG@10')
METRIC_COLUMNS = tuple(f'{metric}@{k}' for metric in METRICS for k in CUTOFFS)
AP_COLUMNS = tuple(f'AP@{k}' for k in CUTOFFS)
INFEASIBLE = {
    'Нужна хотя бы одна train-строка с допустимой парой',
    'BPR требует хотя бы одну строку с позитивом и негативом',
    'Для дообучения нужен запрос с позитивом и допустимым негативом',
}


@dataclass(frozen=True)
class Trial:
    model: str
    base_model: str
    trial_id: str
    fit_id: str
    fit_config: dict
    inference_config: dict


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _key(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()[:16]


def training_trial(model, *, mode=None, **params):
    """Создать один запуск с активными параметрами и совместимыми идентификаторами."""
    modes = {'mse': ('mse', 'random'), 'bpr_random': ('bpr', 'random'),
             'bpr_semantic': ('bpr', 'semantic')}
    if mode is None:
        pair = params.get('loss', 'bpr'), params.get('negative_sampling', 'random')
        mode = next((name for name, objective in modes.items() if objective == pair), None)
    if mode not in modes or model not in (*COLD_MODELS, 'Projected BGE'):
        raise ValueError('Неизвестная модель или режим обучения')
    loss, sampling = modes[mode]
    if model == 'Projected BGE':
        config = dict(projection_dim=64, batch_size=32, temperature=.05, epochs=5,
                      learning_rate=.01, query_instruction=QUERY_INSTRUCTION, max_length=512)
    else:
        config = dict(factors=32, batch_size=128, epochs=5, learning_rate=.01, regularization=.1,
                      query_instruction=QUERY_INSTRUCTION, max_length=512, encoder_batch_size=32)
        if model in ('LightFM', 'FM'):
            config.update(use_api_id=True)
        elif model == 'CMF':
            config.update(aux_weight=1., ridge=.1)
        else:
            config.update(similarity_weight=1., ridge=.1)
    config.update(params)
    for field, value in [('loss', loss), ('negative_sampling', sampling)]:
        if config.setdefault(field, value) != value:
            raise ValueError(f'{field} противоречит режиму {mode}')
    if sampling == 'semantic':
        config.setdefault('semantic_pool_size', 20)
    else:
        config.pop('semantic_pool_size', None)
        if model in ('LightFM', 'FM'):
            for key in ('encoder_device', 'encoder_batch_size', 'query_instruction', 'max_length'):
                config.pop(key, None)
    if loss == 'mse' or model != 'Projected BGE':
        config.pop('temperature', None)
    identity = config.copy()
    if model == 'Projected BGE' and mode == 'bpr_random':
        identity.pop('loss')
        identity.pop('negative_sampling')
    identifier = _key([model, identity])
    return Trial(model, model, identifier, identifier, config, {})


def _needs_encoder(trial):
    return (trial.base_model in ('CMF', 'HybridSVD + refinement')
            or trial.fit_config.get('negative_sampling') == 'semantic'
            or issubclass(FACTORIES[trial.base_model], (ZeroShotBGERanker, CFBaseRanker)))


def _numeric_grid(axes, mode):
    if mode == 'cartesian':
        for values in product(*axes.values()):
            yield dict(zip(axes, values, strict=True))
    else:
        baseline = {name: values[0] for name, values in axes.items()}
        yield baseline
        for name, values in axes.items():
            for value in values[1:]:
                yield {**baseline, name: value}


def _batch_axis(values, name):
    try:
        values = (values,) if type(values) is int else tuple(values)
    except TypeError as error:
        raise ValueError(f'{name} должен содержать положительные целые числа') from error
    if not values or any(type(value) is not int or value < 1 for value in values):
        raise ValueError(f'{name} должен содержать положительные целые числа')
    return tuple(dict.fromkeys(values))


def _cf_branches(model, cf_batch_sizes, cf_encoder_batch_sizes, cf_factors):
    factory = FACTORIES[model]
    family_modes = [({}, {})]
    if issubclass(factory, FamilyQueryKNNCFRanker):
        family_modes = []
        for clustering in ('minibatch_kmeans', 'dbscan'):
            cluster_axes = ({'eps': (.2, .1, .35), 'min_samples': (5, 3)}
                            if clustering == 'dbscan' else {'n_families': (32, 16, 64)})
            aggregations = [{'aggregation': 'binary'}] + [
                {'aggregation': 'frequency', 'count_transform': transform}
                for transform in ('count', 'log1p', 'sqrt', 'square')
            ]
            family_modes.extend(({'clustering': clustering, **aggregation}, cluster_axes)
                                for aggregation in aggregations)
    weighting = ('cosine', 'uniform') if factory is not ProjectedQueryCFRanker else (None,)
    for objective, instruction, neighbor_weighting, (family, family_axes) in product(
        OBJECTIVES.values(), (QUERY_INSTRUCTION, ''), weighting, family_modes,
    ):
        categories = {**objective, **family, 'query_instruction': instruction}
        axes = {'factors': cf_factors, 'epochs': (5, 10), 'regularization': (.1, .03),
                'max_length': (512, 256), 'encoder_batch_size': cf_encoder_batch_sizes,
                **family_axes}
        if neighbor_weighting is not None:
            categories['neighbor_weighting'] = neighbor_weighting
            axes['n_neighbors'] = (10, 3, 20)
        if objective['loss'] == 'mse':
            axes['positive_weight'] = (1., 5.)
        else:
            axes['negatives_per_positive'] = (1, 3)
            if objective['negative_sampling'] == 'semantic':
                axes['hard_pool_size'] = (20, 10, 50)
        if objective['loss'] == 'bpr' or factory is ProjectedQueryCFRanker or factory.project_api:
            axes.update(learning_rate=(.01, .003), batch_size=cf_batch_sizes)
        yield categories, axes


def _branches(model, batch_sizes, cf_batch_sizes, cf_encoder_batch_sizes, cf_factors):
    if model == 'Popularity':
        yield {}, {}
    elif model == 'BM25':
        yield {}, {'k1': (1.5, .8, 2.0), 'b': (.75, .25, 1.)}
    elif model in BGE_MODELS:
        axes = {'max_length': (512,), 'batch_size': batch_sizes[model]}
        if model == 'Projected BGE':
            axes.update(projection_dim=(64, 32, 128), epochs=(5, 10),
                        learning_rate=(.01, .003), temperature=(.05, .1))
        for instruction in (QUERY_INSTRUCTION, ''):
            yield {'query_instruction': instruction}, axes
    else:
        yield from _cf_branches(model, cf_batch_sizes, cf_encoder_batch_sizes, cf_factors)


def build_grid(*, numeric_mode='axis', models=MODEL_NAMES, include_api_neighbors=True,
               bge_batch_sizes=(32, 16),
               projected_bge_batch_sizes=(32, 16),
               cf_batch_sizes=(128, 64), cf_encoder_batch_sizes=(32, 16), cf_factors=(16, 32),
               api_neighbor_weightings=('uniform',)):
    """Перебрать категориальные ветки и активные числовые оси внутри каждой."""
    if numeric_mode not in ('axis', 'cartesian'):
        raise ValueError('numeric_mode должен быть axis или cartesian')
    models = tuple(dict.fromkeys(models))
    if not models or set(models) - set(MODEL_NAMES):
        raise ValueError(f'Выберите модели из {MODEL_NAMES}')
    batch_sizes = {
        'BGE': _batch_axis(bge_batch_sizes, 'bge_batch_sizes'),
        'Projected BGE': _batch_axis(projected_bge_batch_sizes, 'projected_bge_batch_sizes'),
    }
    cf_batch_sizes = _batch_axis(cf_batch_sizes, 'cf_batch_sizes')
    cf_encoder_batch_sizes = _batch_axis(cf_encoder_batch_sizes, 'cf_encoder_batch_sizes')
    cf_factors = _batch_axis(cf_factors, 'cf_factors')
    if isinstance(api_neighbor_weightings, str):
        api_neighbor_weightings = (api_neighbor_weightings,)
    try:
        api_neighbor_weightings = tuple(api_neighbor_weightings)
    except TypeError as error:
        raise ValueError('api_neighbor_weightings должен содержать uniform или cosine') from error
    if not api_neighbor_weightings or any(mode not in ('uniform', 'cosine') for mode in api_neighbor_weightings):
        raise ValueError('api_neighbor_weightings должен содержать uniform или cosine')
    api_neighbor_weightings = tuple(dict.fromkeys(api_neighbor_weightings))
    trials = []
    for model in models:
        factory = FACTORIES[model]
        with_neighbors = include_api_neighbors and issubclass(factory, CFBaseRanker) and not factory.project_api
        weightings = (None, *api_neighbor_weightings) if with_neighbors else (None,)
        for categories, axes in _branches(model, batch_sizes, cf_batch_sizes,
                                         cf_encoder_batch_sizes, cf_factors):
            for weighting in weightings:
                name = f'{model} + API neighbors' if weighting else model
                numeric_axes = {**axes, 'api_neighbor_k': (5, 1, 10)} if weighting else axes
                for options in _numeric_grid(numeric_axes, numeric_mode):
                    config = {**categories, **options}
                    trial_key = config if weighting != 'cosine' else {**config, 'api_neighbor_weighting': weighting}
                    # Идентификатор uniform сохраняется для уже записанных запусков.
                    trial_id = _key([name, trial_key])
                    if weighting:
                        config['api_neighbor_weighting'] = weighting
                    fit = {key: value for key, value in config.items() if key not in INFERENCE_ONLY}
                    inference = {key: value for key, value in config.items() if key in INFERENCE_ONLY}
                    trials.append(Trial(name, model, trial_id, _key([model, fit]), fit, inference))
    return trials


def grid_summary(trials):
    """Подсчитать оценки и уникальные обучения по каждой модели."""
    groups = defaultdict(list)
    for trial in trials:
        groups[trial.model].append(trial.fit_id)
    return pd.DataFrame([(name, len(fits), len(set(fits))) for name, fits in groups.items()],
                        columns=['model', 'trials', 'fits'])


def _duplicate_groups(queries, threshold):
    """Найти компоненты точных и близких формулировок по токенам."""
    parent = {key: key for key in queries}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(left, right):
        first, second = sorted((root(left), root(right)))
        parent[second] = first

    representatives = {}
    words = {}
    for key in sorted(queries):
        text = unicodedata.normalize('NFKC', queries[key]).casefold()
        tokens = tuple(re.findall(r'[^\W_]+', text))
        if tokens in representatives:
            join(key, representatives[tokens])
        else:
            representatives[tokens] = key
            words[key] = set(tokens)

    frequencies = Counter(token for tokens in words.values() for token in tokens)
    inverted = defaultdict(list)
    for key, tokens in sorted(words.items(), key=lambda row: (len(row[1]), row[0])):
        # Jaccard-пары должны иметь общий токен в префиксе с общим порядком.
        length = len(tokens)
        prefix_length = length - int(threshold * length) + 1
        prefix = sorted(tokens, key=lambda token: (frequencies[token], token))[:prefix_length]
        candidates = {previous for token in prefix for previous in inverted[token]
                      if len(words[previous]) / length >= threshold}
        for previous in sorted(candidates):
            shared = len(tokens & words[previous])
            if shared / (length + len(words[previous]) - shared) >= threshold:
                join(key, previous)
        for token in prefix:
            inverted[token].append(key)
    return [root(key) for key in sorted(queries)]


def grouped_validation(source, *, seed=67, val_fraction=.2, duplicate_threshold=.9):
    """Разделить только исходный train. Доля validation относится к группам."""
    queries = source.queries.get('train', {})
    qrels = source.qrels.get('train', {})
    if not 0 < val_fraction < 1 or not 0 < duplicate_threshold <= 1:
        raise ValueError('Недопустимая доля validation или порог дубликатов')
    ids = sorted(queries)
    groups = _duplicate_groups(queries, duplicate_threshold)
    if len(set(groups)) < 2:
        raise ValueError('Для train/validation нужны хотя бы две группы запросов')
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(ids, groups=groups))
    partitions = {'train': [ids[i] for i in train_idx], 'val': [ids[i] for i in val_idx]}
    split_queries = {split: {key: queries[key] for key in members}
                     for split, members in partitions.items()}
    split_qrels = {split: {key: {api: rel for api, rel in qrels.get(key, {}).items() if rel > 0}
                          for key in members} for split, members in partitions.items()}
    if any(not any(labels.values()) for labels in split_qrels.values()):
        raise ValueError('Оба сплита должны содержать запросы с позитивами')
    return Dataset(source.corpus, split_queries, split_qrels)


def _coverage(catalogue, labels, history, *, split='validation'):
    positives = [items for items in labels if items]
    if not positives:
        raise ValueError(f'В {split} нет запросов с позитивами')
    row = dict(queries=len(labels), evaluated_queries=len(positives),
               excluded_no_positive=len(labels) - len(positives), catalogue_size=len(catalogue),
               known_candidates=len(catalogue & history))
    for name, accepted in (('in_catalogue', catalogue), ('in_train_history', history)):
        counts = [len(items & accepted) for items in positives]
        row[name + '_macro'] = float(np.mean([count / len(items)
                                              for count, items in zip(counts, positives, strict=True)]))
        row[name + '_micro'] = sum(counts) / sum(map(len, positives))
    return pd.DataFrame([row])


def _mean_ap(rankings, positives):
    """Макро-AP@K по запросам с позитивами, с делителем min(K, positives)."""
    ranks = np.arange(1, max(CUTOFFS) + 1)
    cutoffs = np.asarray(CUTOFFS)
    hits = np.zeros((len(positives), len(ranks)), dtype=bool)
    counts = np.fromiter((len(labels) for labels in positives), dtype=int, count=len(positives))
    for index, (ranking, labels) in enumerate(zip(rankings, positives, strict=True)):
        top = ranking[:len(ranks)]
        hits[index, :len(top)] = [api in labels for api in top]
    active = counts > 0
    if not active.any():
        return np.full(len(cutoffs), np.nan)
    hits = hits[active]
    precision_hits = hits.cumsum(axis=1) / ranks * hits
    numerators = precision_hits.cumsum(axis=1)[:, cutoffs - 1]
    return (numerators / np.minimum(counts[active, None], cutoffs)).mean(axis=0)


@contextmanager
def _quiet_transformers(enabled):
    if not enabled:
        yield
        return

    from transformers.utils import logging

    original_tqdm = logging.tqdm
    logging.tqdm = partial(original_tqdm, disable=True)
    try:
        yield
    finally:
        logging.tqdm = original_tqdm


@contextmanager
def _fit_progress(tqdm, model_name):
    with tqdm(desc=model_name, position=1, leave=False, unit='шаг') as progress:
        try:
            yield progress
        finally:
            if progress.total is not None and progress.n < progress.total:
                # В виджете Jupyter незавершённая полоса иначе остаётся после close().
                progress.total = None


def _fit(trial, train_corpus, data, weights, device, seed, encoders, progress=None, *,
         cache_dir=None, checkpoint_key=None, checkpoint=None):
    factory = FACTORIES[trial.base_model]
    config = dict(trial.fit_config)
    cold = trial.base_model in COLD_MODELS
    if cold or issubclass(factory, CFBaseRanker) or factory is ProjectedBGERanker:
        config.setdefault('seed', seed)
        config.setdefault('device', device)
    if _needs_encoder(trial):
        encoder_device = resolve_device(config.get('encoder_device') or device)
        batch = config.get('encoder_batch_size', 32) if cold or issubclass(
            factory, CFBaseRanker) else config['batch_size']
        key = (config['max_length'], batch, encoder_device)
        if key not in encoders:
            encoders[key] = CachedEncoder.from_local(
                weights, device=encoder_device, max_length=key[0], batch_size=batch,
                cache_dir=cache_dir, checkpoint_key=checkpoint_key,
            )
        config['encoder'] = encoders[key]
        if factory is ZeroShotBGERanker:
            config['device'] = device
        else:
            config['encoder_device'] = encoder_device
    model = factory(**config)
    if checkpoint is not None:
        model.load(checkpoint)
        return model
    fit_options = {'train_queries': data.queries['train']}
    if progress is not None:
        if cold or isinstance(model, CFBaseRanker):
            progress.unit = 'эпоха'
            progress.reset(total=model.config['epochs'])

            def on_epoch(epoch, _loss):
                progress.update(epoch - progress.n)

            fit_options['progress_callback'] = on_epoch
        elif isinstance(model, ZeroShotBGERanker):
            progress.unit = 'батч'

            def on_batch(completed, total):
                total = max(total, 1)
                if progress.total != total:
                    progress.reset(total=total)
                progress.update(completed - progress.n)

            fit_options['progress_callback'] = on_batch
        else:
            progress.reset(total=1)
    model.fit(train_corpus, data.qrels['train'], **fit_options)
    if progress is not None and progress.total is not None and progress.n < progress.total:
        progress.update(progress.total - progress.n)
    return model


def _rank(model, trial, texts, embeddings, train_corpus, catalogue, neighbor_maps,
          query_neighbors=None, *, knn_batch_size=128, use_raw_api_descriptions=False):
    config = trial.inference_config
    if not isinstance(model, CFBaseRanker):
        return [model.predict(text, max(CUTOFFS)) for text in texts]
    if 'n_neighbors' in config:
        model.config.update(n_neighbors=config['n_neighbors'],
                            neighbor_weighting=config['neighbor_weighting'])
    if 'api_neighbor_k' in config:
        k = config['api_neighbor_k']
        weighting = config.get('api_neighbor_weighting', 'uniform')
        key = (model.config['max_length'], model.config['encoder_batch_size'], k, use_raw_api_descriptions)
        if key not in neighbor_maps:
            neighbor_maps[key] = prepare_api_neighbors(
                model, train_corpus, catalogue, k=k, use_raw_api_descriptions=use_raw_api_descriptions)
        api_neighbors = neighbor_maps[key]
        if query_neighbors is not None:
            return rank_with_neighbors(model, query_neighbors, max(CUTOFFS),
                                       candidate_factors=api_neighbors.factors_for(model, weighting=weighting),
                                       candidate_ids=api_neighbors.candidate_ids,
                                       batch_size=knn_batch_size)
        model = NeighborSumRanker(model, api_neighbors, weighting=weighting)
    if query_neighbors is not None:
        return rank_with_neighbors(model, query_neighbors, max(CUTOFFS), batch_size=knn_batch_size)
    return [model.predict_from_embedding(vector, max(CUTOFFS)) for vector in embeddings]


def _trial_record(trial, fit_s=np.nan, prepare_s=np.nan, rank_s=np.nan):
    return dict(trial_id=trial.trial_id, fit_id=trial.fit_id, model=trial.model,
                base_model=trial.base_model, fit_config=_json(trial.fit_config),
                inference_config=_json(trial.inference_config), fit_s=fit_s,
                prepare_s=prepare_s, rank_s=rank_s, reused=False, skipped_rows=None)


def _rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024


def _grid_groups(trials, weights, cache_dir, knn_batch_size):
    if type(knn_batch_size) is not int or knn_batch_size < 1:
        raise ValueError('Размер батча KNN должен быть положительным целым')
    needs_weights = any(_needs_encoder(trial) for trial in trials)
    if needs_weights and (weights is None or not Path(weights).is_dir()):
        raise FileNotFoundError('Укажите каталог локальных весов BGE')
    checkpoint_key = CachedEncoder.checkpoint_key(weights) if needs_weights else None
    groups = defaultdict(list)
    for trial in trials:
        groups[trial.fit_id].append(trial)
    max_neighbors = max(trial.inference_config.get('n_neighbors', 0) for trial in trials)
    return groups, max_neighbors, needs_weights, checkpoint_key


def _fit_grid(data, train_corpus, groups, *, weights, device, seed, verbose, cache_dir,
              needs_weights, checkpoint_key, archive=None, required=()):
    tqdm = None
    if verbose:
        from tqdm.auto import tqdm
    total = len(groups)
    runs = (tqdm(groups.values(), total=total, desc=f'run 0/{total}', position=0, leave=True,
                 bar_format='{desc} |{bar}| [{elapsed}<{remaining}]')
            if tqdm is not None else nullcontext(groups.values()))
    encoders = {}
    with _quiet_transformers(needs_weights), runs as run_groups:
        for index, group in enumerate(run_groups, start=1):
            if tqdm is not None:
                run_groups.set_description_str(f'run {index}/{total}')
            first = group[0]
            if archive and not any(t.trial_id in required or archive.missing(t) for t in group):
                yield group, None, 0., None
                continue
            start = perf_counter()
            model = reason = None
            if first.fit_config.get('n_families', 0) > len(data.queries['train']):
                reason = 'n_families превышает число train-запросов'
            else:
                try:
                    inner = (_fit_progress(tqdm, f'run {index}/{total} · {first.base_model}') if tqdm is not None
                             else nullcontext())
                    with inner as progress:
                        checkpoint = archive.checkpoint(first) if archive else None
                        model = _fit(first, train_corpus, data, weights, device, seed,
                                     encoders, progress, cache_dir=cache_dir,
                                     checkpoint_key=checkpoint_key, checkpoint=checkpoint)
                        if archive and not checkpoint:
                            archive.save_model(first, model)
                except ValueError as error:
                    if str(error) not in INFEASIBLE:
                        raise
                    reason = str(error)
            yield group, model, perf_counter() - start, reason
            del model


class _GridEvaluation:
    """Запросы и кэши ранжирования для одного каталога и сплита."""

    def __init__(self, data, split, train_corpus, *, cache_dir, max_neighbors, knn_batch_size,
                 use_raw_api_descriptions=False):
        self.catalogue = data.corpus
        self.train_corpus = train_corpus
        self.cache_dir = cache_dir
        self.max_neighbors = max_neighbors
        self.knn_batch_size = knn_batch_size
        self.use_raw_api_descriptions = use_raw_api_descriptions
        self.query_embeddings = {}
        self.query_neighbor_cache = {}
        self.neighbor_maps = {}
        queries = data.queries.get(split, {})
        qrels = data.qrels.get(split, {})
        self.qrels = {key: {api: rel for api, rel in qrels.get(key, {}).items() if rel > 0}
                      for key in sorted(queries)}
        self.coverage = _coverage(set(self.catalogue), [set(items) for items in self.qrels.values()],
                                  set(train_corpus), split='validation' if split == 'val' else split)
        active = [key for key, items in self.qrels.items() if items]
        self.texts = [queries[key] for key in active]
        self.labels = [set(self.qrels[key]) for key in active]

    def rank(self, model, group, fit_s, reason):
        if reason is not None:
            for trial in group:
                yield dict(_trial_record(trial, fit_s), status='infeasible', reason=reason), None
            return

        start = perf_counter()
        model.prepare_candidates(self.catalogue)
        embeddings = query_neighbors = None
        if isinstance(model, CFBaseRanker):
            key = (model.config['max_length'], model.config['query_instruction'],
                   model.config['encoder_batch_size'] if self.cache_dir is None else None)
            if key not in self.query_embeddings:
                self.query_embeddings[key] = model.encode_queries(self.texts)
            embeddings = self.query_embeddings[key]
            if 'n_neighbors' in group[0].inference_config:
                if key not in self.query_neighbor_cache:
                    self.query_neighbor_cache[key] = find_query_neighbors(
                        model.query_embeddings_, model.query_ids_, embeddings, self.max_neighbors,
                        batch_size=self.knn_batch_size,
                    )
                query_neighbors = self.query_neighbor_cache[key]
        elif isinstance(model, ZeroShotBGERanker):
            # Готовим все новые строки сплита одной порцией для дискового кэша.
            model._encoder().encode([model.query_instruction + text for text in self.texts if text])

        prepare_s = perf_counter() - start
        for trial in group:
            record = _trial_record(trial, fit_s, prepare_s)
            record['skipped_rows'] = getattr(model, 'skipped_rows_', getattr(model, 'skipped_rows', None))
            if trial.inference_config.get('api_neighbor_k', 0) > len(self.train_corpus):
                yield dict(record, status='infeasible', reason='Недостаточно train API'), None
                continue
            start = perf_counter()
            rankings = _rank(model, trial, self.texts, embeddings, self.train_corpus, self.catalogue,
                             self.neighbor_maps, query_neighbors, knn_batch_size=self.knn_batch_size,
                             use_raw_api_descriptions=self.use_raw_api_descriptions)
            record['rank_s'] = perf_counter() - start
            values = metric_matrix(rankings, self.labels, kmax=max(CUTOFFS))[:, :, np.array(CUTOFFS) - 1]
            record.update(dict(zip(METRIC_COLUMNS, values.mean(axis=0).ravel(), strict=True)),
                          status='ok', reason='', process_peak_rss_bytes=_rss_bytes())
            record.update(zip(AP_COLUMNS, _mean_ap(rankings, self.labels), strict=True))
            yield record, values


def _evaluate(archive, name, evaluation, model, group, fit_s, reason):
    if archive is None:
        yield from evaluation.rank(model, group, fit_s, reason)
        return
    gaps = [t for t in group if archive.missing(t, name)]
    fresh = iter(evaluation.rank(model, gaps, fit_s, reason)) if gaps else iter(())
    for trial in group:
        if archive.missing(trial, name):
            record, values = next(fresh)
        else:
            record, values = archive.read(trial, name)
        if values is not None and values.size:
            archive.write(trial, name, record, values)
        yield record, values


def _winner_intervals(archive, name, evaluation, winners, scores, trials, data, options):
    """Досчитать отсутствующую парную статистику только для выбранных моделей."""
    if not any(not values.size for values in scores.values()):
        return None
    paired = archive.intervals(name, winners)
    if paired is not None:
        return paired
    by_id = {t.trial_id: t for t in trials}
    encoders = {}
    for model, values in scores.items():
        if values.size:
            continue
        trial = by_id[winners[model]['trial_id']]
        checkpoint = archive.checkpoint(trial)
        fitted = _fit(trial, evaluation.train_corpus, data, options['weights'], options['device'],
                      options['seed'], encoders, cache_dir=evaluation.cache_dir,
                      checkpoint_key=options['checkpoint_key'], checkpoint=checkpoint)
        if checkpoint is None:
            archive.save_model(trial, fitted)
        record, matrix = next(evaluation.rank(fitted, [trial], 0., None))
        if not np.allclose([record[k] for k in METRIC_COLUMNS], [winners[model][k] for k in METRIC_COLUMNS]):
            raise ValueError(f'Архивные метрики {model} не совпадают при восстановлении интервалов')
        scores[model] = matrix
        archive.write(trial, name, record, matrix)
    return None


def _save_grid_tables(output, trials, records, winners, winner_scores, coverage, bootstrap_seed,
                      paired=None):
    table = pd.DataFrame(records).reindex(columns=[*_trial_record(trials[0]), 'status', 'reason',
                                                 'process_peak_rss_bytes', *METRIC_COLUMNS, *AP_COLUMNS])
    best = pd.DataFrame(winners.values(), columns=table.columns)
    if paired is None:
        paired = (paired_intervals(winner_scores, seed=bootstrap_seed) if winners else
              pd.DataFrame(columns=['model', 'metric', 'k', 'reference', 'mean', 'low', 'high',
                                    'delta', 'delta_low', 'delta_high']))
    selected = {name: {'trial_id': record['trial_id'], 'base_model': record['base_model'],
                       'fit_config': json.loads(record['fit_config']),
                       'inference_config': json.loads(record['inference_config'])}
                for name, record in winners.items()}
    table.to_csv(output / 'trials.csv', index=False)
    best.to_csv(output / 'best.csv', index=False)
    paired.to_csv(output / 'paired_intervals.csv', index=False)
    (output / 'best_configs.json').write_text(_json(selected) + '\n', encoding='utf-8')
    return dict(trials=table, best=best, paired=paired, coverage=coverage)


def _save_grid_inputs(output, data, splits, coverage):
    pd.DataFrame([(split, key) for split in splits for key in sorted(data.queries[split])],
                 columns=['split', 'Request_id']).to_csv(output / 'split_ids.csv', index=False)
    pd.DataFrame({'API_id': sorted(data.corpus)}).to_csv(output / 'candidate_ids.csv', index=False)
    coverage.to_csv(output / 'coverage.csv', index=False)


def run_grid(data, trials, output, *, weights, device, seed=67, bootstrap_seed=68, verbose=False,
             cache_dir=DEFAULT_EMBEDDING_CACHE, knn_batch_size=128, use_raw_api_descriptions=False,
             resume_from=None, legacy_hashes=None):
    """Обучить и оценить сетку, опционально показывая прогресс запусков и fit."""
    if device == 'auto':
        device = resolve_device(device)
    trials = list(trials)
    if not trials or not data.queries.get('train') or not data.queries.get('val'):
        raise ValueError('Нужны конфигурации, train и validation')
    if set(data.queries['train']) & set(data.queries['val']):
        raise ValueError('Один Request_id присутствует в двух сплитах')
    groups, max_neighbors, needs_weights, checkpoint_key = _grid_groups(
        trials, weights, cache_dir, knn_batch_size)
    history = {api for links in data.qrels['train'].values() for api, rel in links.items() if rel > 0}
    train_corpus = {api: data.corpus[api] for api in sorted(history)}
    evaluation = _GridEvaluation(data, 'val', train_corpus, cache_dir=cache_dir,
                                 max_neighbors=max_neighbors, knn_batch_size=knn_batch_size,
                                 use_raw_api_descriptions=use_raw_api_descriptions)
    output = Path(output)
    output.mkdir(parents=True)
    manifest = dict(seed=seed, bootstrap_seed=bootstrap_seed, device=device, weights=str(weights),
                    split='val', selection=SELECTION, planned_trials=len(trials), planned_fits=len(groups),
                    embedding_cache=str(cache_dir) if cache_dir is not None else None,
                    checkpoint_key=checkpoint_key, knn_batch_size=knn_batch_size,
                    use_raw_api_descriptions=use_raw_api_descriptions,
                    memory='process_peak_rss_bytes', intervals='paired_validation_bootstrap')
    manifest.update(fingerprints(data, train_corpus, {'': data}, 'val'))
    (output / 'manifest.json').write_text(_json(manifest) + '\n', encoding='utf-8')
    _save_grid_inputs(output, data, ('train', 'val'), evaluation.coverage)

    archive = TrialArchive(output, resume_from, data, train_corpus, {'': data}, manifest,
                           trials, _needs_encoder, legacy_hashes) if resume_from is not None else None
    records, winners, winner_order, winner_scores = [], {}, {}, {}
    for group, model, fit_s, reason in _fit_grid(
            data, train_corpus, groups, weights=weights, device=device, seed=seed, verbose=verbose,
            cache_dir=cache_dir, needs_weights=needs_weights, checkpoint_key=checkpoint_key,
            archive=archive):
        for record, values in _evaluate(archive, '', evaluation, model, group, fit_s, reason):
            records.append(record)
            if values is None:
                continue
            name = record['model']
            order = tuple(-record[metric] for metric in SELECTION) + (record['trial_id'],)
            if name not in winners or order < winner_order[name]:
                winners[name], winner_order[name], winner_scores[name] = record, order, values
        del model

    paired = _winner_intervals(archive, '', evaluation, winners, winner_scores, trials, data, manifest)
    return _save_grid_tables(output, trials, records, winners, winner_scores, evaluation.coverage,
                             bootstrap_seed, paired)


def _filter_source_duplicates(data, targets, threshold, *, dataset_name='ToolBench'):
    if not 0 < threshold <= 1:
        raise ValueError('Порог дубликатов для переноса должен быть в интервале (0, 1]')
    source_texts = [
        text for split in ('train', 'val') for text in data.queries.get(split, {}).values()
    ]
    texts = list(source_texts)
    target_keys = {}
    for name, target in targets.items():
        target_keys[name] = {}
        for request_id, text in target.queries.get('test', {}).items():
            target_keys[name][request_id] = len(texts)
            texts.append(text)

    # Служебные ключи различают исходный датасет и все целевые группы.
    components = _duplicate_groups(dict(enumerate(texts)), threshold)
    source_components = set(components[:len(source_texts)])
    filtered, excluded = {}, {}
    for name, target in targets.items():
        excluded[name] = {
            request_id for request_id, key in target_keys[name].items()
            if components[key] in source_components
        }
        queries = {request_id: text for request_id, text in target.queries.get('test', {}).items()
                   if request_id not in excluded[name]}
        qrels = {request_id: target.qrels.get('test', {}).get(request_id, {}) for request_id in queries}
        if not any(rel > 0 for links in qrels.values() for rel in links.values()):
            raise ValueError(f'После фильтрации дубликатов в {dataset_name} {name} нет запросов с позитивами')
        filtered[name] = Dataset(target.corpus, {'test': queries}, {'test': qrels})
    return filtered, excluded


def run_transfer(data, trials, validation, targets, output, *, hybrid_selection, weights, device,
                 seed=67, bootstrap_seed=68, verbose=False, cache_dir=DEFAULT_EMBEDDING_CACHE,
                 knn_batch_size=128, duplicate_threshold=.9, winners_only=False,
                 dataset_name='ToolBench', source_name='ToolLens', same_source=None,
                 use_raw_api_descriptions=False, filter_duplicates=True, resume_from=None, legacy_hashes=None):
    """Оценить конфигурации источника на полных каталогах целевых test-сплитов.

    Для переноса целевые каталоги заранее сопоставляются через align_target.
    При same_source проверяются исходный каталог и непересечение ID запросов.
    По умолчанию same_source определяется совпадением имён наборов данных.
    При winners_only оцениваются победители validation. При filter_duplicates
    из test исключаются компоненты дубликатов, общие с train или validation.
    """
    if device == 'auto':
        device = resolve_device(device)
    valid_ids = set(validation['trials'].loc[lambda table: table['status'].eq('ok'), 'trial_id'])
    trials = [trial for trial in trials if trial.trial_id in valid_ids]
    if not valid_ids or not data.queries.get('train') or not targets:
        raise ValueError(f'Для оценки нужны допустимые конфигурации, {source_name} train и цели {dataset_name}')
    if {trial.trial_id for trial in trials} != valid_ids:
        raise ValueError('Сетка переноса должна включать все допустимые конфигурации validation')

    frozen = dict(zip(validation['best']['model'], validation['best']['trial_id'], strict=True))
    frozen_ids = set(frozen.values())
    if frozen_ids - valid_ids:
        raise ValueError('Выбор на validation содержит недопустимые конфигурации')
    if winners_only:
        if not frozen_ids:
            raise ValueError('Для оценки победителей нужны результаты выбора на validation')
        trials = [trial for trial in trials if trial.trial_id in frozen_ids]
    components = ({hybrid_selection['bge_model']: hybrid_selection['bge'], **hybrid_selection['cf']}
                  if hybrid_selection is not None else {})
    if any(frozen.get(name) != identifier for name, identifier in components.items()):
        raise ValueError('Компоненты гибридов должны совпадать с выбором на validation')
    component_ids = set(components.values())

    if same_source is None:
        same_source = dataset_name == source_name
    if same_source:
        source_ids = set(data.queries.get('train', {})) | set(data.queries.get('val', {}))
        for name, target in targets.items():
            if source_ids.intersection(target.queries.get('test', {})):
                raise ValueError(f'ID запросов {dataset_name} {name} пересекаются с train или validation')
            if target.corpus != data.corpus:
                raise ValueError(f'Для {dataset_name} {name} нужен полный исходный каталог API')

    if filter_duplicates:
        targets, excluded_duplicates = _filter_source_duplicates(
            data, targets, duplicate_threshold, dataset_name=dataset_name)
    else:
        excluded_duplicates = {name: set() for name in targets}
    groups, max_neighbors, needs_weights, checkpoint_key = _grid_groups(
        trials, weights, cache_dir, knn_batch_size)
    history = {api for links in data.qrels['train'].values() for api, rel in links.items() if rel > 0}
    train_corpus = {api: data.corpus[api] for api in sorted(history)}
    evaluations = {
        name: _GridEvaluation(target, 'test', train_corpus, cache_dir=cache_dir,
                              max_neighbors=max_neighbors, knn_batch_size=knn_batch_size,
                              use_raw_api_descriptions=use_raw_api_descriptions)
        for name, target in targets.items()
    }
    output = Path(output)
    output.mkdir(parents=True)
    manifest = dict(seed=seed, bootstrap_seed=bootstrap_seed, device=device, weights=str(weights),
                    checkpoint_key=checkpoint_key, groups=list(targets), fit_split=f'{source_name} train',
                    selection_split=f'{source_name} validation', evaluation_split=f'{dataset_name} test',
                    selection=SELECTION, winners_only=winners_only,
                    planned_trials=len(trials), planned_fits=len(groups),
                    embedding_cache=str(cache_dir) if cache_dir is not None else None,
                    knn_batch_size=knn_batch_size, memory='process_peak_rss_bytes', same_source=same_source,
                    use_raw_api_descriptions=use_raw_api_descriptions,
                    filter_duplicates=filter_duplicates,
                    duplicate_threshold=duplicate_threshold if filter_duplicates else None,
                    excluded_source_duplicates={name: len(ids) for name, ids in excluded_duplicates.items()},
                    intervals='paired_test_bootstrap', best_trials=frozen, hybrid_selection=hybrid_selection)
    manifest.update(fingerprints(data, train_corpus, targets, 'test'))
    (output / 'manifest.json').write_text(_json(manifest) + '\n', encoding='utf-8')
    for name, target in targets.items():
        directory = output / name
        directory.mkdir()
        pd.DataFrame({'Request_id': sorted(excluded_duplicates[name])}).to_csv(
            directory / 'excluded_source_duplicates.csv', index=False)
        _save_grid_inputs(directory, target, ('test',), evaluations[name].coverage)

    archive = TrialArchive(output, resume_from, data, train_corpus, targets, manifest,
                           trials, _needs_encoder, legacy_hashes) if resume_from is not None else None
    records = {name: [] for name in targets}
    winners = {name: {} for name in targets}
    winner_scores = {name: {} for name in targets}
    fitted = {}
    for group, model, fit_s, reason in _fit_grid(
            data, train_corpus, groups, weights=weights, device=device, seed=seed, verbose=verbose,
            cache_dir=cache_dir, needs_weights=needs_weights, checkpoint_key=checkpoint_key,
            archive=archive, required=component_ids):
        if reason is not None:
            raise RuntimeError(f'Не удалось повторить допустимый fit {group[0].fit_id}: {reason}')
        for trial in group:
            if trial.trial_id in component_ids:
                component = copy(model)
                if isinstance(component, CFBaseRanker):
                    component.config = {**model.config, **trial.inference_config}
                fitted[trial.model] = component

        for name, evaluation in evaluations.items():
            for record, values in _evaluate(archive, name, evaluation, model, group, fit_s, reason):
                if values is None:
                    raise RuntimeError(f'Не удалось оценить {record["trial_id"]}: {record["reason"]}')
                records[name].append(record)
                if record['trial_id'] in frozen_ids:
                    winners[name][record['model']] = record
                    winner_scores[name][record['model']] = values
        del model

    hybrids = {}
    if hybrid_selection is not None:
        bge_name = hybrid_selection['bge_model']
        bge = fitted[bge_name]
        hybrids = {bge_name: bge, **{
            f'{bge_name} + {name}': HybridRanker.from_fitted(
                [bge, fitted[name]], hybrid_selection['component_weights'])
            for name in hybrid_selection['cf']
        }}

    results = {}
    for name, target in targets.items():
        directory = output / name
        evaluation = evaluations[name]
        ordered_winners = {model: winners[name][model] for model in frozen}
        ordered_scores = {model: winner_scores[name][model] for model in frozen}
        paired = _winner_intervals(archive, name, evaluation, ordered_winners, ordered_scores,
                                   trials, data, manifest)
        results[name] = _save_grid_tables(directory, trials, records[name], ordered_winners,
                                          ordered_scores, evaluation.coverage, bootstrap_seed, paired)
        curves = pd.DataFrame(columns=['model', 'metric', 'k', 'value'])
        if hybrids:
            evaluation_data = Dataset(target.corpus, {'test': target.queries['test']},
                                      {'test': evaluation.qrels})
            curves = evaluate_suite(hybrids, evaluation_data, 'test', directory / 'hybrids',
                                    history, bootstrap_seed)
            curves = curves.loc[curves['k'].isin(CUTOFFS)].copy()
            curves.to_csv(directory / 'hybrids' / 'metrics.csv', index=False)
        results[name]['hybrids'] = curves

    return results


def run_hybrids(data, trials, best, output, *, weights, device,
                component_weights=(.5, .5), seed=67, bootstrap_seed=68, verbose=False,
                cache_dir=DEFAULT_EMBEDDING_CACHE, include_ap=False):
    """Оценить пять гибридов с фиксированными весами на той же validation."""
    if set(data.queries['train']) & set(data.queries['val']):
        raise ValueError('Один Request_id присутствует в двух сплитах')
    val_labels = {key: {api: rel for api, rel in data.qrels['val'].get(key, {}).items() if rel > 0}
                  for key in data.queries['val']}
    if not any(val_labels.values()):
        raise ValueError('В validation нет запросов с позитивами')
    evaluation_data = Dataset(data.corpus, data.queries, {**data.qrels, 'val': val_labels})
    winners = best.sort_values([*SELECTION, 'trial_id'], ascending=[False, False, False, True])
    by_id = {trial.trial_id: trial for trial in trials}
    bge_rows = winners[winners['model'].isin(BGE_MODELS)]
    cf_rows = winners[winners['model'].isin(CF_MODELS)].drop_duplicates('model').set_index('model')
    missing = [name for name in CF_MODELS if name not in cf_rows.index]
    if bge_rows.empty or missing:
        unavailable = (['BGE'] if bge_rows.empty else []) + missing
        raise ValueError(f'Нет допустимых победителей на validation для {", ".join(unavailable)}')
    bge_trial = by_id[bge_rows.iloc[0]['trial_id']]
    cf_trials = {name: by_id[cf_rows.loc[name, 'trial_id']] for name in CF_MODELS}
    history = {api for links in data.qrels['train'].values() for api, rel in links.items() if rel > 0}
    train_corpus = {api: data.corpus[api] for api in sorted(history)}
    encoders, fitted, timings = {}, {}, []
    checkpoint_key = CachedEncoder.checkpoint_key(weights) if cache_dir is not None and weights is not None else None
    selected = [bge_trial, *cf_trials.values()]
    progress_bar = None
    if verbose:
        from tqdm.auto import tqdm

        progress_bar = tqdm
    runs = (progress_bar(selected, desc='Обучение компонентов гибридов', unit='модель')
            if progress_bar is not None else nullcontext(selected))
    with _quiet_transformers(True), runs as components:
        for trial in components:
            start = perf_counter()
            inner = (_fit_progress(progress_bar, trial.model) if progress_bar is not None else nullcontext())
            with inner as progress:
                model = _fit(trial, train_corpus, data, weights, device, seed, encoders, progress,
                             cache_dir=cache_dir, checkpoint_key=checkpoint_key)
            timings.append({'model': trial.model, 'fit_s': perf_counter() - start,
                            'process_peak_rss_bytes': _rss_bytes()})
            if isinstance(model, CFBaseRanker):
                model.config.update(trial.inference_config)
            fitted[trial.model] = model

    bge = fitted[bge_trial.model]
    hybrids = {f'BGE + {name}': HybridRanker.from_fitted([bge, fitted[name]], component_weights)
               for name in CF_MODELS}
    directory = Path(output)
    directory.mkdir(parents=True)
    selection = dict(bge=bge_trial.trial_id, bge_model=bge_trial.model,
                     cf={name: trial.trial_id for name, trial in cf_trials.items()}, device=device,
                     component_weights=list(component_weights), seed=seed, bootstrap_seed=bootstrap_seed,
                     split='val', score_combination='weighted_sum')
    (directory / 'selection.json').write_text(_json(selection) + '\n', encoding='utf-8')
    pd.DataFrame(timings).to_csv(directory / 'fit_runtime.csv', index=False)
    curves = evaluate_suite({'BGE': bge, **hybrids}, evaluation_data, 'val', directory, history, bootstrap_seed)
    summary = curves[curves['k'].isin(CUTOFFS)].copy()
    if include_ap:
        ap_rows = []
        for row in pd.read_csv(directory / 'runtime.csv').itertuples(index=False):
            with np.load(directory / row.predictions, allow_pickle=False) as predictions:
                labels = [val_labels[int(key)] for key in predictions['request_ids']]
                ap = _mean_ap(predictions['ranked_api_ids'], labels)
            ap_rows.extend((row.model, 'AP', k, value) for k, value in zip(CUTOFFS, ap, strict=True))
        summary = pd.concat([summary, pd.DataFrame(ap_rows, columns=['model', 'metric', 'k', 'value'])],
                            ignore_index=True)
    summary.to_csv(directory / 'metrics.csv', index=False)
    return summary



def run_extension(data, trials, targets, run_root, *, weights, device, dataset_name='ToolLens',
                  source_name='ToolLens', validation_dirs=('validation',), transfer_dirs=('transfer',),
                  winners_only=True, filter_duplicates=True, duplicate_threshold=.9, **options):
    """Добавить результаты в новый подкаталог запуска и вернуть путь и обе таблицы."""
    from uuid import uuid4

    root = Path(run_root)
    previous = sorted(root.glob('extension_*'))
    extension = root / f'extension_{uuid4().hex}'
    extension.mkdir()
    trials = list(trials)
    validation_dirs = [root / path for path in validation_dirs]
    transfer_dirs = [root / path for path in transfer_dirs]
    validation_dirs.extend(path / 'validation' for path in previous)
    transfer_dirs.extend(path / 'transfer' for path in previous)
    transfer_dirs.append(root / ('in_domain' if dataset_name == source_name else f'transfer/{dataset_name}'))
    common = dict(weights=weights, device=device, **options)
    validation = run_grid(data, trials, extension / 'validation', resume_from=validation_dirs, **common)
    results = run_transfer(
        data, trials, validation, targets, extension / 'transfer', hybrid_selection=None,
        winners_only=winners_only, dataset_name=dataset_name, source_name=source_name,
        filter_duplicates=filter_duplicates, duplicate_threshold=duplicate_threshold,
        resume_from=[extension / 'validation', *validation_dirs, *transfer_dirs], **common)
    from experiments.search_plots import save_best_plot, save_search_plots

    source = f'{source_name} validation'
    plots = extension / 'plots'
    save_search_plots(validation, pd.DataFrame(columns=['model']), plots / source_name / 'validation',
                      context=source, semantic_model='BGE', validation_source=source)
    for name, result in results.items():
        directory = plots / dataset_name / name
        context = f'{dataset_name} {name}'
        if winners_only:
            directory.mkdir(parents=True)
            save_best_plot(result['best'], directory / 'best.png', context=context,
                           validation_source=source)
        else:
            save_search_plots(result, result['hybrids'], directory, context=context,
                              semantic_model='BGE', validation_source=source)
    return extension, validation, results

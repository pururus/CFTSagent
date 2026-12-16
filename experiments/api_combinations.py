"""Эксперимент 4. Знакомые и новые комбинации известных API на ToolBench G3."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from experiments.cf_experiment_data import TABLES
from experiments.dataset_io import CachedEncoder, Dataset, load_dataset
from experiments.evaluation import CUTOFFS, METRICS, curve_frame, evaluate_suite, metric_matrix
from experiments.hyperparameter_search import FACTORIES, _duplicate_groups
from experiments.model_suite import ModelSpec, resolve_device, train_suite
from experiments.reporting import plot_metrics
from experiments.workflow import dataset_record, file_digest, write_json
from rankers.hybrid import HybridRanker


CF_MODELS = ('Query-KNN CF', 'Family CF', 'Projected CF')
RATIOS = (1.1, 1.25, 1.5, 2.0)
SOURCE = 'ToolBench-G3'


def describe_split(data, split, threshold=.9):
    """Точное совпадение множества. Для validation не читаем тексты и метки test."""
    train = [frozenset(links) for links in data.qrels['train'].values()]
    seen = set(train)
    popularity = Counter(api for items in train for api in items)
    earlier = dict(data.queries['train'])
    if split == 'test':
        earlier.update(data.queries['val'])
    queries = {**earlier, **data.queries[split]}
    if len(queries) != len(earlier) + len(data.queries[split]):
        raise ValueError('Пересекаются идентификаторы сплитов')
    groups = dict(zip(sorted(queries), _duplicate_groups(queries, threshold), strict=True))
    previous = {groups[q] for q in earlier}
    used = set()
    rows = []
    for q in sorted(data.queries[split]):
        items = frozenset(data.qrels[split][q])
        freq = sorted(popularity[t] for t in items)
        label = 'Seen' if items in seen else 'Unseen'
        reason = ''
        if len(items) < 2:
            reason = 'no_positive' if not items else 'single_api'
        elif not freq[0]:
            reason = 'cold_api'
        elif groups[q] in previous:
            reason = 'overlap_previous_split'
        elif groups[q] in used:
            reason = 'duplicate_in_split'
        else:
            used.add(groups[q])
        rows.append(dict(Request_id=q, group_id=groups[q], size=len(items), group=label,
                         exclusion=reason, api_ids=sorted(items), frequencies=freq))
    return pd.DataFrame(rows)


def match_pairs(eligible, ratio):
    """Максимум пар без повторений, затем минимум суммы расстояний внутри пар."""
    if ratio < 1:
        raise ValueError('Отношение частот должно быть не меньше единицы')
    pairs = []
    for size, rows in eligible.groupby('size'):
        seen = rows[rows.group == 'Seen']
        unseen = rows[rows.group == 'Unseen']
        if seen.empty or unseen.empty:
            continue
        x = np.log(unseen.frequencies.tolist())
        y = np.log(seen.frequencies.tolist())
        dist = cdist(x, y, metric='chebyshev')
        limit = np.log(ratio) + 1e-12
        # Один пропуск дороже суммы расстояний любого допустимого сопоставления.
        penalty = 1 + min(dist.shape) * limit
        costs = np.where(dist <= limit, dist, np.inf)
        dummy = np.full((len(unseen), len(unseen)), penalty)
        left, right = linear_sum_assignment(np.column_stack([costs, dummy]))
        for i, j in zip(left, right):
            if j < len(seen):
                pairs.append((size, seen.Request_id.iat[j], unseen.Request_id.iat[i],
                              dist[i, j], np.exp(dist[i, j])))
    return pd.DataFrame(pairs, columns=['size', 'seen_id', 'unseen_id', 'distance', 'max_ratio'])


def balance_table(eligible, pairs):
    """Сравнить частоты на каждой позиции. Масштаб для SMD фиксируем до matching."""
    records = []
    for size, part in eligible.groupby('size'):
        matched = pairs[pairs['size'] == size]
        if matched.empty:
            continue
        freq = part.set_index('Request_id').frequencies
        before = [np.array(part.loc[part.group == g, 'frequencies'].tolist()) for g in ('Seen', 'Unseen')]
        after = [np.array(freq.loc[matched[col]].tolist()) for col in ('seen_id', 'unseen_id')]
        scale = np.sqrt(sum(np.log(x).var(axis=0) for x in before) / 2)
        for stage, (x, y) in [('before', before), ('after', after)]:
            gap = np.log(x).mean(axis=0) - np.log(y).mean(axis=0)
            for i in range(size):
                records.append(dict(size=size, position=i+1, stage=stage,
                                    seen_mean=x[:, i].mean(), unseen_mean=y[:, i].mean(),
                                    log_smd=gap[i] / scale[i] if scale[i] else 0.))
    return pd.DataFrame(records)


def select_ratio(validation):
    """Самый строгий порог с покрытием Unseen от 90% и максимальным |SMD| до 0.1."""
    rows = []
    total = (validation.group == 'Unseen').sum()
    if not total:
        raise ValueError('На validation нет Unseen')
    for ratio in RATIOS:
        pairs = match_pairs(validation, ratio)
        if pairs.empty or pairs['size'].nunique() != validation['size'].nunique():
            continue
        balance = balance_table(validation, pairs)
        worst = balance.loc[balance.stage == 'after', 'log_smd'].abs().max()
        rows.append(dict(ratio=ratio, pairs=len(pairs), unseen_coverage=len(pairs)/total,
                         max_abs_smd=worst))
    grid = pd.DataFrame(rows)
    if grid.empty:
        raise ValueError('Ни один порог не даёт пар для всех размеров на validation')
    covered = grid[grid.unseen_coverage >= .9]
    good = covered[covered.max_abs_smd <= .1]
    if not good.empty:
        winner = good.ratio.idxmin()
    elif not covered.empty:
        winner = covered.max_abs_smd.idxmin()
    else:
        winner = grid.unseen_coverage.idxmax()
    grid['selected'] = grid.index == winner
    return float(grid.loc[winner, 'ratio']), grid


def load_selection(directory, data, device):
    """Взять зафиксированные на validation параметры и проверить состав данных."""
    validation = directory / 'validation'
    for split, queries in data.queries.items():
        path = directory / 'in_domain/test' if split == 'test' else validation
        split_ids = pd.read_csv(path / 'split_ids.csv')
        if sorted(queries) != sorted(split_ids.loc[split_ids.split == split, 'Request_id']):
            raise ValueError(f'Изменился состав {split}')
        if sorted(data.corpus) != sorted(pd.read_csv(path / 'candidate_ids.csv').API_id):
            raise ValueError(f'Изменился каталог {path}')

    configs = json.loads((validation / 'best_configs.json').read_text())
    hybrid = json.loads((validation / 'hybrids/selection.json').read_text())
    semantic = hybrid['bge_model']
    component_ids = {semantic: hybrid['bge'], **hybrid['cf']}
    for name in (semantic, *CF_MODELS):
        if configs[name]['trial_id'] != component_ids[name]:
            raise ValueError(f'{name}: компонент гибрида не совпадает с победителем validation')

    specs = {}
    for name in ('BGE', 'Projected BGE', *CF_MODELS):
        trial = configs[name]
        config = {**trial['fit_config'], **trial['inference_config'], 'device': device}
        if name != 'BGE':
            config['seed'] = hybrid['seed']
        if name in CF_MODELS:
            config['encoder_device'] = device
        specs[name] = ModelSpec(FACTORIES[trial['base_model']], config)
    return specs, {name: configs[name] for name in specs}, hybrid


def fit_and_score(data, directory, cf_run, api_format, weights, cache_dir, device, folder, seed):
    """Один раз обучить на полном train и получить выдачи для общего test."""
    source = SOURCE
    specs, configs, hybrid = load_selection(Path(cf_run) / api_format / source, data, device)
    lengths = {spec.config['max_length'] for spec in specs.values()}
    if len(lengths) != 1:
        raise ValueError('Моделям нужны разные настройки энкодера')
    checkpoint = CachedEncoder.checkpoint_key(weights)
    encoder = CachedEncoder.from_local(weights, device=device, max_length=lengths.pop(),
                                       cache_dir=cache_dir, checkpoint_key=checkpoint)
    train = Dataset(data.corpus, {'train': data.queries['train']}, {'train': data.qrels['train']})
    test = Dataset(data.corpus, {'test': data.queries['test']}, {'test': data.qrels['test']})
    dataset_record(data, folder)
    print(f'{source}: обучение на {len(train.queries["train"])} запросах', flush=True)
    models, timing = train_suite(train, encoder, specs)
    timing.to_csv(folder / 'fit_runtime.csv', index=False)
    semantic = hybrid['bge_model']
    for name in CF_MODELS:
        models[f'{semantic} + {name}'] = HybridRanker.from_fitted(
            [models[semantic], models[name]], hybrid['component_weights'])

    known = {api for links in train.qrels['train'].values() for api in links}
    overall = folder / 'overall'
    print(f'{source}: оценка на {len(test.queries["test"])} запросах', flush=True)
    curves = evaluate_suite(models, test, 'test', overall, known, seed)
    curves.to_csv(overall / 'curves.csv', index=False)
    groups = pd.read_csv(overall / 'coverage_by_query.csv')
    ids = sorted(test.queries['test'])
    labels = [set(test.qrels['test'][i]) for i in ids]
    if groups.Request_id.tolist() != ids or groups.positives.tolist() != list(map(len, labels)):
        raise ValueError('Группы запросов не соответствуют разметке test')
    scores = {}
    for row in pd.read_csv(overall / 'runtime.csv').itertuples():
        with np.load(overall / row.predictions, allow_pickle=False) as pred:
            if not np.array_equal(pred['request_ids'], ids):
                raise ValueError(f'{row.model}: изменился порядок запросов')
            scores[row.model] = metric_matrix(pred['ranked_api_ids'], labels)
    metadata = dict(source=source, api_format=api_format, cf_run=Path(cf_run).name,
                    model_configs=configs, seed=hybrid['seed'], device=device,
                    hybrid_base=semantic, hybrid_weights=hybrid['component_weights'],
                    checkpoint_key=checkpoint, excluded_no_positive=int((groups.positives == 0).sum()),
                    catalogue_size=len(data.corpus),
                    data_hashes={name: file_digest(directory / name) for name in TABLES})
    return scores, metadata


def matched_metrics(scores, test_ids, pairs, semantic, seed, repetitions):
    """Бутстрап целых пар. Порядок групп в массивах — Seen, Unseen."""
    positions = pd.Index(test_ids).get_indexer(pairs[['seen_id', 'unseen_id']].to_numpy().ravel())
    if (positions < 0).any() or len(set(positions)) != 2 * len(pairs) or pairs.empty:
        raise ValueError('Нужны непустые пары разных тестовых запросов без повторений')
    indices = positions.reshape(-1, 2)
    models = list(scores)
    values = np.stack([scores[name][indices] for name in models], axis=2)
    if not np.isfinite(values).all():
        raise ValueError('Некорректная метрика в сопоставленных парах')
    curves = []
    for side, label in enumerate(('Seen', 'Unseen')):
        for i, name in enumerate(models):
            curve = curve_frame(name, values[:, side, i].mean(axis=0))
            curves.append(curve.assign(group=label, queries=len(pairs)))

    # Размеры массива: пара, группа, модель, метрика, K.
    point = values[..., np.array(CUTOFFS)-1]
    n = len(pairs)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
    draws = np.einsum('bn,n...->b...', counts / n, point)
    means = point.mean(axis=0)
    intervals = np.quantile(draws, [.025, .975], axis=0)
    metrics, effects = [], []
    for im, metric in enumerate(METRICS):
        for ik, k in enumerate(CUTOFFS):
            for side, label in enumerate(('Seen', 'Unseen')):
                for i, name in enumerate(models):
                    low, high = intervals[:, side, i, im, ik]
                    metrics.append(dict(group=label, queries=n, model=name, metric=metric, k=k,
                                        mean=means[side, i, im, ik], low=low, high=high))
            ref = models.index(semantic)
            for cf in CF_MODELS:
                name = f'{semantic} + {cf}'
                i = models.index(name)
                gain = means[:, i, im, ik] - means[:, ref, im, ik]
                boot = draws[:, :, i, im, ik] - draws[:, :, ref, im, ik]
                row = dict(model=name, reference=semantic, metric=metric, k=k, pairs=n)
                for key, value, sample in [('seen', gain[0], boot[:, 0]),
                                           ('unseen', gain[1], boot[:, 1]),
                                           ('gap', gain[0]-gain[1], boot[:, 0]-boot[:, 1])]:
                    row[key] = value
                    row[key+'_low'], row[key+'_high'] = np.quantile(sample, [.025, .975])
                effects.append(row)
    return pd.concat(curves, ignore_index=True), pd.DataFrame(metrics), pd.DataFrame(effects)


def prepare_pairs(data, output):
    val = describe_split(data, 'val')
    val_ok = val[val.exclusion == '']
    ratio, grid = select_ratio(val_ok)
    validation = output / 'validation'
    validation.mkdir(parents=True)
    grid.to_csv(validation / 'thresholds.csv', index=False)
    val.to_csv(validation / 'queries.csv', index=False)
    val_pairs = match_pairs(val_ok, ratio)
    val_pairs.to_csv(validation / 'pairs.csv', index=False)
    balance_table(val_ok, val_pairs).to_csv(validation / 'balance.csv', index=False)

    test = describe_split(data, 'test')
    eligible = test[test.exclusion == '']
    pairs = match_pairs(eligible, ratio)
    if pairs.empty:
        raise ValueError('На test нет пар для зафиксированного порога')
    balance = balance_table(eligible, pairs)
    test['matched'] = test.Request_id.isin(pd.concat([pairs.seen_id, pairs.unseen_id]))
    counts = test[test.exclusion == ''].groupby(['size','group']).matched.agg(
        eligible='size', matched='sum').reset_index()
    counts['unmatched'] = counts.eligible - counts.matched
    test.to_csv(output / 'queries.csv', index=False)
    counts.to_csv(output / 'counts.csv', index=False)
    balance.to_csv(output / 'balance.csv', index=False)
    pairs.to_csv(output / 'pairs.csv', index=False)
    print(f'Порог {ratio}, пар на test: {len(pairs)}', flush=True)
    return ratio, pairs, balance


def plot_comparison(output, balance, effects):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for stage, label in [('before', 'До'), ('after', 'После')]:
        values = balance[balance.stage == stage]
        ticks = [f'{r.size}/{r.position}' for r in values.itertuples()]
        axes[0].plot(ticks, values.log_smd.abs(), 'o-', label=label)
    axes[0].axhline(.1, color='gray', ls=':')
    axes[0].set(xlabel='Число API / позиция по возрастанию частоты',
                ylabel='|SMD| логарифма частоты', title='Баланс популярности')
    axes[0].legend()
    rows = effects[(effects.k == 10) & (effects.metric == 'FullCoverage')]
    for j, (field, label, color) in enumerate([('seen', 'Seen', '#326BA8'),
                                                ('unseen', 'Unseen', '#C95631'),
                                                ('gap', 'Seen − Unseen', '#246D52')]):
        x = np.arange(len(rows)) + (j-1)*.19
        axes[1].vlines(x, rows[field+'_low']*100, rows[field+'_high']*100, color=color, lw=2)
        axes[1].scatter(x, rows[field]*100, color=color, label=label, s=30)
    axes[1].axhline(0, color='gray', ls=':')
    axes[1].set_xticks(range(len(rows)), CF_MODELS)
    axes[1].set(title='Вклад CF в гибрид · FullCoverage@10', ylabel='Разность, п. п. (95% ДИ)')
    axes[1].legend(fontsize=8, loc='best')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=160)
    plt.close(fig)


def run_combinations(root, *, cf_run, weights, cache_dir=None, api_format='full',
                     device='auto', bootstrap_seed=68, repetitions=1000):
    started = perf_counter()
    root = Path(root)
    directory = root / 'data/ToolBench/processed' / api_format / 'G3'
    data = load_dataset(directory)
    run_id = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}'
    output = root / 'output/api_combinations' / run_id / api_format / SOURCE
    print(output, flush=True)
    ratio, pairs, balance = prepare_pairs(data, output)
    scores, meta = fit_and_score(data, directory, cf_run, api_format, weights, cache_dir,
                                 resolve_device(device), output, bootstrap_seed)
    curves, metrics, effects = matched_metrics(scores, sorted(data.queries['test']), pairs,
                                               meta['hybrid_base'], bootstrap_seed, repetitions)
    curves.to_csv(output / 'curves.csv', index=False)
    metrics.to_csv(output / 'metrics.csv', index=False)
    effects.to_csv(output / 'effects.csv', index=False)
    for group in ('Seen', 'Unseen'):
        plot_metrics(curves[curves.group == group], output / f'{group.lower()}_by_k.png',
                     context=f'{SOURCE} · {group} · {len(pairs)} запросов')
    plot_comparison(output, balance, effects)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta.update(ratio=ratio, duplicate_threshold=.9, pairs=len(pairs),
                bootstrap_seed=bootstrap_seed, bootstrap_repetitions=repetitions,
                seconds=perf_counter() - started,
                process_peak_rss_bytes=peak if sys.platform == 'darwin' else peak * 1024)
    write_json(output / 'protocol.json', meta)
    return output

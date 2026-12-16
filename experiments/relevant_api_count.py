"""Эксперимент 5. Качество поиска по точному числу релевантных API."""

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

from experiments.cf_experiment_data import SOURCES, TABLES
from experiments.dataset_io import CachedEncoder, Dataset, load_dataset
from experiments.evaluation import CUTOFFS, METRICS, curve_frame, evaluate_suite, metric_matrix, paired_intervals
from experiments.hyperparameter_search import FACTORIES
from experiments.model_suite import ModelSpec, resolve_device, train_suite
from experiments.reporting import plot_metrics
from experiments.workflow import dataset_record, file_digest, write_json
from rankers.hybrid import HybridRanker


CF_MODELS = ('Query-KNN CF', 'Family CF', 'Projected CF')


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


def fit_and_score(root, source, cf_run, api_format, weights, cache_dir, device, folder, seed):
    """Один раз обучить на полном train и получить выдачи для общего test."""
    location = next(loc for loc in SOURCES if loc.name.replace(' ', '-') == source)
    directory = location.directory(root, api_format)
    data = load_dataset(directory)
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
    active = groups.positives.gt(0).to_numpy()
    scores = {}
    for row in pd.read_csv(overall / 'runtime.csv').itertuples():
        with np.load(overall / row.predictions, allow_pickle=False) as pred:
            if not np.array_equal(pred['request_ids'], ids):
                raise ValueError(f'{row.model}: изменился порядок запросов')
            scores[row.model] = metric_matrix(pred['ranked_api_ids'], labels)[active]
    metadata = dict(source=source, api_format=api_format, cf_run=Path(cf_run).name,
                    model_configs=configs, seed=hybrid['seed'], device=device,
                    hybrid_base=semantic, hybrid_weights=hybrid['component_weights'],
                    checkpoint_key=checkpoint, excluded_no_positive=int((~active).sum()),
                    catalogue_size=len(data.corpus),
                    data_hashes={name: file_digest(directory / name) for name in TABLES})
    return groups, scores, metadata


def group_metrics(scores, seed, repetitions):
    """Одни и те же bootstrap-выборки запросов для всех пар внутри группы."""
    samples = {name: x[:, :, np.array(CUTOFFS) - 1] for name, x in scores.items()}
    models = list(samples)
    pairs = []
    for i, reference in enumerate(models[:-1]):
        intervals = paired_intervals(samples, seed=seed, repetitions=repetitions,
                                     reference=reference)
        if i == 0:
            metrics = intervals[['model', 'metric', 'k', 'mean', 'low', 'high']].copy()
        pairs.append(intervals[intervals.model.isin(models[i+1:])])
    columns = ['model', 'reference', 'metric', 'k', 'delta', 'delta_low', 'delta_high']
    return metrics, pd.concat(pairs, ignore_index=True)[columns]


def plot_counts(metrics, counts, source, path):
    fig, axes = plt.subplots(len(METRICS), len(CUTOFFS), figsize=(15, 9), sharex=True, sharey=True)
    ticks = [f'{n} API\n{size} запр.' for n, size in counts.items()]
    for row, metric in enumerate(METRICS):
        for col, k in enumerate(CUTOFFS):
            ax = axes[row, col]
            rows = metrics[(metrics.metric == metric) & (metrics.k == k)]
            for i, (name, part) in enumerate(rows.groupby('model', sort=False)):
                ax.plot(part.positives, 100 * part['mean'], marker='o', ms=4, label=name,
                        linestyle='--' if ' + ' in name else '-', color=plt.get_cmap('tab10')(i))
            if metric == 'FullCoverage' and max(counts) > k:
                ax.axvspan(k + .5, max(counts) + .25, color='0.92', zorder=0)
                ax.text(max(counts), 48, 'K < число API', ha='center', rotation=90, fontsize=9)
            ax.set(ylim=(-3, 104), xticks=list(counts), xticklabels=ticks)
            ax.grid(alpha=.22)
            if col == 0:
                ax.set_ylabel(metric + ', %')
            if row == 0:
                ax.set_title(f'K = {k}')
    fig.suptitle(f'{source}  ·  Качество поиска по числу релевантных API', fontsize=15)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_api_count(root, *, cf_run, weights, cache_dir=None, device='auto',
                  sources=('ToolBench-G3', 'ToolLens'),
                  api_format='full', seed=68, repetitions=1000):
    root = Path(root)
    device = resolve_device(device)
    run_id = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}'
    output = root / 'output/relevant_api_count' / run_id / api_format
    tables = {'groups': [], 'metrics': [], 'paired_intervals': [], 'curves': []}
    for source in sources:
        started = perf_counter()
        folder = output / source
        folder.mkdir(parents=True)
        groups, scores, meta = fit_and_score(root, source, cf_run, api_format, weights,
                                             cache_dir, device, folder, seed)
        active = groups.loc[groups.positives > 0].reset_index(drop=True)
        counts = {}
        frames = []
        for n, rows in active.groupby('positives'):
            counts[n] = len(rows)
            block = {name: x[rows.index] for name, x in scores.items()}
            coverage = dict(dataset=source, positives=n, queries=len(rows),
                            in_catalogue=rows.in_catalogue.mean() / n,
                            in_train_history=rows.in_train_history.mean() / n)
            tables['groups'].append(coverage)
            metrics, pairs = group_metrics(block, seed, repetitions)
            curves = pd.concat([curve_frame(name, x.mean(axis=0)) for name, x in block.items()],
                               ignore_index=True)
            plot_metrics(curves, folder / f'api_{n}_by_k.png',
                         context=f'{source}  ·  Релевантных API: {n}  ·  Запросов: {len(rows)}')
            for key, frame in [('metrics', metrics), ('paired_intervals', pairs), ('curves', curves)]:
                frame.insert(0, 'queries', len(rows))
                frame.insert(0, 'positives', n)
                frame.insert(0, 'dataset', source)
                frame['fc_impossible'] = (frame.metric == 'FullCoverage') & (frame.k < n)
                tables[key].append(frame)
            frames.append(metrics)
        plot_counts(pd.concat(frames), counts, source, folder / 'by_api_count.png')
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        meta.update(bootstrap_seed=seed, bootstrap_repetitions=repetitions,
                    seconds=perf_counter() - started,
                    process_peak_rss_bytes=peak if sys.platform == 'darwin' else peak * 1024)
        write_json(folder / 'protocol.json', meta)
        print(f'{source}: {len(active)} запросов, {len(scores)} моделей, {counts}', flush=True)

    tables['groups'] = pd.DataFrame(tables['groups'])
    for name in ('metrics', 'paired_intervals', 'curves'):
        tables[name] = pd.concat(tables[name], ignore_index=True)
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=False)
    print(output)
    return output, tables

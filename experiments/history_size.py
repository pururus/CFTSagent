"""Влияние размера истории на ранжирование API при фиксированном выборе на validation."""

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.cf_experiment_data import SOURCES, TABLES
from experiments.dataset_io import CachedEncoder, Dataset, load_dataset
from experiments.evaluation import CUTOFFS, METRICS, evaluate_suite
from experiments.hyperparameter_search import FACTORIES, _duplicate_groups
from experiments.model_suite import ModelSpec, resolve_device, train_suite
from experiments.reporting import plot_metrics
from experiments.workflow import dataset_record, file_digest, write_json
from rankers.hybrid import HybridRanker


CF_MODELS = ('Query-KNN CF', 'Family CF', 'Projected CF')
BASE_MODELS = ('BGE', 'Projected BGE', *CF_MODELS)


def history_order(data, seed, threshold=.9):
    """Перемешать группы близких train-запросов один раз для всех долей и моделей."""
    queries = {}
    for split, part in data.queries.items():
        if queries.keys() & part.keys():
            raise ValueError(f'В {split} есть Request_id из другого сплита')
        queries.update(part)
    train = data.queries['train']
    train_groups = defaultdict(list)
    for key, group in zip(sorted(train), _duplicate_groups(train, threshold), strict=True):
        train_groups[group].append(key)

    rng = np.random.default_rng(seed)
    rows = []
    for group in rng.permutation(sorted(train_groups)):
        members = train_groups[group]
        end = len(rows) + len(members)
        for key in members:
            rows.append((key, len(rows) + 1, group, end))
    order = pd.DataFrame(rows, columns=['Request_id', 'history_rank', 'group_id', 'group_end'])
    # Аудит всех сплитов отдельно: тексты val и test не влияют на порядок train.
    groups = dict(zip(sorted(queries), _duplicate_groups(queries, threshold), strict=True))
    order['audit_group'] = order.Request_id.map(groups)
    for split in ('val', 'test'):
        other_groups = {groups[key] for key in data.queries[split]}
        order[f'overlaps_{split}'] = order.audit_group.isin(other_groups)
    return order


def history_subset(data, order, fraction):
    """Расширить префикс до конца группы и забрать все связи выбранных запросов."""
    target = math.ceil(fraction * len(order))
    size = int(order.iloc[target - 1].group_end)
    ids = sorted(order.Request_id.iloc[:size].tolist())
    queries = {key: data.queries['train'][key] for key in ids}
    qrels = {key: data.qrels['train'][key] for key in ids}
    return Dataset(data.corpus, {'train': queries}, {'train': qrels})


def load_selection(directory, data):
    """Проверить сплиты и каталог, прочитать зафиксированные конфигурации и веса."""
    validation = directory / 'validation'
    split_ids = pd.read_csv(validation / 'split_ids.csv')
    test_ids = pd.read_csv(directory / 'in_domain/test/split_ids.csv')
    for split, queries in data.queries.items():
        table = test_ids if split == 'test' else split_ids
        if sorted(table.loc[table.split == split, 'Request_id']) != sorted(queries):
            raise ValueError(f'Состав {split} отличается от исходного эксперимента')
    if sorted(pd.read_csv(validation / 'candidate_ids.csv').API_id) != sorted(data.corpus):
        raise ValueError('Каталог API отличается от исходного эксперимента')

    configs = json.loads((validation / 'best_configs.json').read_text(encoding='utf-8'))
    hybrid = json.loads((validation / 'hybrids/selection.json').read_text(encoding='utf-8'))
    selected = {name: configs[name] for name in BASE_MODELS}
    components = {hybrid['bge_model']: hybrid['bge'], **hybrid['cf']}
    for name in (hybrid['bge_model'], *CF_MODELS):
        if components[name] != selected[name]['trial_id']:
            raise ValueError(f'{name}: компонент гибрида отличается от победителя validation')
    return selected, hybrid


def model_specs(configs, device, seed):
    specs = {}
    for name, trial in configs.items():
        config = {**trial['fit_config'], **trial['inference_config'], 'device': device}
        if name != 'BGE':
            config['seed'] = seed
        if name in CF_MODELS:
            config['encoder_device'] = device
        specs[name] = ModelSpec(FACTORIES[trial['base_model']], config)
    return specs


def evaluate_fraction(train, test, specs, hybrid, encoder, directory, bootstrap_seed):
    history = {api for links in train.qrels['train'].values() for api in links}
    models, timings = train_suite(train, encoder, specs)
    timings.to_csv(directory / 'fit_runtime.csv', index=False)
    semantic = hybrid['bge_model']
    controls = {}
    for name in CF_MODELS:
        label = f'{semantic} + {name}'
        models[label] = HybridRanker.from_fitted([models[semantic], models[name]],
                                                 hybrid['component_weights'])
        controls[label] = semantic

    curves = evaluate_suite(models, test, 'test', directory, history, bootstrap_seed,
                            paired_controls=controls)
    curves.to_csv(directory / 'curves.csv', index=False)
    return curves


def plot_history(metrics, coverage, output, k=10):
    """Сравнение моделей и покрытие размеченных API при разных объёмах истории."""
    selected = metrics[metrics.k == k]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, metric in zip(axes.flat, METRICS):
        for name, rows in selected[selected.metric == metric].groupby('model', sort=False):
            ax.plot(rows.fraction, 100 * rows.value, marker='o', label=name)
        ax.set_title(f'{metric}@{k}, %')
    axes[1, 1].plot(coverage.fraction, 100 * coverage.in_train_history_macro,
                    marker='o', color='black')
    axes[1, 1].set_title('Доля релевантных API с историей, %')
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.set_xticks(coverage.fraction, [f'{f:.3g}%' for f in coverage.fraction * 100])
        ax.grid(alpha=.25)
    for ax in axes[1]:
        ax.set_xlabel('Доля train')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(output / 'history.png', dpi=150)
    plt.close(fig)


def new_history_run_id():
    return f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}'


def run_history_size(root, *, cf_run, weights, source='ToolBench-G3', api_format='full',
                     fractions=(.01, .05, .2, 1.), seed=67, bootstrap_seed=68,
                     device='auto', cache_dir=None, output_root=None, run_id=None):
    """Обучить победителей validation заново на каждом префиксе общей истории."""
    root = Path(root)
    fractions = list(fractions)
    if not fractions or any(not 0 < f <= 1 for f in fractions) or fractions != sorted(set(fractions)):
        raise ValueError('Нужны возрастающие доли в диапазоне (0, 1]')
    sources = {location.name.replace(' ', '-'): location for location in SOURCES}
    location = sources[source]
    directory = location.directory(root, api_format)
    selection_dir = Path(cf_run) / api_format / source
    data = load_dataset(directory)
    configs, hybrid = load_selection(selection_dir, data)
    device = resolve_device(device)
    specs = model_specs(configs, device, seed)
    lengths = {spec.config['max_length'] for spec in specs.values()}
    if len(lengths) != 1:
        raise ValueError('Для общего кэша требуется одинаковая длина входа энкодера')
    checkpoint = CachedEncoder.checkpoint_key(weights)
    encoder = CachedEncoder.from_local(weights, device=device, max_length=lengths.pop(),
                                       cache_dir=cache_dir, checkpoint_key=checkpoint)
    order = history_order(data, seed)
    test = Dataset(data.corpus, {'test': data.queries['test']}, {'test': data.qrels['test']})
    run_id = run_id or new_history_run_id()
    output = Path(output_root or root / 'output/history_size') / run_id / api_format / source
    output.mkdir(parents=True, exist_ok=False)
    dataset_record(data, output)
    order.to_csv(output / 'history_order.csv', index=False)
    write_json(output / 'protocol.json', dict(
        source=source, api_format=api_format, fractions=fractions, seed=seed,
        bootstrap_seed=bootstrap_seed, bootstrap_repetitions=1000, device=device,
        checkpoint_key=checkpoint, selection_dir=str(selection_dir), models=configs,
        hybrid_base=hybrid['bge_model'], hybrid_weights=hybrid['component_weights'],
        duplicate_threshold=.9,
        data_hashes={name: file_digest(directory / name) for name in TABLES}))
    print(f'Результаты: {output}', flush=True)

    # Эмбеддинги тестовых текстов общие для всех долей. Разметка в энкодер не поступает.
    for prefix in sorted({spec.config['query_instruction'] for spec in specs.values()}):
        encoder.encode([prefix + text for text in test.queries['test'].values()])

    tables, reports = [], []
    for fraction in fractions:
        train = history_subset(data, order, fraction)
        size = len(train.queries['train'])
        print(f'{fraction:.2%} истории: {size} запросов', flush=True)
        folder = output / f'history_{float(fraction)}'
        folder.mkdir()
        started = perf_counter()
        curves = evaluate_fraction(train, test, specs, hybrid, encoder, folder, bootstrap_seed)
        elapsed = perf_counter() - started
        metrics = curves.loc[curves.k.isin(CUTOFFS)].copy()
        metrics.to_csv(folder / 'metrics.csv', index=False)
        context = f'{location.name} · {api_format} · {100 * fraction:g}% train · {size} запросов'
        plot_metrics(curves, folder / 'metrics_by_k.png', context=context)
        overlap = order.iloc[:size]
        coverage = pd.read_csv(folder / 'coverage.csv').to_dict('records')[0]
        reports.append(dict(fraction=fraction, train_queries=size, **coverage,
                            groups_also_in_test=overlap.loc[overlap.overlaps_test, 'audit_group'].nunique(),
                            groups_also_in_val=overlap.loc[overlap.overlaps_val, 'audit_group'].nunique(),
                            seconds=elapsed))
        tables.append(metrics.assign(fraction=fraction, train_queries=size))
    summary = pd.concat(tables, ignore_index=True)
    coverage = pd.DataFrame(reports)
    coverage.to_csv(output / 'coverage_summary.csv', index=False)
    plot_history(summary, coverage, output)
    summary.to_csv(output / 'summary.csv', index=False)
    return output, summary, coverage

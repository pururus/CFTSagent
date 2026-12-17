"""Эксперимент 6. Холодный старт API внутри одного каталога."""

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.api_neighbors import NeighborSumRanker, prepare_api_neighbors
from experiments.cf_experiment_data import SOURCES, TABLES
from experiments.combined_v2 import MODELS, SEED, fit, model_instance, predict
from experiments.dataset_io import CachedEncoder, Dataset, load_dataset
from experiments.evaluation import CUTOFFS, METRICS, metric_matrix
from experiments.history_size import BASE_MODELS, CF_MODELS, model_specs, new_history_run_id
from experiments.model_suite import resolve_device, train_suite
from experiments.workflow import file_digest, write_json
from rankers.hybrid import HybridRanker


CF_RUN = Path('output/cf_experiments/20261202T214754Z_25d58862/full')
EXTRA_RUN = Path('output/history_size/20261216T175507Z_562bf7ed/full')
SPLIT_SEEDS = (67, 68, 69, 70, 71)
DATASETS = {loc.name.replace(' ', '-'): loc for loc in SOURCES}
PROJECTIONS = ('Query-KNN CF + API projection', 'Family CF + API projection')
NEIGHBORS = tuple(name + ' + API neighbors' for name in CF_MODELS)
KMAX = max(CUTOFFS)


@dataclass
class Split:
    held_out: set
    hidden: Dataset
    control: Dataset


def train_subset(data, ids):
    """Только train. В каталоге для fit и выбора негативов остаются API с историей."""
    links = {q: data.qrels['train'][q] for q in sorted(ids)}
    warm = sorted({t for items in links.values() for t in items})
    return Dataset({t: data.corpus[t] for t in warm},
                   {'train': {q: data.queries['train'][q] for q in links}},
                   {'train': links})


def make_split(data, fraction, seed):
    links = data.qrels['train']
    warm = sorted({t for items in links.values() for t in items})
    n = round(fraction * len(warm))
    if not 0 < n < len(warm):
        raise ValueError('Нужно скрыть хотя бы один API и оставить хотя бы один известный')
    rng = np.random.default_rng(seed)
    held = set(map(int, rng.choice(warm, n, replace=False)))
    keep = [q for q, items in links.items() if held.isdisjoint(items)]
    if not keep:
        raise ValueError('Удаление затронуло весь train')

    # Случайный контроль того же размера. Сначала резервируем примеры для целевых API.
    order = list(map(int, rng.permutation(sorted(links))))
    missing, reserved = held.copy(), set()
    for q in order:
        if not missing.isdisjoint(links[q]):
            reserved.add(q)
            missing.difference_update(links[q])
        if not missing:
            break
    if missing or len(reserved) > len(keep):
        raise ValueError('Не удалось сохранить историю всех выбранных API в контроле')
    rest = [q for q in order if q not in reserved]
    hidden = train_subset(data, keep)
    control = train_subset(data, reserved.union(rest[:len(keep) - len(reserved)]))
    if (len(hidden.queries['train']) != len(control.queries['train'])
            or not held.isdisjoint(hidden.corpus) or not held.issubset(control.corpus)):
        raise ValueError('Нарушена изоляция скрытых API или размер контроля')
    return Split(held, hidden, control)


def read_inputs(root, source):
    directory = DATASETS[source].directory(root, 'full')
    hashes = {file: file_digest(directory / file) for file in TABLES}
    prior = root / EXTRA_RUN / source
    if hashes != json.loads((prior / 'protocol.json').read_text())['data_hashes']:
        raise ValueError('Версия данных отличается от эксперимента 3')
    data = load_dataset(directory, splits=('train', 'test'))
    if data.queries['train'].keys() & data.queries['test'].keys():
        raise ValueError('Есть общие Request_id между train и test')
    if any(not items or not items.keys() <= data.corpus.keys()
           for part in data.qrels.values() for items in part.values()):
        raise ValueError('Пустая разметка или неизвестный API')
    return data, hashes


def settings(root, source):
    """Параметры фиксируются до разбиений. Не используем сохранённые факторы и выдачи."""
    validation = root / CF_RUN / source / 'validation'
    best = json.loads((validation / 'best_configs.json').read_text())
    hybrid = json.loads((validation / 'hybrids/selection.json').read_text())
    extra = json.loads((root / EXTRA_RUN / source / 'selected.json').read_text())
    return dict(base={m: best[m] for m in (*BASE_MODELS, *PROJECTIONS, *NEIGHBORS)},
                extra={m: extra[m]['config'] for m in MODELS},
                semantic=hybrid['bge_model'], weights=hybrid['component_weights'])


def model_names(config):
    hybrids = [config['semantic'] + ' + ' + m for m in CF_MODELS]
    return [*config['base'], *hybrids, *config['extra']]


def check_ranks(ranks, data):
    if (ranks.shape != (len(data.queries['test']), KMAX)
            or not np.isin(ranks, list(data.corpus)).all()
            or np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0)):
        raise ValueError('Неверные ID, повтор API или размер выдачи')


def run_arm(train, data, config, encoder, device, folder):
    """Обучить на сокращённом каталоге. Вернуть весь каталог только на инференсе."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / 'predictions.npz'
    if file.exists() and (folder / 'runtime.csv').exists():
        return
    specs = {}
    neighbors = {}
    for name, trial in config['base'].items():
        base = trial['base_model']
        options = dict(trial['inference_config'])
        if name in NEIGHBORS:
            neighbors[name] = (options.pop('api_neighbor_k'), options.pop('api_neighbor_weighting'))
        clean = dict(trial, inference_config=options)
        specs[name] = model_specs({base: clean}, device, SEED)[base]

    models, timing = train_suite(train, encoder, specs)
    seconds = dict(zip(timing.model, timing.fit_seconds))
    for name, (k, weighting) in neighbors.items():
        model = models[name]
        mapping = prepare_api_neighbors(model, train.corpus, data.corpus, k=k,
                                        use_raw_api_descriptions=True)
        models[name] = NeighborSumRanker(model, mapping, weighting=weighting)
    semantic = config['semantic']
    for name in CF_MODELS:
        key = semantic + ' + ' + name
        models[key] = HybridRanker.from_fitted([models[semantic], models[name]], config['weights'])
        seconds[key] = 0.

    rankings, runtime = [], []
    for name in model_names(config):
        if name in config['extra']:
            model = model_instance(name, config['extra'][name], encoder, device)
            start = perf_counter()
            fit(model, train)
            seconds[name] = perf_counter() - start
        else:
            model = models[name]
        start = perf_counter()
        ranks = predict(model, data, 'test')
        check_ranks(ranks, data)
        rankings.append(ranks)
        runtime.append(dict(model=name, fit_s=seconds[name], predict_s=perf_counter()-start))
        print(f'  {name}: {seconds[name]+runtime[-1]["predict_s"]:.1f} с', flush=True)
    pd.DataFrame(runtime).to_csv(folder / 'runtime.csv', index=False)
    tmp = file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, request_ids=sorted(data.queries['test']),
                        models=model_names(config), ranked_api_ids=np.stack(rankings))
    tmp.replace(file)


def save_split(data, split, folder):
    folder.mkdir(parents=True, exist_ok=True)
    ids = sorted(data.queries['train'])
    pd.DataFrame(dict(Request_id=ids, hidden=[q in split.hidden.queries['train'] for q in ids],
                      control=[q in split.control.queries['train'] for q in ids])).to_csv(
                          folder / 'train.csv', index=False)
    original = {t for items in data.qrels['train'].values() for t in items}
    rows = []
    for t in sorted(data.corpus):
        if t in split.held_out:
            status = 'held_out'
        elif t not in original:
            status = 'original_cold'
        elif t not in split.hidden.corpus:
            status = 'collateral'
        else:
            status = 'warm'
        rows.append((t, status, t in split.control.corpus))
    pd.DataFrame(rows, columns=['API_id', 'status', 'control_warm']).to_csv(
        folder / 'apis.csv', index=False)


def generate(root, output, weights, *, sources=('ToolBench-G3', 'ToolLens'), seeds=SPLIT_SEEDS,
             fraction=.1, device='cpu', cache_dir=None, control=True):
    """Один каталог output на протокол. Повторный запуск пропускает готовые выдачи."""
    root, output = Path(root), Path(output)
    if not seeds or len(set(seeds)) != len(seeds) or not sources or not 0 < fraction < 1:
        raise ValueError('Проверьте список датасетов, долю и уникальность seed')
    device = resolve_device(device)
    key = CachedEncoder.checkpoint_key(weights)
    encoder = CachedEncoder.from_local(weights, device=device, cache_dir=cache_dir, checkpoint_key=key)
    output.mkdir(parents=True, exist_ok=True)
    arms = ['hidden', 'control'] if control else ['hidden']
    for source in sources:
        data, hashes = read_inputs(root, source)
        config = settings(root, source)
        base = output / source
        base.mkdir(exist_ok=True)
        protocol = dict(source=source, api_format='full', seeds=list(seeds), fraction=fraction,
                        model_seed=SEED, arms=arms, device=device, checkpoint_key=key,
                        data_hashes=hashes, config=config, kmax=KMAX)
        manifest = base / 'protocol.json'
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise ValueError(f'Протокол изменился, выберите новую папку вместо {base}')
        write_json(manifest, protocol)
        for seed in seeds:
            split = make_split(data, fraction, seed)
            folder = base / f'seed_{seed}'
            save_split(data, split, folder)
            for arm in arms:
                train = getattr(split, arm)
                print(source, seed, arm, len(train.queries['train']), flush=True)
                run_arm(train, data, config, encoder, device, folder / arm)


def test_groups(data, split):
    """Фиксируем страты по hidden, чтобы контроль сравнивался на тех же парах."""
    ids = sorted(data.queries['test'])
    labels = [set(data.qrels['test'][q]) for q in ids]
    warm = [items.intersection(split.hidden.corpus) for items in labels]
    cold = [items & split.held_out for items in labels]
    unknown = [items - known for items, known in zip(labels, warm)]
    groups = np.array(['Warm' if not u else 'Mixed' if w else 'Cold'
                       for w, u in zip(warm, unknown)])
    queries = pd.DataFrame(dict(Request_id=ids, group=groups,
                                positives=list(map(len, labels)), warm=list(map(len, warm)),
                                held_out=list(map(len, cold)), without_history=list(map(len, unknown))))
    return queries, labels, cold, warm, unknown


def api_recall(ranks, cold):
    """Усреднение сначала по запросам одного API, затем по целевым API."""
    pairs = [(q, t) for q, items in enumerate(cold) for t in sorted(items)]
    if not pairs:
        raise ValueError('В test нет релевантных скрытых API для этого seed')
    rows, apis = np.array(pairs).T
    hits = (ranks[rows] == apis[:, None]).cumsum(axis=1)
    ids, inverse, counts = np.unique(apis, return_inverse=True, return_counts=True)
    total = np.zeros((len(ids), KMAX))
    np.add.at(total, inverse, hits)
    values = total / counts[:, None]
    table = pd.DataFrame({'API_id': ids, 'queries': counts})
    for k in CUTOFFS:
        table[f'Recall@{k}'] = values[:, k-1]
    return values.mean(axis=0), table


def score_arm(folder, data, config, groups):
    queries, labels, cold, warm, unknown = groups
    rows, by_api, target = [], [], {}

    def add(metric, values, n):
        rows.extend((name, metric, k, v, n) for k, v in enumerate(values, 1))

    with np.load(folder / 'predictions.npz', allow_pickle=False) as saved:
        if (not np.array_equal(saved['request_ids'], queries.Request_id)
                or saved['models'].tolist() != model_names(config)):
            raise ValueError(f'Не совпали запросы или модели в {folder}')
        for name, ranks in zip(saved['models'].tolist(), saved['ranked_api_ids'], strict=True):
            check_ranks(ranks, data)
            scores = metric_matrix(ranks, labels)
            for metric, series in zip(METRICS, scores.mean(axis=0)):
                add(metric, series, len(labels))
            for group in ('Warm', 'Mixed', 'Cold'):
                mask = queries.group.to_numpy() == group
                if mask.any():
                    add('FullCoverage ' + group, scores[mask, 2].mean(axis=0), mask.sum())
            for subset, prefix in [(cold, 'Cold'), (warm, 'Warm'), (unknown, 'AllUnseen')]:
                # Позиции считаются в исходном top-K всего каталога.
                mask = np.array(list(map(bool, subset)))
                if not mask.any():
                    continue
                values = metric_matrix(ranks, subset)[mask]
                add(prefix + 'Recall', values[:, 0].mean(axis=0), mask.sum())
                if prefix == 'Cold':
                    add('ColdNDCG', values[:, 1].mean(axis=0), mask.sum())
                    target[name] = values[:, 0, 9]
            macro, table = api_recall(ranks, cold)
            add('MacroAPIRecall', macro, len(table))
            by_api.append(table.assign(model=name))

    frame = pd.DataFrame(rows, columns=['model', 'metric', 'k', 'value', 'n'])
    return frame, pd.concat(by_api, ignore_index=True), pd.DataFrame(target)


def paired_deltas(scores, seed, repetitions=1000):
    """Парный bootstrap запросов внутри одного разбиения для ColdRecall@10."""
    hidden = scores['hidden']
    differences = {'hidden - BGE': hidden.sub(hidden['BGE'], axis=0)}
    variants = [*PROJECTIONS, *NEIGHBORS]
    differences['variant - base CF'] = pd.DataFrame({
        m: hidden[m] - hidden[m.split(' + API')[0]] for m in variants
    })
    if 'control' in scores:
        differences['control - hidden'] = scores['control'] - hidden
    matrix = pd.concat(differences, axis=1)
    rng = np.random.default_rng(seed)
    n = len(matrix)
    draws = rng.multinomial(n, np.full(n, 1/n), size=repetitions)
    samples = np.einsum('ij,jk->ik', draws / n, matrix.to_numpy())
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame(dict(delta=matrix.mean(), low=lo, high=hi)).rename_axis(
        ['comparison', 'model']).reset_index()


def report(root, output):
    """Собрать отчёт из top-20. Не загружает энкодер и не обучает модели."""
    root, output = Path(root), Path(output)
    tables, audits, intervals = [], [], []
    for path in sorted(output.glob('*/protocol.json')):
        folder = path.parent
        protocol = json.loads(path.read_text())
        source = protocol['source']
        data, hashes = read_inputs(root, source)
        if hashes != protocol['data_hashes']:
            raise ValueError(f'Данные {source} изменились')
        per_api = []
        for seed in protocol['seeds']:
            part = folder / f'seed_{seed}'
            split = make_split(data, protocol['fraction'], seed)
            apis = pd.read_csv(part / 'apis.csv')
            train = pd.read_csv(part / 'train.csv')
            if (set(apis.loc[apis.status == 'held_out', 'API_id']) != split.held_out
                    or any(set(train.loc[train[arm], 'Request_id']) != set(getattr(split, arm).queries['train'])
                           for arm in protocol['arms'])):
                raise ValueError(f'Сохранённое разбиение не совпало в {part}')
            groups = test_groups(data, split)
            queries = groups[0]
            queries.to_csv(part / 'queries.csv', index=False)
            counts = queries.group.value_counts()
            audits.append(dict(dataset=source, seed=seed, train=len(split.hidden.queries['train']),
                               original_train=len(data.queries['train']), held_out=len(split.held_out),
                               collateral=int((apis.status == 'collateral').sum()),
                               original_cold=int((apis.status == 'original_cold').sum()),
                               evaluated_apis=len(set().union(*groups[2])),
                               target_queries=int((queries.held_out > 0).sum()),
                               **{g: int(counts.get(g, 0)) for g in ('Warm', 'Mixed', 'Cold')}))
            target = {}
            for arm in protocol['arms']:
                metrics, api, target[arm] = score_arm(part / arm, data, protocol['config'], groups)
                tables.append(metrics.assign(dataset=source, seed=seed, arm=arm))
                per_api.append(api.assign(seed=seed, arm=arm))
            if 'control' in target:
                np.testing.assert_array_equal(target['hidden']['BGE'], target['control']['BGE'])
            intervals.append(paired_deltas(target, seed+1).assign(dataset=source, seed=seed))
        pd.concat(per_api, ignore_index=True).to_csv(folder / 'per_api.csv', index=False)

    if not tables:
        raise FileNotFoundError(f'В {output} нет прогонов')
    results = pd.concat(tables, ignore_index=True)
    results.to_csv(output / 'by_seed.csv', index=False)
    pd.DataFrame(audits).to_csv(output / 'splits.csv', index=False)
    pd.concat(intervals, ignore_index=True).to_csv(output / 'paired_cold_recall_10.csv', index=False)
    keys = ['dataset', 'arm', 'model', 'metric', 'k']
    summary = results.groupby(keys, sort=False).value.agg(['mean', 'std', 'count']).reset_index()
    summary.to_csv(output / 'curves.csv', index=False)
    summary[summary.k.isin(CUTOFFS)].to_csv(output / 'metrics.csv', index=False)
    main = summary[(summary.k == 10) & (summary.arm == 'hidden')]
    table = main.pivot(index=['dataset', 'model'], columns='metric', values='mean')
    control = summary[(summary.k == 10) & (summary.arm == 'control')
                      & (summary.metric == 'ColdRecall')]
    if not control.empty:
        table['ControlRecall'] = control.set_index(['dataset', 'model'])['mean']
        table['ControlMinusCold'] = table.ControlRecall - table.ColdRecall
    table.to_csv(output / 'at_10.csv')
    for source, frame in summary[summary.arm == 'hidden'].groupby('dataset'):
        plot_results(frame, table.loc[source], source, output / source)
    return table


def plot_results(frame, table, source, folder):
    """Все доли на рисунках в процентах. Каждое разбиение имеет одинаковый вес."""
    names = list(table.sort_values('ColdRecall', ascending=False).index)
    values = table.loc[names] * 100
    n = frame['count'].max()
    title = f'{source}  ·  {n} разбиений' if n != 1 else f'{source}  ·  одно разбиение'
    colors = ['#155e96', '#cf5720', '#16816c']
    y = np.arange(len(names))

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=145, bbox_inches='tight')
        plt.close(fig)

    def bars(columns, labels, heading, filename):
        fig, ax = plt.subplots(figsize=(11, .46 * len(names) + 1.8))
        width = .8 / len(columns)
        for j, (column, label) in enumerate(zip(columns, labels)):
            if column not in values or values[column].isna().all():
                continue
            ax.barh(y + (j - (len(columns)-1)/2)*width, values[column],
                    height=width, label=label, color=colors[j])
        ax.set(yticks=y, yticklabels=names, xlim=(0, 100), xlabel='%', title=heading + '  ·  ' + title)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.2)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.06), ncol=3, frameon=False)
        save(fig, filename)

    bars(['WarmRecall', 'ColdRecall'], ['С историей', 'Скрытые API'],
         'Recall@10 по типу API', 'warm_cold.png')
    bars(['FullCoverage ' + g for g in ('Warm', 'Mixed', 'Cold')], ['Warm', 'Mixed', 'Cold'],
         'FullCoverage@10 по типу запроса', 'full_coverage.png')
    if 'ControlRecall' in values and values.ControlRecall.notna().any():
        bars(['ControlRecall', 'ColdRecall'], ['Контроль', 'Без истории'],
             'Recall@10 на одних и тех же API', 'control.png')

    panels = [(*CF_MODELS, 'Projected BGE'), (*PROJECTIONS, *NEIGHBORS),
              tuple(name for name in names if name.startswith('Projected BGE + ')), MODELS]
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), sharex=True, sharey=True)
    for ax, models in zip(axes.flat, panels):
        for i, name in enumerate(('BGE', *models)):
            line = frame[(frame.model == name) & (frame.metric == 'ColdRecall')].sort_values('k')
            ax.plot(line.k, line['mean']*100, label=name, color='black' if not i else f'C{i-1}',
                    ls='--' if not i else '-', marker='os^vDx+'[i], ms=4, markevery=(i % 3, 3))
        ax.set(xlabel='K', ylabel='Cold Recall@K, %', ylim=(-2, 102), xticks=[1, 3, 5, 10, 15, 20])
        ax.grid(alpha=.22)
        ax.legend(loc='upper left', fontsize=8, ncol=2, framealpha=.85)
    fig.suptitle(title, fontsize=15)
    save(fig, 'cold_by_k.png')

    fig, (ax, key) = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={'width_ratios': [1.55, 1]})
    key.axis('off')
    ax.plot([0, 100], [0, 100], ':', color='gray', alpha=.55)
    ax.set(xlim=(0, 100), ylim=(-3, 100), xlabel='Warm Recall@10, %', ylabel='Cold Recall@10, %')
    ax.grid(alpha=.2)
    positions = []
    for i, name in enumerate(names):
        x, z = values.loc[name, ['WarmRecall', 'ColdRecall']]
        c = plt.get_cmap('tab20')(i % 20)
        ax.scatter(x, z, s=48, color=c, edgecolors='black', linewidth=.45, zorder=3)
        # Разнести номера даже для нескольких нулевых значений Cold Recall.
        for dy in (4, 9, 14, 19, 24, 29, 34, 39):
            xy = (min(x + 1, 98), z + dy if z < 60 else z - dy)
            if all(np.hypot(xy[0]-a, xy[1]-b) > 4 for a, b in positions):
                break
        positions.append(xy)
        ax.annotate(str(i+1), (x, z), xytext=xy, ha='center', va='center', fontsize=9,
                    arrowprops=dict(arrowstyle='-', color='0.5', lw=.6))
        key.text(.03, 1 - (i+.5)/len(names), f'{i+1:2d}   {name}', va='center', fontsize=10)
    fig.suptitle(title, fontsize=15)
    save(fig, 'tradeoff.png')


def run_api_cold_start(root, weights, *, run_id=None, **options):
    root = Path(root)
    output = root / 'output/api_cold_start' / (run_id or new_history_run_id()) / 'full'
    print(output, flush=True)
    generate(root, output, weights, **options)
    report(root, output)
    return output

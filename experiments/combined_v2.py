"""Эксперименты 3–5 для моделей combined-v2. Входы — локальные таблицы и сохранённые прогоны."""

from datetime import datetime, timezone
import json
from pathlib import Path
from io import BytesIO
import resource
import subprocess
from tempfile import TemporaryDirectory
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from experiments.cf_experiment_data import SOURCES, TABLES
from experiments.dataset_io import CachedEncoder, load_dataset
from experiments.evaluation import CUTOFFS, METRICS, curve_frame, metric_matrix, paired_intervals
from experiments.history_size import history_subset, plot_history
from experiments.hyperparameter_search import COLD_MODELS, SELECTION
from experiments.model_suite import resolve_device
from experiments.reporting import plot_metrics
from experiments.workflow import file_digest, write_json
from experiments.trial_archive import fingerprints, _model_digest
from rankers.qsa import QSARanker


HISTORY = Path('output/history_size/20261215T173549Z_1ca1d20f/full')
PAIRS = Path('output/api_combinations/20261216T171343Z_9ed415dc/full/ToolBench-G3/pairs.csv')
COUNTS = Path('output/relevant_api_count/20261215T191126Z_c27abadc/full')
SEED, BOOTSTRAP = 67, 68
MODELS = (*COLD_MODELS, 'QSA default', 'QSA search')
# Зафиксированный архив Святослава в origin/experoments/exp1. Ветку переключать не требуется.
ARCHIVE = '12dfcfcd1e55952b32da159f957d788527420421'


def inputs(root, source):
    directory = next(loc for loc in SOURCES if loc.name.replace(' ', '-') == source).directory(root, 'full')
    data = load_dataset(directory)
    prior = root / HISTORY / source
    protocol = json.loads((prior / 'protocol.json').read_text())
    hashes = {name: file_digest(directory / name) for name in TABLES}
    if hashes != protocol['data_hashes']:
        raise ValueError(f'{source}: данные отличаются от прогона эксперимента 3')
    order = pd.read_csv(prior / 'history_order.csv')
    if sorted(order.Request_id) != sorted(data.queries['train']):
        raise ValueError('История не совпадает с train')
    coverage = pd.read_csv(prior / 'coverage_summary.csv')
    return data, order, coverage, hashes


def model_instance(name, config, encoder, device):
    if name.startswith('QSA'):
        return QSARanker(encoder=encoder, device=device, **config)
    return COLD_MODELS[name](encoder=encoder, device=device, encoder_device=device,
                             seed=SEED, **config)


def fit(model, train):
    links = train.qrels['train']
    warm = sorted({api for items in links.values() for api in items})
    model.fit({i: train.corpus[i] for i in warm}, links, train_queries=train.queries['train'])


def predict(model, data, split):
    ids = sorted(data.queries[split])
    texts = [data.queries[split][q] for q in ids]
    model.prepare_candidates(data.corpus)
    if isinstance(model, QSARanker):
        ranks = model.predict_batch(texts, max(CUTOFFS))
    else:
        ranks = [model.predict(q, max(CUTOFFS)) for q in texts]
    return np.asarray(ranks, dtype=np.int64)


def measure(data, split, ranks):
    labels = [set(data.qrels[split][q]) for q in sorted(data.queries[split])]
    if (ranks.shape != (len(labels), max(CUTOFFS)) or not np.isin(ranks, list(data.corpus)).all()
            or np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0) or not all(labels)):
        raise ValueError('Неверные ID, повтор API или пустая разметка')
    return metric_matrix(ranks, labels)


def archive_file(root, filename):
    return subprocess.check_output(['git', 'show', f'{ARCHIVE}:output/exp1_res/{filename}'], cwd=root)


def selection(root, source, data):
    """Проверить train/val/test, зафиксировать конфигурации и путь к артефакту на полном train."""
    warm = {api for links in data.qrels['train'].values() for api in links}
    corpus = {api: data.corpus[api] for api in warm}
    val = fingerprints(data, corpus, {'': data}, 'val')
    test = fingerprints(data, corpus, {'test': data}, 'test')
    base = f'full/{source}/_incremental'
    chosen = {}
    for family, prefix in [('cold', base), ('default', f'_sources/gsa_experiments/default/full/{source}'),
                           ('search', f'_sources/gsa_experiments/search/full/{source}')]:
        def read(path):
            return archive_file(root, prefix + '/' + path)

        def table(path):
            return pd.read_csv(BytesIO(read(path))).set_index('model')

        for stage, digest in [('validation', val), ('in_domain', test)]:
            manifest = json.loads(read(stage + '/manifest.json'))
            if any(manifest[k] != value for k, value in digest.items()) or manifest['seed'] != SEED:
                raise ValueError(f'{source}: не совпали данные или seed {prefix}/{stage}')
        validation = table('validation/best.csv')
        evaluation = table('in_domain/test/best.csv')
        for label in (COLD_MODELS if family == 'cold' else ['QSA']):
            row = validation.loc[label]
            result = evaluation.loc[label]
            if row.trial_id != result.trial_id or row.status != 'ok' or result.status != 'ok':
                raise ValueError(f'{source}: не подтверждён выбор на validation для {label}')
            config = json.loads(row.fit_config)
            if config.pop('encoder_name', 'bge-small-en-v1.5') != 'bge-small-en-v1.5':
                raise ValueError('Ожидается BGE-small')
            if label == 'QSA':
                name = 'QSA ' + family
                artifact = f'{prefix}/validation/checkpoints/{row.trial_id}'
                method = 'prototypes'
            else:
                name = label
                test_archive = json.loads(read('in_domain/archive.json'))
                if row.trial_id in test_archive['rows']['test']:
                    artifact = f'{prefix}/in_domain/test/rankings/{row.trial_id}.npz'
                    method = 'rankings'
                else:
                    # Для нескольких моделей ToolLens состояние полного train сохранено при переносе.
                    state = json.loads(read('transfer/ToolBench/archive.json'))
                    if state['train'] != val['train_digest']:
                        raise ValueError('Обучающая выборка при переносе отличается')
                    artifact = prefix + '/transfer/ToolBench/checkpoints/' + state['fits'][row.fit_id]
                    method = 'factors'
            chosen[name] = dict(trial=row.trial_id, config=config, artifact=artifact, method=method,
                                validation={k: float(row[k]) for k in SELECTION},
                                reference={f'{m}@{k}': float(result[f'{m}@{k}'])
                                           for m in METRICS for k in CUTOFFS})
    return chosen


def full_predictions(root, data, spec, model):
    filename = spec['artifact']
    if spec['method'] == 'rankings':
        with np.load(BytesIO(archive_file(root, filename)), allow_pickle=False) as p:
            if not np.array_equal(p['request_ids'], sorted(data.queries['test'])):
                raise ValueError('Изменился порядок запросов в архиве')
            return p['ranked_api_ids']
    with TemporaryDirectory() as tmp:
        state = Path(tmp)
        for file in ('model.json', spec['method'] + '.npz'):
            (state / file).write_bytes(archive_file(root, filename + '/' + file))
        if spec['method'] == 'factors':
            expected = archive_file(root, filename + '.sha256').decode().strip()
            if _model_digest(state) != expected:
                raise ValueError('Не совпала контрольная сумма модели')
        config = json.loads((state/'model.json').read_text())['config']
        if any(config.get(k) != v for k, v in spec['config'].items()):
            raise ValueError(f'Настройки сохранённой модели не совпали с validation: {filename}')
        model.load(state)
    return predict(model, data, 'test')


def generate(root, run_id, weights, cache_dir, device='cpu'):
    # Выдачи на полном train используются также в экспериментах 4 и 5.
    output = root / 'output/history_size' / run_id / 'full'
    output.mkdir(parents=True, exist_ok=True)
    if not (output/'.gitignore').exists():
        (output/'.gitignore').write_text('*/checkpoints/\n')
    device = resolve_device(device)
    key = CachedEncoder.checkpoint_key(weights)
    encoder = CachedEncoder.from_local(weights, device=device, max_length=512,
                                       cache_dir=cache_dir, checkpoint_key=key)
    for source in ('ToolBench-G3', 'ToolLens'):
        folder = output / source
        checkpoints = folder / 'checkpoints'
        checkpoints.mkdir(parents=True, exist_ok=True)
        data, order, coverage, hashes = inputs(root, source)
        protocol = dict(seed=SEED, bootstrap_seed=BOOTSTRAP, device=device, checkpoint_key=key,
                        data_hashes=hashes, history_order=file_digest(root/HISTORY/source/'history_order.csv'),
                        source=source, api_format='full', archive=ARCHIVE)
        manifest = folder / 'protocol.json'
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise ValueError('Изменились входы или устройство, нужен новый прогон')
        write_json(manifest, protocol)
        selected_path = folder / 'selected.json'
        if not selected_path.exists():
            write_json(selected_path, selection(root, source, data))
        selected = json.loads(selected_path.read_text())
        ids = sorted(data.queries['test'])
        for record in coverage.sort_values('fraction', ascending=False).itertuples():
            fraction = record.fraction
            train = history_subset(data, order, fraction)
            if len(train.queries['train']) != record.train_queries:
                raise ValueError('Изменился размер подвыборки')
            part = folder / f'history_{fraction}'
            part.mkdir(exist_ok=True)
            print(source, fraction, record.train_queries, flush=True)
            timing = []
            for name, spec in selected.items():
                trial = spec['trial']
                path = part / (trial + '.npz')
                if not path.exists():
                    model = model_instance(name, spec['config'], encoder, device)
                    start = perf_counter()
                    if fraction == 1:
                        method = spec['method']
                        ranks = full_predictions(root, data, spec, model)
                        fitted = start
                    else:
                        state = checkpoints / f'{fraction}_{trial}'
                        if state.exists():
                            model.load(state)
                            method = 'local_checkpoint'
                        else:
                            fit(model, train)
                            model.save(state)
                            method = 'fit'
                        fitted = perf_counter()
                        ranks = predict(model, data, 'test')
                    elapsed = perf_counter()-fitted
                    values = measure(data, 'test', ranks)
                    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    np.savez_compressed(path, request_ids=ids, ranked_api_ids=ranks, method=method,
                                        setup_seconds=fitted-start, predict_seconds=elapsed,
                                        peak_bytes=peak if sys.platform == 'darwin' else peak*1024)
                    print(name, method, round(values[:, 2, 9].mean(), 4),
                          round(perf_counter()-start, 1), 's', flush=True)
                with np.load(path, allow_pickle=False) as p:
                    timing.append(dict(model=name, predictions=path.name, method=str(p['method']),
                                       setup_s=float(p['setup_seconds']), predict_s=float(p['predict_seconds']),
                                       peak_bytes=int(p['peak_bytes'])))
            pd.DataFrame(timing).to_csv(part/'runtime.csv', index=False)


def get_scores(data, folders):
    scores = {}
    for folder in folders:
        for row in pd.read_csv(folder/'runtime.csv').itertuples():
            if row.model in scores:
                raise ValueError(f'Повторяется {row.model}')
            with np.load(folder/row.predictions, allow_pickle=False) as p:
                if not np.array_equal(p['request_ids'], sorted(data.queries['test'])):
                    raise ValueError(f'Порядок запросов не совпадает в {folder}')
                scores[row.model] = measure(data, 'test', p['ranked_api_ids'])
    return scores


def curves_for(scores):
    return pd.concat([curve_frame(name, x.mean(axis=0)) for name, x in scores.items()],
                     ignore_index=True)


def comparison_set(frame):
    return frame[frame.model.isin(['Projected BGE', 'BGE', *MODELS])]


def intervals(scores, reference='Projected BGE'):
    samples = {key: x[:, :, np.array(CUTOFFS)-1] for key, x in scores.items()}
    return paired_intervals(samples, seed=BOOTSTRAP, reference=reference)


def seen_unseen(root, folder, data, scores):
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(root/PAIRS)
    ids = pd.Index(sorted(data.queries['test']))
    both = ids.get_indexer(pairs[['seen_id','unseen_id']].to_numpy().ravel())
    if (both < 0).any() or len(set(both)) != 2*len(pairs):
        raise ValueError('Некорректные пары эксперимента 4')
    seen, unseen = both.reshape(-1, 2).T
    groups = {'Seen': {m: x[seen] for m,x in scores.items()},
              'Unseen': {m: x[unseen] for m,x in scores.items()},
              'Seen - Unseen': {m: x[seen]-x[unseen] for m,x in scores.items()}}
    summary, curves = [], []
    for group, values in groups.items():
        summary.append(intervals(values).assign(group=group, pairs=len(pairs)))
        if group in ('Seen','Unseen'):
            part = curves_for(values)
            curves.append(part.assign(group=group))
            plot_metrics(comparison_set(part), folder/f'{group}_by_k.png',
                         context=f'ToolBench G3 · {group} · {len(pairs)} пар')
    frame = pd.concat(summary, ignore_index=True)
    frame.to_csv(folder/'metrics.csv', index=False)
    pd.concat(curves, ignore_index=True).to_csv(folder/'curves.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    y = np.arange(len(MODELS))
    for j,(group, color) in enumerate([('Seen','#11629a'),('Unseen','#bd5023'),
                                      ('Seen - Unseen','#167459')]):
        rows = frame[(frame.metric == 'FullCoverage') & (frame.k == 10) &
                     (frame.group == group)].set_index('model').loc[list(MODELS)]
        ax = axes[int(j == 2)]
        pos = y + ((j-.5)*.32 if j < 2 else 0)
        ax.hlines(pos, 100*rows.delta_low, 100*rows.delta_high, color=color, lw=2)
        ax.scatter(100*rows.delta, pos, color=color, label=group, s=35)
    axes[0].set_yticks(y, MODELS)
    axes[0].invert_yaxis()
    axes[0].legend(loc='lower right')
    axes[0].set_title('Разность с Projected BGE')
    axes[1].set_title('Разница выигрышей · Seen − Unseen')
    for ax in axes:
        ax.axvline(0, color='gray', ls=':')
        ax.set_xlabel('Процентные пункты · 95% ДИ')
        ax.grid(axis='x', alpha=.2)
    fig.suptitle(f'ToolBench G3 · FullCoverage@10 · {len(pairs)} пар', fontsize=15)
    fig.tight_layout()
    fig.savefig(folder/'comparison.png', dpi=160)
    plt.close(fig)



def report(root, run_id):
    """Пересчитать метрики из сохранённых top-20 без запуска моделей."""
    from experiments.relevant_api_count import group_metrics, plot_counts

    history_dir = root / 'output/history_size' / run_id / 'full'
    pairs_dir = root / 'output/api_combinations' / run_id / 'full/ToolBench-G3'
    counts_dir = root / 'output/relevant_api_count' / run_id / 'full'
    history, history_curves, counts, count_curves, comparisons, checks = [], [], [], [], [], []
    for source in ('ToolBench-G3', 'ToolLens'):
        data, order, coverage, _ = inputs(root, source)
        hdir, cdir = history_dir / source, counts_dir / source
        for directory in (hdir, cdir):
            directory.mkdir(parents=True, exist_ok=True)
        coverage.drop(columns='seconds', errors='ignore').to_csv(hdir/'coverage.csv', index=False)
        for record in coverage.sort_values('fraction').itertuples():
            f = record.fraction
            part = f'history_{f}'
            scores = get_scores(data, [root/HISTORY/source/part, hdir / part])
            if not set(MODELS).issubset(scores):
                raise ValueError(f'Нет всех моделей для {source}/{part}')
            meta = dict(dataset=source, fraction=f, train_queries=record.train_queries)
            history.append(intervals(scores, 'BGE').assign(**meta))
            curve = curves_for(scores).assign(**meta)
            history_curves.append(curve)
            plot_metrics(comparison_set(curve), hdir/f'{part}_by_k.png',
                         context=f'{source} · {f:.0%} train')
            if f == 1:
                full = scores
        table = pd.concat(history_curves, ignore_index=True)
        plot_history(comparison_set(table[table.dataset == source]), coverage, hdir, 10)
        print(hdir, flush=True)

        # У исходных экспериментов должны совпадать значения метрик на каждом запросе.
        prior = [root/COUNTS/source/'overall']
        if source == 'ToolBench-G3':
            prior.append((root/PAIRS).parent/'overall')
        for folder in prior:
            for name, old in get_scores(data, [folder]).items():
                np.testing.assert_allclose(full[name], old)
        selected = json.loads((hdir / 'selected.json').read_text())
        for name, spec in selected.items():
            for i, metric in enumerate(METRICS):
                for k in CUTOFFS:
                    value = full[name][:, i, k-1].mean()
                    saved = spec['reference'][f'{metric}@{k}']
                    checks.append(dict(dataset=source, model=name, metric=metric, k=k,
                                       method=spec['method'], measured=value, archive=saved,
                                       delta=value-saved))
        if source == 'ToolBench-G3':
            seen_unseen(root, pairs_dir, data, full)

        sizes = np.array([len(data.qrels['test'][q]) for q in sorted(data.queries['test'])])
        groups = dict(zip(*np.unique(sizes, return_counts=True)))
        for n, size in groups.items():
            block = {m: x[sizes == n] for m, x in full.items()}
            meta = dict(dataset=source, positives=n, queries=size)
            metrics, pairs = group_metrics(block, BOOTSTRAP, 1000)
            for frame in (metrics, pairs):
                frame['fc_impossible'] = (frame.metric == 'FullCoverage') & (frame.k < n)
            counts.append(metrics.assign(**meta))
            comparisons.append(pairs.assign(**meta))
            curve = curves_for(block).assign(**meta)
            count_curves.append(curve)
            plot_metrics(comparison_set(curve), cdir/f'api_{n}_by_k.png',
                         context=f'{source} · {n} API · {size} запросов')
        table = pd.concat(counts, ignore_index=True)
        plot_counts(comparison_set(table[table.dataset == source]), groups, source,
                    cdir/'by_api_count.png')
        print(cdir, flush=True)

    pd.DataFrame(checks).to_csv(history_dir / 'replication.csv', index=False)
    for directory, frames, curves, column in [
        (history_dir, history, history_curves, 'fraction'),
        (counts_dir, counts, count_curves, 'positives'),
    ]:
        table = pd.concat(frames, ignore_index=True)
        table.to_csv(directory / 'metrics.csv', index=False)
        pd.concat(curves, ignore_index=True).to_csv(directory / 'curves.csv', index=False)
        table[table.k == 10].pivot(index=['dataset', 'metric', 'model'], columns=column,
                                   values='mean').to_csv(directory / 'at_10.csv')
    pd.concat(comparisons, ignore_index=True).to_csv(counts_dir / 'pairs.csv', index=False)

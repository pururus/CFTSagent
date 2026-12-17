"""Полный протокол подбора и переноса для трёх представлений описаний API."""

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from experiments.cf_experiment_data import (
    API_FORMATS, DATASETS, SOURCES, TABLES, TOOLBENCH, TOOLLENS, data_with_catalogues,
    load_experiment_inputs, select_splits, transfer_mappings,
)
from experiments.cf_experiment_resume import available_stage_path, load_validation_checkpoint, stage_paths
from experiments.dataset_io import CachedEncoder, apply_api_mapping
from experiments.exp1_shared import EXP1_ROOT, publish_best
from experiments.hyperparameter_search import build_grid, run_grid, run_hybrids, run_transfer
from experiments.model_suite import resolve_device
from experiments.search_plots import save_best_plot, save_search_plots
from experiments.workflow import file_digest, write_json


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _saved_summary(path):
    try:
        summary = pd.read_csv(path)
        pairs = list(zip(summary['api_format'], summary['source'], strict=True))
    except (OSError, ValueError, KeyError):
        return None
    expected = {(api_format, source.name) for api_format in API_FORMATS for source in SOURCES}
    return summary if len(pairs) == len(expected) and set(pairs) == expected else None


def _validation_saved(path):
    try:
        configs = _read_json(path / 'best_configs.json')
    except (OSError, ValueError):
        return False
    return isinstance(configs, dict) and bool(configs)


def _cold_start_compatible(archive, checkpoint_key, hashes):
    """Проверить канонические этапы архива, которые читает расширение CF."""
    try:
        for fmt in API_FORMATS:
            for source in SOURCES:
                scope = archive / fmt / source.name.replace(' ', '-')
                protocol = _read_json(scope / 'protocol.json')
                validation = scope / 'validation'
                manifest = _read_json(validation / 'manifest.json')
                if (protocol['source_tables']['hashes'] != hashes[fmt, source]
                        or manifest['checkpoint_key'] != checkpoint_key
                        or not (validation / 'best.csv').is_file()):
                    return False
                targets = {source: scope / 'in_domain/test'}
                for target in DATASETS:
                    if target != source:
                        targets[target] = scope / 'transfer' / target.dataset / (target.group or 'test')
                for target, path in targets.items():
                    if (not (path / 'best.csv').is_file()
                            or _read_json(path / 'data_source.json')['hashes'] != hashes[fmt, target]):
                        return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def cold_start_archive(root, weights, archive=None):
    """Найти полный исходный запуск CF или построить его для cold start."""
    if archive is not None:
        return Path(archive).expanduser().resolve()
    archives = EXP1_ROOT / 'cf'
    candidates = [path.parent for path in sorted(archives.glob('*/summary.csv'), reverse=True)
                  if _saved_summary(path) is not None]
    if candidates:
        checkpoint_key = CachedEncoder.checkpoint_key(weights)
        hashes = {(fmt, dataset): {
            table: file_digest(dataset.directory(root, fmt) / table) for table in TABLES
        } for fmt in API_FORMATS for dataset in DATASETS}
        for candidate in candidates:
            if _cold_start_compatible(candidate, checkpoint_key, hashes):
                return candidate
    output, _ = run_cf_experiments(
        root, weights=weights, output_root=archives,
        cache_dir=Path(root) / 'output/embedding_cache',
    )
    return output


def _completed_evaluation(directory, run, groups, plot_paths, provenance, expected):
    try:
        manifest = _read_json(directory / 'manifest.json')
        if any(manifest.get(key) != value for key, value in expected.items()):
            return False
        for key, location in groups.items():
            result = directory / key
            data_source = _read_json(result / 'data_source.json')
            if data_source.get('hashes') != provenance[location]['hashes']:
                return False
            configs = _read_json(result / 'best_configs.json')
            if {model: entry['trial_id'] for model, entry in configs.items()} != expected['best_trials']:
                return False
            plot = run / data_source['best_plot'] if 'best_plot' in data_source else plot_paths[key] / 'best.png'
            required = ('best.csv', 'trials.csv', 'paired_intervals.csv')
            if not expected['same_source']:
                required = (*required, 'api_mapping.csv')
            if not plot.is_file() or not all((result / name).is_file() for name in required):
                return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def _run_source(source, datasets, provenance, mappings, trials, run, api_format,
                *, evaluation_options, knn_batch_size, hybrid_weights):
    data = select_splits(datasets[source], 'train', 'val')
    validation_source = f'{source.name} validation'
    factors = sorted({trial.fit_config['factors'] for trial in trials if 'factors' in trial.fit_config})
    protocol = dict(
        api_format=api_format, source=source.name, selected_on=validation_source,
        split_policy='prepared_splits', source_tables=provenance[source], cf_factors=factors,
    )
    if run.exists():
        saved = _read_json(run / 'protocol.json')
        expected = {**protocol, 'source_tables': {'hashes': provenance[source]['hashes']}}
        saved['source_tables'] = {'hashes': saved.get('source_tables', {}).get('hashes')}
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f'{run}: протокол или хэши таблиц источника отличаются от сохранённых')
    else:
        run.mkdir(parents=True)
        write_json(run / 'protocol.json', protocol)
    print(f'{api_format} · {source.name} · factors={factors}', flush=True)
    grid_options = dict(**evaluation_options, knn_batch_size=knn_batch_size,
                        use_raw_api_descriptions=True)
    validation_base = run / 'validation'
    validation_path = next((path for path in stage_paths(validation_base) if _validation_saved(path)), None)
    if validation_path is None:
        validation_path = available_stage_path(validation_base)
        validation = run_grid(data, trials, validation_path, **grid_options)
    else:
        validation = load_validation_checkpoint(validation_path, trials, options=evaluation_options,
                                                knn_batch_size=knn_batch_size)
        print(f'Подхвачена validation: {validation_path}', flush=True)
    frozen = dict(zip(validation['best']['model'], validation['best']['trial_id'], strict=True))
    validation_manifest = _read_json(validation_path / 'manifest.json')
    hybrid_base = validation_path / 'hybrids'
    hybrid_path = next((path for path in stage_paths(hybrid_base) if (path / 'metrics.csv').is_file()), None)
    if hybrid_path is None:
        hybrid_path = available_stage_path(hybrid_base)
        hybrids = run_hybrids(data, trials, validation['best'], hybrid_path,
                              component_weights=hybrid_weights, **evaluation_options)
    else:
        hybrids = pd.read_csv(hybrid_path / 'metrics.csv')
    hybrid_selection = _read_json(hybrid_path / 'selection.json')
    if hybrid_selection['component_weights'] != list(hybrid_weights):
        raise ValueError(f'{hybrid_path}: веса гибридов отличаются от сохранённых')
    plots = run / 'plots'
    validation_group = f'{source.group}-validation' if source.group else 'validation'
    validation_plots = plots / source.dataset / validation_group
    if not any((path / 'best.png').is_file() and (path / 'hybrids.png').is_file()
               for path in stage_paths(validation_plots)):
        save_search_plots(validation, hybrids, available_stage_path(validation_plots),
                          context=f'{validation_source} · {api_format}',
                          semantic_model=hybrid_selection['bge_model'], validation_source=validation_source)
    source_label = source.name.replace(' ', '-')
    publish_best('cf', api_format, source_label, source_label, 'validation', validation['best'])

    def evaluate(locations, directory, *, same_source=False):
        group_locations, plot_paths = {}, {}
        for location in locations:
            key = 'test' if same_source else location.group or 'test'
            group_locations[key] = location
            plot_group = f'{location.group}-test' if same_source and location.group else key
            plot_paths[key] = plots / location.dataset / plot_group

        dataset_name = source.name if same_source else locations[0].dataset
        expected = {key: validation_manifest[key] for key in (
            'seed', 'bootstrap_seed', 'device', 'checkpoint_key', 'knn_batch_size', 'use_raw_api_descriptions',
        )}
        expected.update(winners_only=True, best_trials=frozen, same_source=same_source,
                        groups=list(group_locations), filter_duplicates=False, hybrid_selection=None,
                        evaluation_split=f'{dataset_name} test', selection_split=validation_source)
        for candidate in stage_paths(directory, suffix='winners'):
            if _completed_evaluation(candidate, run, group_locations, plot_paths, provenance, expected):
                for key, location in group_locations.items():
                    best = pd.read_csv(candidate / key / 'best.csv')
                    publish_best('cf', api_format, source_label, location.name.replace(' ', '-'), 'test', best)
                print(f'Подхвачен test: {candidate}', flush=True)
                return
        directory = available_stage_path(directory, suffix='winners')

        targets = {}
        for key, location in group_locations.items():
            target = select_splits(datasets[location], 'test')
            if not same_source:
                target = apply_api_mapping(target, mappings[source, location])
            targets[key] = target

        results = run_transfer(
            data, trials, validation, targets, directory,
            hybrid_selection=None,
            source_name=source.name, dataset_name=dataset_name, same_source=same_source,
            winners_only=True, filter_duplicates=False, **grid_options,
        )
        for key, result in results.items():
            location = group_locations[key]
            if not same_source:
                mappings[source, location].to_csv(directory / key / 'api_mapping.csv', index=False)
            plot_path = available_stage_path(plot_paths[key], suffix='winners')
            context = f'{location.name} test · {api_format}'
            plot_path.mkdir(parents=True)
            best_plot = plot_path / 'best.png'
            save_best_plot(result['best'], best_plot, context=context,
                           validation_source=validation_source)
            write_json(directory / key / 'data_source.json',
                       {**provenance[location], 'best_plot': str(best_plot.relative_to(run))})
            publish_best('cf', api_format, source_label, location.name.replace(' ', '-'), 'test', result['best'])

    evaluate((source,), run / 'in_domain', same_source=True)
    toolbench_targets = tuple(location for location in TOOLBENCH if location != source)
    evaluate(toolbench_targets, run / 'transfer' / 'ToolBench')
    if source != TOOLLENS:
        evaluate((TOOLLENS,), run / 'transfer' / 'ToolLens')

    return dict(api_format=api_format, source=source.name,
                cf_factors=', '.join(map(str, factors)), planned_trials=len(trials),
                successful_trials=int(validation['trials']['status'].eq('ok').sum()),
                selected_methods=len(validation['best']), directory=str(run))


def run_cf_experiments(root, *, weights, output_root=EXP1_ROOT / 'cf', cache_dir, device='auto',
                       seed=67, bootstrap_seed=68, numeric_mode='axis', verbose=True,
                       bge_batch_sizes=(32, 16), projected_bge_batch_sizes=(32, 16),
                       cf_batch_sizes=(128, 64), cf_encoder_batch_sizes=(32, 16), cf_factors=(16, 32, 64),
                       knn_batch_size=128, hybrid_weights=(.5, .5), resume_run=None):
    """Выполнить эксперименты с начала или продолжить существующий запуск."""
    output = Path(resume_run) if resume_run is not None else Path(output_root) / (
        f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}'
    )
    summary_path = output / 'summary.csv'
    if resume_run is not None:
        if not output.is_dir():
            raise FileNotFoundError(f'Папка запуска не найдена: {output}')
        for path in (summary_path, *sorted(output.glob('summary_retry_*.csv'))):
            saved = _saved_summary(path)
            if saved is not None:
                return output, saved
        if summary_path.exists() or summary_path.is_symlink():
            summary_path = output / f'summary_retry_{uuid4().hex[:8]}.csv'
    if not Path(weights).is_dir():
        raise FileNotFoundError(f'Нужен каталог локальных весов BGE: {weights}')
    device = resolve_device(device)
    prepared, provenance = load_experiment_inputs(root)
    mappings = transfer_mappings(prepared)
    trials = build_grid(
        numeric_mode=numeric_mode, cf_factors=cf_factors, api_neighbor_weightings=('uniform', 'cosine'),
        bge_batch_sizes=bge_batch_sizes, projected_bge_batch_sizes=projected_bge_batch_sizes,
        cf_batch_sizes=cf_batch_sizes, cf_encoder_batch_sizes=cf_encoder_batch_sizes,
    )
    options = dict(weights=weights, cache_dir=cache_dir, device=device, seed=seed,
                   bootstrap_seed=bootstrap_seed, verbose=verbose)
    if resume_run is None:
        output.mkdir(parents=True)
    print(f'Результаты: {output}', flush=True)
    summaries = []
    for api_format in API_FORMATS:
        files = provenance[api_format]
        datasets = data_with_catalogues(prepared, files, api_format)
        for source in SOURCES:
            run = output / api_format / source.name.replace(' ', '-')
            summaries.append(_run_source(
                source, datasets, files, mappings, trials, run, api_format, evaluation_options=options,
                knn_batch_size=knn_batch_size, hybrid_weights=hybrid_weights,
            ))
    summary = pd.DataFrame(summaries)
    with summary_path.open('x', encoding='utf-8', newline='') as target:
        summary.to_csv(target, index=False)
    return output, summary

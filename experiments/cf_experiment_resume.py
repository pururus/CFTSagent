"""Чтение сохранённого подбора и выбор свободных путей для повторных этапов."""

import json
from uuid import uuid4

import pandas as pd

from experiments.dataset_io import CachedEncoder
from experiments.hyperparameter_search import SELECTION


def stage_paths(path, suffix='retry'):
    """Перечислить основной каталог и ранее созданные повторные попытки."""
    alternative = path.with_name(f'{path.name}_{suffix}')
    yield path
    yield alternative
    yield from sorted(path.parent.glob(f'{alternative.name}_*'))


def available_stage_path(path, suffix='retry'):
    """Выбрать новый путь, сохраняя все прежние попытки."""
    alternative = path.with_name(f'{path.name}_{suffix}')
    for candidate in (path, alternative):
        if not (candidate.exists() or candidate.is_symlink()):
            return candidate
    return alternative.with_name(f'{alternative.name}_{uuid4().hex[:8]}')


def _trial_config(row):
    return dict(trial_id=row.trial_id, base_model=row.base_model,
                fit_config=json.loads(row.fit_config), inference_config=json.loads(row.inference_config))


def load_validation_checkpoint(directory, trials, *, options, knn_batch_size):
    """Восстановить замороженный выбор из совместимого завершённого подбора."""
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    expected = {key: options[key] for key in ('device', 'seed', 'bootstrap_seed')}
    expected.update(knn_batch_size=knn_batch_size, split='val', selection=list(SELECTION),
                    use_raw_api_descriptions=True, planned_trials=len(trials),
                    planned_fits=len({trial.fit_id for trial in trials}))
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f'{directory}: настройки подбора отличаются от сохранённых')
    if manifest.get('checkpoint_key') is not None:
        if CachedEncoder.checkpoint_key(options['weights']) != manifest['checkpoint_key']:
            raise ValueError(f'{directory}: содержимое локального энкодера изменилось')
    elif manifest.get('weights') != str(options['weights']):
        raise ValueError(f'{directory}: путь к локальному энкодеру изменился')

    dtype = {'trial_id': str, 'fit_id': str}
    table = pd.read_csv(directory / 'trials.csv', dtype=dtype)
    best = pd.read_csv(directory / 'best.csv', dtype=dtype)
    by_id = {trial.trial_id: trial for trial in trials}
    if not table['trial_id'].is_unique or set(table['trial_id']) != by_id.keys():
        raise ValueError(f'{directory}: набор конфигураций отличается от сохранённой сетки')
    for row in table.itertuples(index=False):
        trial = by_id[row.trial_id]
        config = _trial_config(row)
        if (row.fit_id != trial.fit_id or row.model != trial.model or row.base_model != trial.base_model
                or config['fit_config'] != trial.fit_config or config['inference_config'] != trial.inference_config):
            raise ValueError(f'{directory}: параметры конфигурации {row.trial_id} изменились')

    valid = table.loc[table['status'].eq('ok')].set_index('trial_id')
    saved = json.loads((directory / 'best_configs.json').read_text(encoding='utf-8'))
    winners = {row.model: _trial_config(row) for row in best.itertuples(index=False)}
    if (not winners or not best['model'].is_unique or winners != saved
            or set(winners) != set(valid['model']) or not best['status'].eq('ok').all()):
        raise ValueError(f'{directory}: сохранённый выбор победителей неполный или противоречивый')
    for model, config in winners.items():
        identifier = config['trial_id']
        if identifier not in valid.index or valid.at[identifier, 'model'] != model:
            raise ValueError(f'{directory}: победитель {model} отсутствует среди успешных конфигураций')
        row = valid.loc[identifier]
        if (json.loads(row.fit_config) != config['fit_config']
                or json.loads(row.inference_config) != config['inference_config']):
            raise ValueError(f'{directory}: параметры победителя {model} расходятся с таблицей подбора')
    return {'trials': table, 'best': best}

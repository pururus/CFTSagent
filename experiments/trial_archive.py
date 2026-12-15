"""Дозапуск отдельных обучений и оценок без записи в исходные каталоги."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from experiments.evaluation import CUTOFFS, METRICS
from experiments.model_suite import resolve_device


def _runtime():
    import torch

    packages = {}
    for package in ('torch', 'transformers', 'sentence-transformers', 'numpy', 'scipy', 'scikit-learn'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    precision = ((torch.backends.fp32_precision, torch.backends.cuda.matmul.fp32_precision,
                  getattr(getattr(torch.backends.mkldnn, 'matmul', None), 'fp32_precision', None))
                 if hasattr(torch.backends, 'fp32_precision') else torch.get_float32_matmul_precision())
    return packages, str(torch.get_default_dtype()), precision



def _digest(*parts):
    encoded = json.dumps(parts, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _model_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        with path.open('rb') as stream:
            digest.update(path.name.encode())
            digest.update(hashlib.file_digest(stream, 'sha256').digest())
    return digest.hexdigest()


def _fit_config(model, config):
    if model == 'Projected BGE':
        return {'loss': 'bpr', 'negative_sampling': 'random', **config}
    return config


class TrialArchive:
    """Ключ обучения не зависит от целевого каталога и выбора победителей."""

    def __init__(self, output, sources, data, train_corpus, targets, manifest, trials, needs_encoder, legacy_hashes):
        if isinstance(sources, (str, Path)):
            sources = [sources]
        self.sources = tuple(Path(root) for root in sources)
        self.output = output
        self.fits = {}
        self.keys = {}
        self.rows = {}
        self.summaries = {}
        self.bootstrap_seed = manifest['bootstrap_seed']
        self.counts = {}
        train = manifest['train_digest']
        runtime = _runtime()
        split = manifest.get('split', 'test')
        protocol = {k: manifest.get(k) for k in (
            'evaluation_split', 'same_source', 'filter_duplicates', 'duplicate_threshold',
            'use_raw_api_descriptions', 'knn_batch_size')}
        for name, target in targets.items():
            self.counts[name] = sum(any(rel > 0 for rel in target.qrels[split].get(q, {}).values())
                                    for q in target.queries[split])
            stage = _digest(split, name, protocol, manifest['evaluation_digests'][name], CUTOFFS, METRICS)
            (output / name / 'rows').mkdir()
            by_id = {t.trial_id: t for t in trials}
            summaries_by_key = {}
            for source in self.sources:
                try:
                    summaries = _summary_rows(source, name, data, target, manifest, by_id, needs_encoder, legacy_hashes)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    continue
                for identifier, summary in summaries.items():
                    record, directory, expected = summary
                    summaries_by_key.setdefault((identifier, expected), (record, directory))
            for trial in trials:
                config = _fit_config(trial.base_model, trial.fit_config)
                encoder = manifest['checkpoint_key'] if needs_encoder(trial) else None
                device = config.get('device', manifest['device'])
                encoder_device = config.get('encoder_device') or manifest['device']
                devices = [resolve_device(d) if d == 'auto' else d for d in (device, encoder_device)]
                fit = _digest(1, train, trial.base_model, trial.fit_id, config,
                              manifest['seed'], devices, encoder, runtime)
                if self.fits.setdefault(trial.fit_id, fit) != fit:
                    raise ValueError('Один fit_id соответствует разным конфигурациям')
                key = _digest(fit, stage, trial.model, trial.trial_id, trial.inference_config)
                pair = name, trial.trial_id
                if pair in self.keys:
                    raise ValueError('Повтор trial_id')
                self.keys[pair] = key
                summary = summaries_by_key.get((trial.trial_id, key)) or summaries_by_key.get((trial.trial_id, None))
                if summary:
                    self.summaries[pair] = summary
                for source in self.sources:
                    path = source / name / 'rows' / f'{key}.npz'
                    if path.is_file():
                        try:
                            self._load(path, trial, name)
                        except (OSError, EOFError, ValueError, KeyError, TypeError, BadZipFile):
                            continue
                        self.rows[pair] = path
                        break
        (output / 'checkpoints').mkdir()
        (output / 'archive.json').write_text(json.dumps({
            'version': 1, 'train': train, 'fits': self.fits,
            'summary_keys': [self.keys[pair] for pair in self.summaries if pair not in self.rows],
            'rows': {name: {t.trial_id: self.keys[name, t.trial_id] for t in trials}
                     for name in targets}}, indent=2))

    def missing(self, trial, name=None):
        if name is None:
            return any(self.missing(trial, group) for group in self.counts)
        pair = name, trial.trial_id
        return pair not in self.rows and pair not in self.summaries

    def _load(self, path, trial, name):
        with np.load(path, allow_pickle=False) as archive:
            record = json.loads(str(archive['record']))
            values = archive['values']
            if str(archive['key']) != self.keys[name, trial.trial_id]:
                raise ValueError('Отличается ключ оценки')
        if (record['status'] != 'ok' or record['trial_id'] != trial.trial_id
                or record['fit_id'] != trial.fit_id or record['model'] != trial.model
                or record['base_model'] != trial.base_model
                or _fit_config(trial.base_model, json.loads(record['fit_config']))
                != _fit_config(trial.base_model, trial.fit_config)
                or json.loads(record['inference_config']) != trial.inference_config
                or values.shape != (self.counts[name], len(METRICS), len(CUTOFFS))
                or not np.isfinite(values).all()
                or not np.allclose(values.mean(axis=0).ravel(),
                                   [record[f'{m}@{k}'] for m in METRICS for k in CUTOFFS])):
            raise ValueError('Несовместимая строка архива')
        record.update(reused=True, fit_config=json.dumps(trial.fit_config, sort_keys=True, ensure_ascii=False))
        return record, values

    def read(self, trial, name):
        pair = name, trial.trial_id
        if pair not in self.rows:
            return self.summaries[pair][0], np.empty(0)
        return self._load(self.rows[pair], trial, name)

    def intervals(self, name, winners):
        """Старые интервалы применимы только для тех же победителей и базы сравнения."""
        reference = 'BGE' if 'BGE' in winners else next(iter(winners))
        parts = []
        for model, record in winners.items():
            pair = name, record['trial_id']
            if pair not in self.summaries or pair in self.rows:
                return None
            directory = self.summaries[pair][1]
            root = directory.parent if name else directory
            try:
                if json.loads((root / 'manifest.json').read_text())['bootstrap_seed'] != self.bootstrap_seed:
                    return None
                best = pd.read_csv(directory / 'best.csv', dtype={'trial_id': str})
                selected = dict(zip(best.model, best.trial_id))
                if any(selected.get(m) != winners[m]['trial_id'] for m in (reference, model)):
                    return None
                table = pd.read_csv(directory / 'paired_intervals.csv')
                part = table.loc[(table.model == model) & (table.reference == reference)]
                if set(zip(part.metric, part.k)) != {(m, k) for m in METRICS for k in CUTOFFS}:
                    return None
                parts.append(part)
            except (OSError, ValueError, KeyError, AttributeError):
                return None
        return pd.concat(parts, ignore_index=True)

    def write(self, trial, name, record, values):
        key = self.keys[name, trial.trial_id]
        path = self.output / name / 'rows' / f'{key}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, key=key, record=json.dumps(record, allow_nan=False), values=values)

    def checkpoint(self, trial):
        key = self.fits[trial.fit_id]
        for source in (self.output, *self.sources):
            path = source / 'checkpoints' / key
            try:
                if path.with_suffix('.sha256').read_text() == _model_digest(path):
                    return path
            except OSError:
                continue
        return None

    def save_model(self, trial, model):
        path = self.output / 'checkpoints' / self.fits[trial.fit_id]
        model.save(path)
        path.with_suffix('.sha256').write_text(_model_digest(path))


def fingerprints(data, train_corpus, targets, split):
    """Фиксировать также тексты и метки, которых нет в списках ID."""
    return dict(train_digest=_digest(train_corpus, data.queries['train'], data.qrels['train']),
                evaluation_digests={name: _digest(target.corpus, target.queries[split],
                                                    target.qrels[split])
                                    for name, target in targets.items()})


def _same_ids(directory, data, splits):
    queries = pd.read_csv(directory / 'split_ids.csv')
    candidates = pd.read_csv(directory / 'candidate_ids.csv')
    return (sorted(zip(queries.split, queries.Request_id)) ==
            sorted((split, key) for split in splits for key in data.queries[split])
            and sorted(candidates.API_id) == sorted(data.corpus))


def _summary_rows(root, name, data, target, manifest, trials, needs_encoder, legacy_hashes):
    """Импортировать прежние CSV только при совпадении доступного протокола."""
    directory = root / name
    if not (directory / 'trials.csv').is_file():
        return {}
    archive = root / 'archive.json'
    summary_keys = {}
    if archive.is_file():
        index = json.loads(archive.read_text())
        imported = set(index.get('summary_keys', ()))
        if not imported:
            return {}
        summary_keys = {identifier: key for identifier, key in index['rows'][name].items()
                        if key in imported}
    saved = json.loads((root / 'manifest.json').read_text())
    fields = ('seed', 'device', 'split', 'knn_batch_size', 'use_raw_api_descriptions',
              'evaluation_split', 'fit_split', 'same_source', 'filter_duplicates', 'duplicate_threshold')
    if any(saved.get(key) != manifest.get(key) for key in fields):
        return {}
    if 'train_digest' in saved:
        if (saved['train_digest'] != manifest['train_digest']
                or saved['evaluation_digests'].get(name) != manifest['evaluation_digests'][name]):
            return {}
    else:
        if not legacy_hashes or not legacy_hashes.get('source') or saved['device'] == 'auto':
            return {}
        # В протоколе d6f102d9 хэши таблиц записаны отдельно от этапа.
        base = root.parent.parent if root.parent.name == 'transfer' else root.parent
        protocol = json.loads((base / 'protocol.json').read_text())
        if protocol['source_tables']['hashes'] != legacy_hashes['source']:
            return {}
        if name:
            if not _same_ids(base / 'validation', data, ('train', 'val')):
                return {}
            target_hashes = json.loads((directory / 'data_source.json').read_text())['hashes']
            if not target_hashes or target_hashes != legacy_hashes.get('targets', {}).get(name):
                return {}
    if not _same_ids(directory, target, ('test',) if name else ('train', 'val')):
        return {}
    frame = pd.read_csv(directory / 'trials.csv', dtype={'trial_id': str, 'fit_id': str},
                        keep_default_na=False)
    rows = {}
    for record in frame.loc[~frame.trial_id.duplicated(keep=False)].to_dict('records'):
        trial = trials.get(record['trial_id'])
        if archive.is_file() and record['trial_id'] not in summary_keys:
            continue
        if not trial or record['status'] != 'ok':
            continue
        if needs_encoder(trial) and (not saved.get('checkpoint_key')
                                     or saved['checkpoint_key'] != manifest['checkpoint_key']):
            continue
        if (record['fit_id'] != trial.fit_id or record['model'] != trial.model
                or record['base_model'] != trial.base_model
                or _fit_config(trial.base_model, json.loads(record['fit_config']))
                != _fit_config(trial.base_model, trial.fit_config)
                or json.loads(record['inference_config']) != trial.inference_config):
            continue
        for metric in (*METRICS, 'AP'):
            for k in CUTOFFS:
                key = f'{metric}@{k}'
                record[key] = float(record[key])
        if not all(0 <= record[f'{m}@{k}'] <= 1 for m in (*METRICS, 'AP') for k in CUTOFFS):
            continue
        record.update(reused=True, fit_config=json.dumps(trial.fit_config, sort_keys=True, ensure_ascii=False))
        rows[trial.trial_id] = (record, directory, summary_keys.get(trial.trial_id))
    return rows

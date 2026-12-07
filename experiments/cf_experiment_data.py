"""Входы сравнений форматов с общими запросами, связями и ID кандидатов."""

from dataclasses import dataclass
from pathlib import Path

from experiments.dataset_io import Dataset, build_api_mapping, load_api_catalogue, load_dataset
from experiments.workflow import file_digest


API_FORMATS = ('full', '4_fields', '4_fields_with_schema')
TABLES = ('apis.parquet', 'requests.parquet', 'interactions.parquet')


@dataclass(frozen=True)
class DatasetLocation:
    dataset: str
    group: str = ''

    @property
    def name(self):
        return f'{self.dataset} {self.group}' if self.group else self.dataset

    def directory(self, root, api_format):
        return Path(root) / 'data' / self.dataset / 'processed' / api_format / self.group


TOOLLENS = DatasetLocation('ToolLens')
TOOLBENCH = tuple(DatasetLocation('ToolBench', group) for group in ('G1', 'G2', 'G3'))
DATASETS = (TOOLLENS, *TOOLBENCH)
SOURCES = (TOOLLENS, TOOLBENCH[-1])


def load_experiment_inputs(root):
    """Загрузить исходный каталог и неизменные подготовленные сплиты."""
    prepared = {}
    provenance = {api_format: {} for api_format in API_FORMATS}
    for location in DATASETS:
        for api_format in API_FORMATS:
            path = location.directory(root, api_format)
            hashes = {name: file_digest(path / name) for name in TABLES}
            provenance[api_format][location] = dict(directory=str(path), hashes=hashes)
            full = provenance['full'][location]['hashes']
            for name in ('requests.parquet', 'interactions.parquet'):
                if hashes[name] != full[name]:
                    raise ValueError(f'{path / name} отличается от той же таблицы в full')

        path = location.directory(root, 'full')
        splits = ('train', 'val', 'test') if location in SOURCES else ('test',)
        data = load_dataset(path, splits=splits)
        missing = [split for split in splits if not data.queries.get(split)]
        if missing:
            raise ValueError(f'{path}: отсутствуют запросы в {", ".join(missing)}')
        prepared[location] = data
    return prepared, provenance


def data_with_catalogues(prepared, provenance, api_format):
    """Подставить описания выбранного формата при тех же ID и сплитах."""
    if api_format == 'full':
        return prepared
    datasets = {}
    for location, data in prepared.items():
        path = provenance[location]['directory']
        corpus = load_api_catalogue(path)
        if corpus.keys() != data.corpus.keys():
            raise ValueError(f'{path}: состав API_id отличается от full')
        datasets[location] = Dataset(corpus, data.queries, data.qrels)
    return datasets


def select_splits(data, *splits):
    return Dataset(data.corpus, {split: data.queries[split] for split in splits},
                   {split: data.qrels[split] for split in splits})


def transfer_mappings(prepared):
    """Переиспользовать соответствия из full во всех форматах и направлениях."""
    return {
        (source, target): build_api_mapping(prepared[source].corpus, prepared[target].corpus)
        for source in SOURCES for target in DATASETS if target != source
    }

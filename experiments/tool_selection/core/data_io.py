"""Lightweight dataset and split loader (without matplotlib/sklearn imports)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from experiments.dataset_io import (
    Dataset,
    apply_api_mapping,
    build_api_mapping,
    load_api_catalogue,
    load_dataset,
)

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
API_FORMATS = ("full", "4_fields", "4_fields_with_schema")
TABLES = ("apis.parquet", "requests.parquet", "interactions.parquet")


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class DatasetLocation:
    dataset: str
    group: str = ""

    @property
    def name(self) -> str:
        return f"{self.dataset} {self.group}" if self.group else self.dataset

    def directory(self, root: Path | str, api_format: str) -> Path:
        return Path(root) / "data" / self.dataset / "processed" / api_format / self.group


TOOLLENS = DatasetLocation("ToolLens")
TOOLBENCH = tuple(DatasetLocation("ToolBench", group) for group in ("G1", "G2", "G3"))
DATASETS = (TOOLLENS, *TOOLBENCH)
SOURCES = (TOOLLENS, TOOLBENCH[-1])


def load_experiment_inputs(root: Path | str):
    """Load prepared splits and verify table hashes across API description formats."""
    prepared = {}
    provenance = {api_format: {} for api_format in API_FORMATS}
    for location in DATASETS:
        for api_format in API_FORMATS:
            path = location.directory(root, api_format)
            hashes = {name: file_digest(path / name) for name in TABLES}
            provenance[api_format][location] = dict(directory=str(path), hashes=hashes)
            full = provenance["full"][location]["hashes"]
            for name in ("requests.parquet", "interactions.parquet"):
                if hashes[name] != full[name]:
                    raise ValueError(f"{path / name} differs from full")

        path = location.directory(root, "full")
        splits = ("train", "val", "test") if location in SOURCES else ("test",)
        data = load_dataset(path, splits=splits)
        missing = [split for split in splits if not data.queries.get(split)]
        if missing:
            raise ValueError(f"{path}: missing queries in {', '.join(missing)}")
        prepared[location] = data
    return prepared, provenance


def data_with_catalogues(prepared, provenance, api_format: str):
    if api_format == "full":
        return prepared
    datasets = {}
    for location, data in prepared.items():
        path = provenance[location]["directory"]
        corpus = load_api_catalogue(path)
        if corpus.keys() != data.corpus.keys():
            raise ValueError(f"{path}: API_id set differs from full")
        datasets[location] = Dataset(corpus, data.queries, data.qrels)
    return datasets


def select_splits(data: Dataset, *splits: str) -> Dataset:
    return Dataset(
        data.corpus,
        {split: data.queries[split] for split in splits},
        {split: data.qrels[split] for split in splits},
    )


def transfer_mappings(prepared):
    return {
        (source, target): build_api_mapping(prepared[source].corpus, prepared[target].corpus)
        for source in SOURCES
        for target in DATASETS
        if target != source
    }

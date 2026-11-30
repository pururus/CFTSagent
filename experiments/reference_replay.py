"""Восстановление моделей и энкодера по зафиксированному протоколу запуска."""

from copy import copy
from dataclasses import dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.dataset_io import CachedEncoder, load_dataset
from experiments.model_suite import ModelSpec, fixed_specs, resolve_device, train_suite
from rankers.cf_base import CFBaseRanker


@dataclass
class ReferenceState:
    protocol: dict
    source: object
    encoder: object
    models: dict
    family_grid: dict
    mode: str
    version_differences: dict


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_files(directory, hashes):
    for name, expected in hashes.items():
        path = directory / name
        if not path.is_file() or _digest(path) != expected:
            raise ValueError(f"Файл отличается от исходного прогона: {path}")


def _encoder_hashes(weights, hashes):
    """Проверить конфигурацию, токенизатор и используемые PyTorch-веса."""
    chosen = "model.safetensors" if (weights / "model.safetensors").is_file() else "pytorch_model.bin"
    selected = {
        name: digest for name, digest in hashes.items()
        if not name.startswith((".", "onnx/"))
        and (name.endswith(".json") or name in (chosen, "vocab.txt"))
    }
    if chosen not in selected or "modules.json" not in selected:
        raise ValueError("В архивном manifest отсутствуют веса или modules.json энкодера")
    _check_files(weights, selected)


def _specs(entries):
    factories = {spec.factory.__name__: spec.factory for spec in fixed_specs().values()}
    return {name: ModelSpec(factories[entry["factory"]], dict(entry["config"]))
            for name, entry in entries.items()}


def _matches(models, specs):
    if models is None or set(models) != set(specs):
        return False
    for name, spec in specs.items():
        model = models[name]
        if not isinstance(model, spec.factory):
            return False
        config = model.config if isinstance(model, CFBaseRanker) else vars(model)
        if any(config.get(key) != value for key, value in spec.config.items()):
            return False
    return True


def restore_reference(root, reference_run, weights, *, live_run=None, live_models=None,
                      live_family_grid=None, live_encoder=None):
    """Взять совпадающий живой прогон или повторить его обучение на ToolLens train.

    Старый архив хранит конфигурации и предсказания. Режим reconstruction
    обучает факторы заново по тем же настройкам, что фиксируется в mode.
    """
    root, reference_run, weights = map(lambda path: Path(path).resolve(),
                                     (root, reference_run, weights))
    protocol = _read(reference_run / "protocol.json")
    _check_files(root, {name: digest for name, digest in protocol["source_hashes"].items()
                        if name.startswith("rankers/")})
    _encoder_hashes(weights, protocol["encoder_files"])
    data_dir = root / "data/ToolLens/processed"
    _check_files(data_dir, _read(reference_run / "toollens_data.json"))
    source = load_dataset(data_dir, splits=("train",))
    fixed = _specs(protocol["fixed"])
    selected = _specs(_read(reference_run / "ToolLens/validation/selected_configs.json"))
    specs = {**fixed, **selected}
    fits = pd.read_csv(reference_run / "ToolLens/validation/grid_fits.csv")
    names = fits.loc[fits.status.eq("ok"), "model"].tolist()
    grid_specs = _specs({name: protocol["family"][name] for name in names})
    differences = {}
    for name, expected in protocol["packages"].items():
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = None
        if installed != expected:
            differences[name] = {"reference": expected, "installed": installed}

    same_run = live_run is not None and Path(live_run).resolve() == reference_run
    if same_run and _matches(live_models, specs) and _matches(live_family_grid, grid_specs):
        encoder = live_models["BGE"].encoder
        if encoder is None or (live_encoder is not None and encoder is not live_encoder):
            raise ValueError("Живой энкодер отличается от энкодера моделей исходного прогона")
        return ReferenceState(protocol, source, encoder, live_models, live_family_grid,
                              "live_reference_models", differences)

    bge = fixed["BGE"].config
    device = resolve_device(bge["device"])
    for spec in [*specs.values(), *grid_specs.values()]:
        for key in ("device", "encoder_device"):
            if key in spec.config:
                resolve_device(spec.config[key])
    encoder = CachedEncoder.from_local(weights, device=device, batch_size=bge["batch_size"],
                                       max_length=bge["max_length"])
    grid = {}
    embeddings = identifiers = None
    import torch

    torch.set_num_threads(protocol["cpu_threads"])
    with threadpool_limits(limits=protocol["cpu_threads"]):
        models, _ = train_suite(source, encoder, specs)
        for name, spec in grid_specs.items():
            trained, _ = train_suite(source, encoder, {name: spec})
            model = copy(trained[name])
            if embeddings is None:
                embeddings, identifiers = model.query_embeddings_, model.query_ids_
            model.query_embeddings_, model.query_ids_ = embeddings, identifiers
            del model.targets_, model.row_embeddings_
            grid[name] = model
    return ReferenceState(protocol, source, encoder, models, grid,
                          "reconstructed_from_reference", differences)

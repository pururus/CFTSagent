"""Перенос на ToolBench со средним факторов соседних API."""
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.api_neighbors import NeighborSumRanker, prepare_api_neighbors
from experiments.dataset_io import align_target, load_dataset
from experiments.evaluation import evaluate_suite
from experiments.model_suite import evaluate_family_grid
from experiments.reporting import export_results, plot_run_results
from experiments.workflow import dataset_record, file_digest, write_json
from rankers.cf_base import CFBaseRanker


API_NEIGHBORS = 5
TABLES = ("apis.parquet", "requests.parquet", "interactions.parquet")


def _load_reference_target(root, reference_run, group):
    archived = reference_run / "ToolBench" / group / "data_source.json"
    provenance = json.loads(archived.read_text())
    if "git_commit" in provenance:
        target = load_dataset(provenance["directory"], splits=("test",),
                              git_ref=provenance["git_commit"], repo_root=root)
    else:
        directory = root / "data" / "ToolBench" / "processed" / group
        for name in TABLES:
            if file_digest(directory / name) != provenance["hashes"][name]:
                raise ValueError(f"ToolBench {group}: хэш {name} отличается от архивного")
        target = load_dataset(directory, splits=("test",))
    return target, provenance


def _save_neighbors(directory, mapping, neighbors, target):
    inverse = dict(zip(mapping.aligned_id, mapping.target_id))
    rows = []
    for i, api in enumerate(neighbors.candidate_ids):
        if neighbors.exact[i]:
            continue
        for rank, (source, similarity) in enumerate(
            zip(neighbors.neighbor_ids[i], neighbors.similarities[i]), 1
        ):
            rows.append((inverse[api], int(api), rank, int(source), float(similarity)))
    pd.DataFrame(rows, columns=["target_id", "aligned_id", "rank", "toollens_api_id",
                               "cosine_similarity"]).to_csv(directory / "api_neighbors.csv", index=False)
    positives = target.qrels["test"]
    synthetic_ids = set(neighbors.candidate_ids[~neighbors.exact])
    per_query = [len(synthetic_ids.intersection(links)) / len(links)
                 for links in positives.values() if links]
    summary = {
        "catalogue_size": len(neighbors.candidate_ids),
        "exact_with_train_history": int(neighbors.exact.sum()),
        "synthesized": len(synthetic_ids),
        "synthesized_test_positives_macro": sum(per_query) / len(per_query) if per_query else None,
    }
    write_json(directory / "factor_coverage.json", summary)


def _evaluate_group(root, reference_run, reference, output, group, history, donor_model, weighting):
    directory = output / "ToolBench" / group
    directory.mkdir(parents=True)
    target, provenance = _load_reference_target(root, reference_run, group)
    write_json(directory / "data_source.json", provenance)
    target, mapping = align_target(reference.source, target)
    mapping.to_csv(directory / "api_mapping.csv", index=False)
    dataset_record(target, directory)
    neighbors = prepare_api_neighbors(donor_model, reference.source.corpus, target.corpus,
                                      k=API_NEIGHBORS)
    _save_neighbors(directory, mapping, neighbors, target)

    query_prefix = reference.protocol["query_instruction"]
    reference.encoder.encode([query_prefix + text for text in target.queries["test"].values()])
    models = {}
    controls = {}
    for name, model in reference.models.items():
        if isinstance(model, CFBaseRanker):
            models[name] = NeighborSumRanker(model, neighbors, weighting=weighting)
            controls[name] = f"{name} [exact]"
        else:
            models[name] = model
    comparison = directory / "comparison"
    curves = evaluate_suite(
        {**models, **{control: reference.models[name] for name, control in controls.items()}},
        target, "test", comparison, history, bootstrap_seed=reference.protocol["bootstrap_seed"],
        paired_controls=controls,
    )
    exact = curves[curves.model.isin(controls.values())]
    exact.to_csv(comparison / "exact_match_curves.csv", index=False)
    context = f"ToolBench {group} test · усреднение факторов {API_NEIGHBORS} API ({weighting})"
    table = export_results(curves[curves.model.isin(models)], comparison, context=context)

    family_directory = directory / "family"
    family_curves = evaluate_family_grid(
        reference.family_grid, target, split="test", artifact_dir=family_directory / "per_query",
        candidate_factors=lambda model: neighbors.factors_for(model, weighting=weighting),
    )
    export_results(family_curves, family_directory, family_grid=True, context=context)
    return table


def run_api_neighbor_transfer(root, reference_run, reference, *,
                              groups=("G1", "G2", "G3"), weighting="uniform"):
    """Оценить усреднение пяти соседних факторов на архивных тестовых сплитах."""
    if weighting not in ("uniform", "cosine"):
        raise ValueError("Вес соседей API должен быть uniform или cosine")
    root, reference_run = Path(root).resolve(), Path(reference_run).resolve()
    groups = tuple(groups)
    output = root / "output" / "toollens_api_neighbors" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    output.mkdir(parents=True)
    write_json(output / "protocol.json", {
        "reference_run": str(reference_run.relative_to(root)),
        "reference_protocol_sha256": file_digest(reference_run / "protocol.json"),
        "model_source": reference.mode,
        "encoder_files": reference.protocol["encoder_files"],
        "version_differences": reference.version_differences,
        "seed": reference.protocol["seed"],
        "bootstrap_seed": reference.protocol["bootstrap_seed"],
        "cpu_threads": reference.protocol["cpu_threads"],
        "api_neighbors": API_NEIGHBORS,
        "neighbor_metric": "cosine",
        "factor_aggregation": "unweighted_mean" if weighting == "uniform" else "cosine_weighted_mean",
        "api_neighbor_weighting": weighting,
        "registered_exact_matches": "original_train_factor_when_available",
        "source_train": "ToolLens train",
        "target_split": "ToolBench test",
        "groups": list(groups),
    })
    history = {api for links in reference.source.qrels["train"].values() for api in links}
    donor_model = next(model for model in reference.models.values() if isinstance(model, CFBaseRanker))
    tables = {}
    with threadpool_limits(limits=reference.protocol["cpu_threads"]):
        for group in groups:
            print(f"{group} · {output}", flush=True)
            tables[group] = _evaluate_group(root, reference_run, reference, output, group,
                                            history, donor_model, weighting)
    plot_run_results(output, groups=groups, reference_run=reference_run,
                     label=f" · усреднение факторов {API_NEIGHBORS} API ({weighting})")
    return output, tables

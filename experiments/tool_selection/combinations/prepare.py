"""Hold out unseen combinations without withholding individual ToolBench APIs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import hashlib
import math
import os
from pathlib import Path

from ..data import DataError, _atomic_json, near_duplicate_clusters
from ..protocol_data import (SPLITS, _combination, _combination_id, _fingerprints,
                             _finish, _load, _load_embedding_archive, _write_dataset)


def prepare_combinations(source: Path, output: Path, seed: int = 42,
                         validation_fraction: float = 0.1,
                         test_fraction: float = 0.1,
                         embeddings: Path | None = None) -> dict:
    if (not 0 < validation_fraction < 1 or not 0 < test_fraction < 1
            or validation_fraction + test_fraction >= 1):
        raise DataError("Validation/test fractions must be positive and sum to less than one")
    if source.resolve() == output.resolve():
        raise DataError("Output must not overwrite the source dataset")
    corpus, queries, fingerprints = _load(source)
    clusters, duplicate_audit = near_duplicate_clusters([row["text"] for row in queries])
    parents = list(range(len(clusters)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first_combination = {}
    for cluster_index, cluster in enumerate(clusters):
        for index in cluster:
            combination = _combination(queries[index])
            if len(combination) > 1:
                previous = first_combination.setdefault(combination, cluster_index)
                parents[find(cluster_index)] = find(previous)
    components = defaultdict(list)
    for cluster_index, cluster in enumerate(clusters):
        components[find(cluster_index)].extend(cluster)
    units = list(components.values())
    support = Counter(endpoint for row in queries for endpoint in row["relevant"])
    unit_support = {i: Counter(endpoint for index in unit for endpoint in queries[index]["relevant"])
                    for i, unit in enumerate(units)}
    candidates = [i for i, unit in enumerate(units)
                  if all(len(queries[index]["relevant"]) > 1 for index in unit)
                  and all(support[endpoint] > count for endpoint, count in unit_support[i].items())]
    candidates.sort(key=lambda i: hashlib.sha256(
        (str(seed) + ":" + ",".join(sorted(queries[index]["id"] for index in units[i]))).encode()).digest())

    def removable(unit_index, remaining):
        return all(remaining[endpoint] > count
                   for endpoint, count in unit_support[unit_index].items())

    initial = None
    for position, first in enumerate(candidates):
        remaining = support.copy()
        remaining.subtract(unit_support[first])
        second = next((other for other in candidates[position + 1:]
                       if removable(other, remaining)), None)
        if second is not None:
            initial = (first, second)
            break
    if initial is None:
        raise DataError("Insufficient independent multi-endpoint components for disjoint "
                        "validation/test combinations with every endpoint retained in train")
    assignments = {i: "train" for i in range(len(units))}
    remaining = support.copy()
    heldout_counts = Counter()
    for unit_index, split in zip(initial, ("test", "validation")):
        assignments[unit_index] = split
        heldout_counts[split] += len(units[unit_index])
        remaining.subtract(unit_support[unit_index])
    targets = {"validation": math.ceil(len(queries) * validation_fraction),
               "test": math.ceil(len(queries) * test_fraction)}
    for unit_index in candidates:
        if assignments[unit_index] != "train" or not removable(unit_index, remaining):
            continue
        eligible = [split for split in ("validation", "test") if heldout_counts[split] < targets[split]]
        if not eligible:
            break
        split = min(eligible, key=lambda value: heldout_counts[value] / targets[value])
        assignments[unit_index] = split
        heldout_counts[split] += len(units[unit_index])
        remaining.subtract(unit_support[unit_index])
    row_splits = {index: assignments[unit_index] for unit_index, unit in enumerate(units) for index in unit}
    result = [{**row, "split": row_splits[index], "combination_id": _combination_id(row["relevant"]),
               "combination_label": "training" if row_splits[index] == "train" else f"held_out_{row_splits[index]}"}
              for index, row in enumerate(queries)]
    combinations = {split: {_combination(row) for row in result if row["split"] == split} for split in SPLITS}
    overlaps = {f"{left}_{right}_combinations": len(combinations[left] & combinations[right])
                for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    missing_support = {endpoint for row in result if row["split"] != "train"
                       for endpoint in row["relevant"] if remaining[endpoint] == 0}
    cross_split = sum(len({row_splits[index] for index in cluster}) > 1 for cluster in clusters)
    if any(overlaps.values()) or missing_support or cross_split:
        raise DataError("Internal combination protocol error: combination, support, or duplicate leakage")
    cluster_rows = [{"cluster_id": i, "query_ids": [queries[index]["id"] for index in cluster],
                     "retained_splits": sorted({row_splits[index] for index in cluster})}
                    for i, cluster in enumerate(clusters) if len(cluster) > 1]
    audit = {"protocol": "toolbench_held_out_combinations", "seed": seed,
             "source_data_sha256": fingerprints,
             "requested_query_fractions": {"validation": validation_fraction, "test": test_fraction},
             "target_query_counts": targets,
             "query_target_shortfall": {split: max(0, targets[split] - heldout_counts[split]) for split in targets},
             "combination_components": len(units), "eligible_components": len(candidates),
             "combinations_by_split": {split: len(values) for split, values in combinations.items()},
             "coverage": {"retained_queries": len(result), "source_queries": len(queries),
                          "heldout_endpoints_without_train_support": len(missing_support),
                          "minimum_heldout_endpoint_train_occurrences": min(
                              remaining[endpoint] for row in result if row["split"] != "train"
                              for endpoint in row["relevant"])},
             "duplicates": duplicate_audit,
             "overlaps": {**overlaps, "query_id_split_overlap": 0,
                          "near_duplicate_cluster_split_overlap": cross_split}}
    _write_dataset(output, corpus, result, cluster_rows, audit)
    if embeddings is not None:
        _, metadata = _load_embedding_archive(embeddings, source, corpus, queries)
        destination = output / "embeddings.npz"
        if destination.exists() or destination.is_symlink():
            if not destination.is_symlink() or destination.resolve() != embeddings.resolve():
                raise DataError(f"Refusing to overwrite existing embeddings: {destination}")
        else:
            destination.symlink_to(os.path.relpath(embeddings.resolve(), output.resolve()))
        metadata = {**metadata, "data_sha256": _fingerprints(output),
                    "protocol": "toolbench_held_out_combinations"}
        _atomic_json(output / "embeddings.json", metadata)
    return _finish(output, audit)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Prepared ToolBench directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, help="Reuse source embeddings without re-encoding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    args = parser.parse_args()
    try:
        audit = prepare_combinations(args.source, args.output, args.seed,
                                     args.validation_fraction, args.test_fraction, args.embeddings)
    except Exception as error:
        if args.output.resolve() not in {args.source.resolve()}:
            _atomic_json(args.output / "audit.json", {"protocol": "combinations", "status": "failed",
                                                     "error_type": type(error).__name__, "error": str(error)})
        raise
    print(json.dumps({"protocol": audit["protocol"], "status": audit["status"],
                      "counts": audit["counts"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()

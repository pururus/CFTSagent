"""Transfer ToolBench history to the official ToolLens test with two catalogs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import tempfile

from experiments.tool_selection.core.corpus import (DataError, _alias, _atomic_json, _atomic_jsonl, _checksum,
                    canonical_identity, near_duplicate_clusters)
from experiments.tool_selection.core.splits import (_combination, _combination_id, _fingerprints, _finish,
                             _load, _load_embedding_archive, _write_dataset)


def _map_endpoints(source: list[dict], target: list[dict]) -> tuple[dict[str, str], dict, list[dict]]:
    source_keys = {row["id"]: canonical_identity(*row["identity"]) for row in source}
    target_keys = {canonical_identity(*row["identity"]): row["id"] for row in target}
    source_aliases, target_aliases = defaultdict(list), defaultdict(list)
    for source_id, identity in source_keys.items():
        source_aliases[_alias(identity)].append(source_id)
    for identity, target_id in target_keys.items():
        target_aliases[_alias(identity)].append(target_id)
    mapping, rows, counts = {}, [], Counter()
    for source_id, identity in source_keys.items():
        target_id = target_keys.get(identity)
        method = "exact_canonical_identity"
        alias = _alias(identity)
        if target_id is None:
            method = "unique_upstream_slug_alias"
            if len(source_aliases[alias]) == len(target_aliases[alias]) == 1:
                target_id = target_aliases[alias][0]
            elif target_aliases[alias]:
                counts["ambiguous_alias_source_endpoints"] += 1
        if target_id is None:
            counts["unmapped_source_endpoints"] += 1
            continue
        mapping[source_id] = target_id
        counts[method] += 1
        rows.append({"source_id": "toolbench:" + source_id, "target_id": "toollens:" + target_id,
                     "method": method})
    return mapping, {"source_catalog": len(source), "target_catalog": len(target),
                     "mapped_source_endpoints": len(mapping), "mapped_target_endpoints": len(set(mapping.values())),
                     "unmapped_source_endpoints": counts["unmapped_source_endpoints"],
                     "ambiguous_alias_source_endpoints": counts["ambiguous_alias_source_endpoints"],
                     "exact_canonical_identity": counts["exact_canonical_identity"],
                     "unique_upstream_slug_alias": counts["unique_upstream_slug_alias"]}, rows



def _transfer_embeddings(output: Path, source: Path, target: Path, source_path: Path,
                         target_path: Path, source_corpus: list[dict], source_queries: list[dict],
                         target_corpus: list[dict], target_queries: list[dict],
                         corpus: list[dict], queries: list[dict]) -> dict:
    import numpy as np
    source_matrices, source_metadata = _load_embedding_archive(source_path, source, source_corpus, source_queries)
    target_matrices, target_metadata = _load_embedding_archive(target_path, target, target_corpus, target_queries)
    contract = ("model", "revision", "pooling", "normalization", "query_prefix", "max_length")
    for key in contract:
        if key not in source_metadata or key not in target_metadata or source_metadata[key] != target_metadata[key]:
            raise DataError(f"Source/target embedding encoder contract differs or is missing: {key}")
    dimensions = {matrix.shape[1] for matrices in (source_matrices, target_matrices)
                  for matrix, _ in matrices.values()}
    if len(dimensions) != 1:
        raise DataError("Source/target embedding dimensions disagree")
    dimension = dimensions.pop()
    document_vectors = np.empty((len(corpus), dimension), dtype=np.float32)
    for i, row in enumerate(corpus):
        prefix, original = row["id"].split(":", 1)
        matrices = source_matrices if prefix == "toolbench" else target_matrices
        vectors, index = matrices["corpus"]
        document_vectors[i] = vectors[index[original]]
    query_vectors = np.empty((len(queries), dimension), dtype=np.float32)
    for i, row in enumerate(queries):
        prefix, original = row["id"].split(":", 1)
        matrices = source_matrices if prefix == "toolbench" else target_matrices
        vectors, index = matrices["query"]
        query_vectors[i] = vectors[index[original]]
    path = output / "embeddings.npz"
    fd, temporary = tempfile.mkstemp(dir=output, suffix=".npz")
    os.close(fd)
    try:
        np.savez(temporary, corpus_ids=np.asarray([row["id"] for row in corpus], dtype=str),
                 query_ids=np.asarray([row["id"] for row in queries], dtype=str),
                 corpus=document_vectors, query=query_vectors)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    metadata = {key: source_metadata[key] for key in contract}
    metadata.update({"protocol": "toolbench_to_toollens", "data_sha256": _fingerprints(output),
                     "embedding_sha256": _checksum(path)["sha256"],
                     "source_embeddings": _checksum(source_path), "target_embeddings": _checksum(target_path),
                     "source_metadata": _checksum(source_path.with_suffix(".json")),
                     "target_metadata": _checksum(target_path.with_suffix(".json"))})
    _atomic_json(path.with_suffix(".json"), metadata)
    return {"archive": _checksum(path), "metadata": _checksum(path.with_suffix(".json"))}



def prepare_transfer(source: Path, target: Path, output: Path,
                     source_embeddings: Path | None = None,
                     target_embeddings: Path | None = None, full_source: bool = False) -> dict:
    if output.resolve() in (source.resolve(), target.resolve()):
        raise DataError("Output must not overwrite either prepared input dataset")
    if (source_embeddings is None) != (target_embeddings is None):
        raise DataError("Supply both --source-embeddings and --target-embeddings, or neither")
    source_corpus, source_queries, source_fingerprints = _load(source)
    target_corpus, target_queries, target_fingerprints = _load(target)
    mapping, mapping_audit, mapping_rows = _map_endpoints(source_corpus, target_corpus)
    histories = [row for row in source_queries if row["split"] in ("train", "validation")]
    test = [row for row in target_queries if row["split"] == "test"]
    if not test:
        raise DataError("Target prepared dataset contains no official test queries")
    combined = histories + test
    clusters, duplicate_audit = near_duplicate_clusters([row["text"] for row in combined])
    removed = {}
    for cluster in clusters:
        if any(index >= len(histories) for index in cluster):
            for index in cluster:
                if index < len(histories):
                    removed[index] = "source_cluster_touches_target_test"
        elif any(combined[index]["split"] == "train" for index in cluster):
            for index in cluster:
                if combined[index]["split"] == "validation":
                    removed[index] = "source_validation_cluster_touches_source_train"
    result, excluded, output_by_index = [], [], {}
    for index, row in enumerate(histories):
        missing = sorted(set(row["relevant"]) - mapping.keys())
        reasons = ([removed[index]] if index in removed else []) + (
            ["unmapped_positive_endpoints"] if missing and not full_source else [])
        if reasons:
            excluded.append({"id": "toolbench:" + row["id"], "split": row["split"], "reasons": reasons,
                             "unmapped_positive_ids": ["toolbench:" + endpoint for endpoint in missing]})
            continue
        relevant = sorted({"toollens:" + mapping[endpoint] if endpoint in mapping
                           else "toolbench:" + endpoint for endpoint in row["relevant"]})
        prepared = {**row, "id": "toolbench:" + row["id"], "relevant": relevant,
                    "source_dataset": "toolbench", "combination_id": _combination_id(relevant)}
        output_by_index[index] = prepared
        result.append(prepared)
    warm = {endpoint for row in result if row["split"] == "train" for endpoint in row["relevant"]}
    for index, row in enumerate(test, len(histories)):
        relevant = ["toollens:" + endpoint for endpoint in row["relevant"]]
        warm_relevant = sorted(set(relevant) & warm)
        cold_relevant = sorted(set(relevant) - warm)
        prepared = {**row, "id": "toollens:" + row["id"], "relevant": relevant,
                    "source_dataset": "toollens", "warm_relevant": warm_relevant,
                    "cold_relevant": cold_relevant,
                    "target_label": "mixed" if warm_relevant and cold_relevant else "warm" if warm_relevant else "cold",
                    "combination_id": _combination_id(relevant)}
        output_by_index[index] = prepared
        result.append(prepared)
    cluster_rows, cross_split = [], 0
    for cluster_id, cluster in enumerate(clusters):
        retained_splits = sorted({output_by_index[index]["split"] for index in cluster if index in output_by_index})
        cross_split += len(retained_splits) > 1
        if len(cluster) > 1:
            cluster_rows.append({"cluster_id": cluster_id,
                                 "query_ids": [("toolbench:" if index < len(histories) else "toollens:")
                                               + combined[index]["id"] for index in cluster],
                                 "retained_splits": retained_splits,
                                 "excluded_source_ids": ["toolbench:" + combined[index]["id"]
                                                         for index in cluster if index not in output_by_index]})
    if cross_split:
        raise DataError("Internal transfer protocol error: near-duplicate cluster crosses splits")
    corpus = [{**row, "id": "toollens:" + row["id"]} for row in target_corpus]
    if full_source:
        corpus.extend({**row, "id": "toolbench:" + row["id"]}
                      for row in source_corpus if row["id"] not in mapping)
    target_rows = [row for row in result if row["split"] == "test"]
    target_positive = {endpoint for row in target_rows for endpoint in row["relevant"]}
    source_combinations = {_combination(row) for row in result if row["split"] == "train"}
    audit = {"protocol": "toolbench_to_toollens",
             "source_data_sha256": source_fingerprints, "target_data_sha256": target_fingerprints,
             "mapping": mapping_audit,
             "coverage": {"source_queries_total": len(source_queries),
                          "source_train_validation_queries": len(histories),
                          "source_test_queries_not_used": sum(row["split"] == "test" for row in source_queries),
                          "retained_source_queries": len(result) - len(test),
                          "excluded_source_queries": len(excluded),
                          "excluded_source_queries_by_split": dict(Counter(row["split"] for row in excluded)),
                          "excluded_source_queries_by_reason": dict(Counter(reason for row in excluded for reason in row["reasons"])),
                          "official_target_test_queries": len(test), "retained_target_test_queries": len(target_rows),
                          "target_non_test_queries_not_used": len(target_queries) - len(test),
                          "full_source_coverage_claimed": full_source},
             "target_history_coverage": {"warm_catalog_endpoints": len(warm),
                                         "cold_catalog_endpoints": len(corpus) - len(warm),
                                         "warm_unique_test_endpoints": len(target_positive & warm),
                                         "cold_unique_test_endpoints": len(target_positive - warm),
                                         "warm_test_positive_labels": sum(len(row["warm_relevant"]) for row in target_rows),
                                         "cold_test_positive_labels": sum(len(row["cold_relevant"]) for row in target_rows),
                                         "query_labels": dict(Counter(row["target_label"] for row in target_rows))},
             "duplicates": duplicate_audit,
             "overlaps": {"query_id_split_overlap": 0, "near_duplicate_cluster_split_overlap": cross_split,
                          "source_train_target_test_endpoint_overlap": len(target_positive & warm),
                          "target_test_queries_with_seen_train_combination": sum(_combination(row) in source_combinations for row in target_rows)}}
    _write_dataset(output, corpus, result, cluster_rows, audit)
    _atomic_jsonl(output / "endpoint_mapping.jsonl", mapping_rows)
    _atomic_jsonl(output / "excluded_source_queries.jsonl", excluded)
    audit["outputs"].update({name: _checksum(output / name) for name in
                             ("endpoint_mapping.jsonl", "excluded_source_queries.jsonl")})
    if source_embeddings is not None:
        audit["embeddings"] = _transfer_embeddings(
            output, source, target, source_embeddings, target_embeddings,
            source_corpus, source_queries, target_corpus, target_queries, corpus, result)
    return _finish(output, audit)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Prepared ToolBench directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True, help="Prepared ToolLens directory")
    parser.add_argument("--source-embeddings", type=Path, help="Source NPZ and adjacent encoder JSON")
    parser.add_argument("--target-embeddings", type=Path, help="Target NPZ and adjacent encoder JSON")
    parser.add_argument("--full-source", action="store_true", help="Use the full source history and catalog union")
    args = parser.parse_args()
    try:
        audit = prepare_transfer(args.source, args.target, args.output,
                                 args.source_embeddings, args.target_embeddings, args.full_source)
    except Exception as error:
        if args.output.resolve() not in {args.source.resolve(), args.target.resolve()}:
            _atomic_json(args.output / "audit.json", {"protocol": "transfer", "status": "failed",
                                                     "error_type": type(error).__name__, "error": str(error)})
        raise
    print(json.dumps({"protocol": audit["protocol"], "status": audit["status"],
                      "counts": audit["counts"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()

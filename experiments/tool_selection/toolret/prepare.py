"""Download pinned ToolRet data and prepare evaluation splits.

Use the fetch subcommand to download the sources before running prepare.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

from ..data import (DataError, _atomic_json, _atomic_jsonl, _checksum,
                   near_duplicate_clusters, split_clusters)

SOURCES = {
    "ToolRet-Tools": "e06c38c75612b6536bd959e08cdd345894aba6a7",
    "ToolRet-Queries": "b8c76ad3349ff17497b6bdb28bb5b8f61a0f6445",
    "ToolRet-Training-20w": "fdf5a317455b1e60785de7ba587496aa6cc878e4",
}
EXPECTED = {"ToolRet-Tools": 44453, "ToolRet-Queries": 7961,
            "ToolRet-Training-20w": 208826}


def fetch(root: Path):
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    raw = root / "raw" / "toolret"
    os.environ["HF_HOME"] = str(raw / ".huggingface")
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(endpoint="https://huggingface.co")
    records = {}
    for name, revision in SOURCES.items():
        info = api.dataset_info(f"mangopy/{name}", revision=revision, files_metadata=True)
        if info.sha != revision:
            raise DataError(f"Unexpected source revision: {name}: {info.sha}")
        files = []
        for sibling in sorted(info.siblings, key=lambda item: item.rfilename):
            if not (sibling.rfilename.endswith(".parquet") or sibling.rfilename == "README.md"):
                continue
            path = Path(hf_hub_download(f"mangopy/{name}", sibling.rfilename,
                        repo_type="dataset", revision=revision, local_dir=str(raw / name),
                        endpoint="https://huggingface.co"))
            checksum = _checksum(path)
            expected_sha = sibling.lfs.sha256 if sibling.lfs else None
            if checksum["bytes"] != sibling.size or (expected_sha and checksum["sha256"] != expected_sha):
                raise DataError(f"Source checksum/size mismatch: {name}/{sibling.rfilename}")
            if not sibling.lfs and checksum["git_blob_sha1"] != sibling.blob_id:
                raise DataError(f"Git source blob mismatch: {name}/{sibling.rfilename}")
            files.append({"path": str(path.relative_to(raw)), "url":
                          f"https://huggingface.co/datasets/mangopy/{name}/resolve/{revision}/{sibling.rfilename}",
                          "lfs_sha256": expected_sha, "git_blob_sha1_expected": sibling.blob_id,
                          **checksum})
            print(json.dumps({"downloaded": str(path), "bytes": checksum["bytes"]}), flush=True)
        records[name] = {"repository": f"mangopy/{name}", "revision": revision, "files": files}
        _atomic_json(raw / "download_progress.json", records)
    _atomic_json(raw / "download_complete.json", records)
    print(json.dumps({"download": "complete", "manifest": str(raw / "download_complete.json")}), flush=True)


def _canonical(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _parquet_rows(paths, columns):
    import pyarrow.parquet as pq
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
            yield from batch.to_pylist()


def prepare(root: Path, seed: int = 42):
    raw = root / "raw" / "toolret"
    prepared = root / "prepared" / "toolret"
    manifest = json.loads((raw / "download_complete.json").read_text())
    paths = {}
    for name, revision in SOURCES.items():
        source = manifest[name]
        if source["revision"] != revision or source["repository"] != f"mangopy/{name}":
            raise DataError(f"Unexpected ToolRet provenance: {name}")
        paths[name] = []
        for record in source["files"]:
            path = raw / record["path"]
            if _checksum(path)["sha256"] != record["sha256"]:
                raise DataError(f"Staged ToolRet source changed: {path}")
            if path.suffix == ".parquet":
                paths[name].append(path)
        paths[name].sort()

    corpus = []
    documents = {}
    exact = defaultdict(set)
    canonical = defaultdict(set)
    categories = Counter()
    for path in paths["ToolRet-Tools"]:
        for row in _parquet_rows([path], ["id", "documentation"]):
            doc_id, text = row["id"], row["documentation"]
            if not isinstance(doc_id, str) or not doc_id or doc_id in documents:
                raise DataError(f"Invalid/duplicate released ToolRet tool ID: {doc_id!r}")
            if not isinstance(text, str) or not text.strip():
                raise DataError(f"Empty ToolRet documentation: {doc_id}")
            documents[doc_id] = text
            exact[text].add(doc_id)
            key = _canonical(text)
            if key is not None:
                canonical[key].add(doc_id)
            category = path.parent.name
            categories[category] += 1
            corpus.append({"id": doc_id, "text": text, "identity": [category, doc_id]})
    if len(corpus) != EXPECTED["ToolRet-Tools"]:
        raise DataError(f"ToolRet catalog row count differs: {len(corpus)}")

    resolutions = {}
    def resolve(text):
        if not isinstance(text, str):
            return "invalid_positive_type", ()
        if text not in resolutions:
            candidates = exact.get(text)
            method = "exact_text"
            if not candidates:
                key = _canonical(text)
                candidates = canonical.get(key, ()) if key is not None else ()
                method = "complete_canonical_json"
            status = method if len(candidates) == 1 else (
                "ambiguous" if candidates else "unmapped")
            resolutions[text] = (status, tuple(sorted(candidates)))
        return resolutions[text]

    exclusions = []
    mapping_issues = []
    queries = []
    seen_ids = set()
    counts = Counter()
    occurrence_status = Counter()
    benchmark_counts = Counter()
    benchmark_doc_mismatches = []

    def query_text(row):
        text = row["query"]
        return text if isinstance(text, str) and text.strip() else None

    def reserve_id(row):
        query_id = row["id"]
        if not isinstance(query_id, str) or not query_id or query_id in seen_ids:
            raise DataError(f"Invalid/duplicate ToolRet query ID: {query_id!r}")
        seen_ids.add(query_id)
        return query_id

    for path in paths["ToolRet-Queries"]:
        subset = path.parent.name
        for row in _parquet_rows([path], ["id", "query", "labels", "category"]):
            counts["benchmark_source"] += 1
            benchmark_counts[subset] += 1
            query_id = reserve_id(row)
            reason = None
            relevant = set()
            try:
                labels = json.loads(row["labels"])
            except (ValueError, TypeError):
                labels = None
            if not isinstance(labels, list) or not labels:
                reason = "invalid_or_empty_labels"
            else:
                for label in labels:
                    if (not isinstance(label, dict) or not isinstance(label.get("relevance"), (int, float))
                            or not isinstance(label.get("id"), str)):
                        reason = "malformed_label"
                        break
                    if label["relevance"] <= 0:
                        continue
                    doc_id = label["id"]
                    if doc_id not in documents:
                        reason = "positive_id_outside_fixed_catalog"
                        mapping_issues.append({"id": query_id, "positive_id": doc_id, "reason": reason})
                        continue
                    relevant.add(doc_id)
                    if "doc" in label and _canonical(label["doc"]) != _canonical(documents[doc_id]):
                        benchmark_doc_mismatches.append({"id": query_id, "positive_id": doc_id,
                                                        "policy": "released_label_id_is_authoritative"})
            if not relevant and reason is None:
                reason = "no_positive_labels"
            text = query_text(row)
            if text is None:
                reason = reason or "empty_query"
            if reason:
                exclusions.append({"id": query_id, "group": subset, "reason": reason})
                continue
            queries.append({"id": query_id, "text": text, "relevant": sorted(relevant),
                            "split": "test", "group": subset})

    benchmark_retained = len(queries)
    for row in _parquet_rows(paths["ToolRet-Training-20w"], ["id", "query", "positive"]):
        counts["training_source"] += 1
        query_id = reserve_id(row)
        relevant = set()
        positives = row["positive"]
        failed = not isinstance(positives, list) or not positives
        if not failed:
            for index, positive in enumerate(positives):
                status, candidates = resolve(positive)
                occurrence_status[status] += 1
                if status in ("exact_text", "complete_canonical_json"):
                    relevant.add(candidates[0])
                else:
                    failed = True
                    mapping_issues.append({"id": query_id, "positive_index": index, "status": status,
                                           "positive_sha256": hashlib.sha256(
                                               str(positive).encode()).hexdigest(),
                                           "candidate_ids": list(candidates)})
        text = query_text(row)
        if failed or text is None:
            exclusions.append({"id": query_id, "group": "ToolRet-Training-20w",
                               "reason": "incomplete_positive_mapping" if failed else "empty_query"})
            continue
        queries.append({"id": query_id, "text": text, "relevant": sorted(relevant),
                        "split": "train", "group": "ToolRet-Training-20w"})
    if (counts["benchmark_source"] != EXPECTED["ToolRet-Queries"]
            or counts["training_source"] != EXPECTED["ToolRet-Training-20w"]):
        raise DataError(f"ToolRet source row counts differ: {dict(counts)}")
    mapping = {
        **dict(counts), "benchmark_fully_mapped": benchmark_retained,
        "training_fully_mapped": len(queries) - benchmark_retained,
        "training_complete_query_fraction": (len(queries) - benchmark_retained) / counts["training_source"],
        "positive_occurrences": dict(sorted(occurrence_status.items())),
        "unique_positive_documents": dict(sorted(Counter(v[0] for v in resolutions.values()).items())),
        "catalog_exact_ambiguous_documents": sum(len(v) > 1 for v in exact.values()),
        "catalog_canonical_ambiguous_documents": sum(len(v) > 1 for v in canonical.values()),
        "benchmark_document_mismatch_count": len(benchmark_doc_mismatches),
    }
    _atomic_json(prepared / "mapping_coverage.json", mapping)
    _atomic_jsonl(prepared / "mapping_issues.jsonl", mapping_issues)
    _atomic_jsonl(prepared / "benchmark_document_mismatches.jsonl", benchmark_doc_mismatches)
    print(json.dumps({"mapping_coverage": mapping}), flush=True)

    clusters, duplicate_audit = near_duplicate_clusters([row["text"] for row in queries])
    external = []
    external_sources = {}
    for dataset in ("toolbench", "toollens"):
        path = root / "prepared" / dataset / "queries.jsonl"
        external_sources[dataset] = {"path": path.relative_to(root).as_posix(), **_checksum(path)}
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                external.append({"id": f"{dataset}:{row['id']}", "text": row["text"],
                                 "dataset": dataset, "split": row["split"]})
    combined = queries + external
    overlap_clusters, overlap_audit = near_duplicate_clusters([row["text"] for row in combined])
    external_overlap_counts = Counter()
    for cluster in overlap_clusters:
        prior_splits = sorted({f"{external[i - len(queries)]['dataset']}/"
                               f"{external[i - len(queries)]['split']}"
                               for i in cluster if i >= len(queries)})
        for i in cluster:
            if i < len(queries):
                queries[i]["external_overlap"] = prior_splits
                for prior in prior_splits:
                    external_overlap_counts[(queries[i]["group"], queries[i]["split"], prior)] += 1
    removed = set()
    train_clusters = []
    duplicate_rows = []
    for cluster_id, cluster in enumerate(clusters):
        tests = [i for i in cluster if queries[i]["split"] == "test"]
        trains = [i for i in cluster if queries[i]["split"] == "train"]
        if tests:
            for i in trains:
                removed.add(i)
                exclusions.append({"id": queries[i]["id"], "group": queries[i]["group"],
                                   "reason": "train_near_duplicate_toolret_test",
                                   "cluster_id": cluster_id})
        elif trains:
            train_clusters.append(trains)
        if len(cluster) > 1:
            duplicate_rows.append({
                "cluster_id": cluster_id, "query_ids": [queries[i]["id"] for i in cluster],
                "removed_ids": [queries[i]["id"] for i in cluster if i in removed]})
    train_size = sum(map(len, train_clusters))
    assignments = split_clusters(train_clusters, train_size, seed, (0.9, 0.1, 0))
    retained = []
    for i, row in enumerate(queries):
        if i not in removed:
            retained.append({**row, "split": assignments.get(i, "test")})
    for cluster in clusters:
        splits = {assignments.get(i, "test") for i in cluster if i < len(queries) and i not in removed}
        if len(splits) > 1:
            raise DataError("ToolRet near-duplicate cluster crosses retained splits")

    seen_tools = {doc for row in retained if row["split"] == "train" for doc in row["relevant"]}
    subsets = {}
    for subset in sorted(benchmark_counts):
        rows = [row for row in retained if row["group"] == subset and row["split"] == "test"]
        warmth = Counter()
        for row in rows:
            seen = sum(doc in seen_tools for doc in row["relevant"])
            warmth["warm" if seen == len(row["relevant"]) else "cold" if seen == 0 else "mixed"] += 1
        positives = {doc for row in rows for doc in row["relevant"]}
        subsets[subset] = {"source_queries": benchmark_counts[subset], "retained_test_queries": len(rows),
                           "warm_queries": warmth["warm"], "cold_queries": warmth["cold"],
                           "mixed_queries": warmth["mixed"], "positive_tools": len(positives),
                           "train_seen_positive_tools": len(positives & seen_tools)}
    retained_overlap_counts = Counter((row["group"], row["split"], prior)
                                      for row in retained for prior in row["external_overlap"])

    def overlap_count_rows(counts):
        return [{"group": group, "toolret_split": split, "prior_dataset_split": prior,
                 "queries": count}
                for (group, split, prior), count in sorted(counts.items())]

    split_counts = Counter(row["split"] for row in retained)
    supported = bool(split_counts["train"] and split_counts["validation"] and split_counts["test"])
    audit = {
        "dataset": "toolret", "sources": manifest, "seed": seed,
        "full_catalog": len(corpus), "catalog_categories": dict(categories),
        "mapping": mapping, "external_sources": external_sources,
        "external_overlap": {
            "clustering": overlap_audit,
            "source_counts": overlap_count_rows(external_overlap_counts),
            "retained_counts": overlap_count_rows(retained_overlap_counts)},
        "duplicates": {**duplicate_audit,
                       "cross_split_duplicate_clusters": 0},
        "splits": dict(split_counts), "subsets": subsets,
        "supervised_protocol_supported": supported,
        "excluded_queries": len(exclusions), "exclusions_file": "excluded_queries.jsonl",
    }
    _atomic_jsonl(prepared / "corpus.jsonl", sorted(corpus, key=lambda row: row["id"]))
    _atomic_jsonl(prepared / "queries.jsonl", sorted(retained, key=lambda row: row["id"]))
    _atomic_jsonl(prepared / "duplicate_clusters.jsonl", duplicate_rows)
    _atomic_jsonl(prepared / "excluded_queries.jsonl", exclusions)
    audit["prepared_sha256"] = {name: _checksum(prepared / name) for name in (
        "corpus.jsonl", "queries.jsonl", "duplicate_clusters.jsonl", "excluded_queries.jsonl",
        "mapping_coverage.json", "mapping_issues.jsonl", "benchmark_document_mismatches.jsonl")}
    _atomic_json(prepared / "audit.json", audit)
    print(json.dumps({"prepared": str(prepared), "splits": dict(split_counts),
                      "supervised_protocol_supported": supported, "excluded_queries": len(exclusions)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "prepare"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.root)
    else:
        prepare(args.root, args.seed)


if __name__ == "__main__":
    main()

"""Download official sources and prepare endpoint-level, leakage-controlled retrieval data.

The pure normalization and clustering functions do not download anything.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata
import urllib.request

COLT_REVISION = "bbec292c38cabe3fbae098f50cc31b2e9f7e8fca"
TOOLLENS_BLOBS = {
    "corpus.jsonl": "6591c45d7dd7c55305c6affae05416c21210c31c",
    "queries.jsonl": "cb3afed5339900ab975bfbd83f37979ded57f7b8",
    "qrels/train.tsv": "dc7780ab8534c5209ff458c8c52e41da3e52fff4",
    "qrels/test.tsv": "393145b5647f7158ad52c72a7d63b88535a66076",
}
DUPLICATE_THRESHOLD = 0.8


class DataError(ValueError):
    """Signal source data that cannot be mapped without changing the task.

    The inherited ``ValueError`` constructor carries the diagnostic message.
    """


def canonical_identity(tool_name: str, api_name: str) -> tuple[str, str]:
    result = tuple(" ".join(unicodedata.normalize("NFKC", str(x)).split()).casefold()
                   for x in (tool_name, api_name))
    if not all(result):
        raise DataError(f"Empty endpoint identity: {(tool_name, api_name)!r}")
    return result


def endpoint_id(identity: tuple[str, str]) -> str:
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


def _slug(value: str, api: bool = False) -> str:
    value = re.sub(r"[^\u4e00-\u9fa5^a-z^A-Z^0-9^_]", "_", value)
    value = re.sub(r"_+", "_", value).lower().strip("_")
    if value and value[0].isdigit():
        value = "get_" + value
    if api and value in {"from", "class", "return", "false", "true", "id", "and"}:
        value = "is_" + value
    return value


def _alias(identity: tuple[str, str]) -> tuple[str, str]:
    return _slug(identity[0]), _slug(identity[1], api=True)


def normalized_tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    tokens = normalized_tokens(text)
    if len(tokens) < 5:
        return frozenset({tokens})
    return frozenset(tokens[i:i + 5] for i in range(len(tokens) - 4))


def near_duplicate_clusters(texts: list[str], threshold: float = DUPLICATE_THRESHOLD
                            ) -> tuple[list[list[int]], dict]:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    unique: dict[tuple[str, ...], list[int]] = {}
    for i, text in enumerate(texts):
        unique.setdefault(normalized_tokens(text), []).append(i)
    members = list(unique.values())
    sets = [_shingles(texts[indices[0]]) for indices in members]
    frequencies = Counter(shingle for value in sets for shingle in value)
    parents = list(range(len(sets)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    postings: dict[tuple[str, ...], list[int]] = defaultdict(list)
    candidates_checked = matches = 0
    for i in sorted(range(len(sets)), key=lambda j: (len(sets[j]), j)):
        value = sets[i]
        prefix_size = len(value) - math.ceil(threshold * len(value)) + 1
        prefix = sorted(value, key=lambda x: (frequencies[x], x))[:prefix_size]
        candidates = set()
        for shingle in prefix:
            candidates.update(j for j in postings[shingle]
                              if len(sets[j]) >= threshold * len(value))
        for j in sorted(candidates):
            candidates_checked += 1
            intersection = len(value.intersection(sets[j]))
            if intersection / (len(value) + len(sets[j]) - intersection) >= threshold:
                parents[find(i)] = find(j)
                matches += 1
        for shingle in prefix:
            postings[shingle].append(i)
    grouped = defaultdict(list)
    for i, indices in enumerate(members):
        grouped[find(i)].extend(indices)
    clusters = sorted((sorted(x) for x in grouped.values()), key=lambda x: x[0])
    return clusters, {
        "algorithm": "exact_rare_first_prefix_jaccard_connected_components",
        "token_ngram": 5, "threshold": threshold,
        "normalization": "NFKC, casefold, Unicode word tokens",
        "short_query_policy": "exact_normalized_tokens",
        "candidate_pairs_checked": candidates_checked,
        "near_duplicate_edges": matches,
        "exact_duplicate_rows": len(texts) - len(members),
        "clusters": len(clusters),
        "non_singleton_clusters": sum(len(x) > 1 for x in clusters),
        "largest_cluster": max(map(len, clusters), default=0),
    }


def split_clusters(clusters: list[list[int]], size: int, seed: int = 42,
                   ratios=(0.8, 0.1, 0.1)) -> dict[int, str]:
    if len(ratios) != 3 or any(x < 0 for x in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("ratios must be three nonnegative fractions summing to one")
    names = ("train", "validation", "test")
    targets = [size * x for x in ratios]
    counts = [0, 0, 0]
    assignment = {}
    ordered = sorted(clusters, key=lambda c: (-len(c), hashlib.sha256(
        f"{seed}:{','.join(map(str, c))}".encode()).digest()))
    for cluster in ordered:
        eligible = [j for j, ratio in enumerate(ratios) if ratio > 0]
        chosen = min(eligible, key=lambda j: (counts[j] / targets[j], j))
        for i in cluster:
            assignment[i] = names[chosen]
        counts[chosen] += len(cluster)
    return assignment


def _atomic_json(path: Path, value):
    _atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_jsonl(path: Path, rows):
    _atomic_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _checksum(path: Path) -> dict:
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
            blob.update(block)
    return {"sha256": sha256.hexdigest(), "git_blob_sha1": blob.hexdigest(),
            "bytes": path.stat().st_size}


def _download(url: str, path: Path, expected_blob: str) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".source.json")
    previous = json.loads(lock_path.read_text()) if lock_path.exists() else None
    if not path.exists():
        fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
        os.close(fd)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "cfts-research/1"})
            with urllib.request.urlopen(request, timeout=120) as source, open(temporary, "wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
            actual = _checksum(Path(temporary))
            if actual["git_blob_sha1"] != expected_blob:
                raise DataError(f"Pinned Git blob mismatch for {url}: {actual}")
            if previous and actual["sha256"] != previous["sha256"]:
                raise DataError(f"Source changed since locked download: {url}")
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    actual = _checksum(path)
    if actual["git_blob_sha1"] != expected_blob:
        raise DataError(f"Cached source does not match pinned Git blob: {path}")
    if previous and actual["sha256"] != previous["sha256"]:
        raise DataError(f"Cached source checksum differs from manifest: {path}")
    record = {"url": url, **actual, "expected_git_blob_sha1": expected_blob,
              "integrity_policy": "pinned_git_blob"}
    _atomic_json(lock_path, record)
    return record


def _jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise DataError(f"Invalid JSON {path}:{line_number}") from error


def _query_text(value) -> str:
    if isinstance(value, list):
        if not value:
            raise DataError("Empty query list")
        value = value[0]
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"Missing query text: {value!r}")
    return value.strip()


def normalize_toolbench(groups: dict[str, list[dict]], catalog: list[dict]
                        ) -> tuple[list[dict], list[dict], dict]:
    docs = {}
    variants = defaultdict(set)
    raw_identities = defaultdict(set)
    catalog_keys = set()
    aliases = defaultdict(set)

    def add(api, from_catalog=False):
        key = canonical_identity(api["tool_name"], api["api_name"])
        raw_identities[key].add((str(api["tool_name"]), str(api["api_name"])))
        fields = ("category_name", "tool_name", "api_name", "api_description",
                  "tool_description", "required_parameters", "optional_parameters",
                  "required_params", "optional_params")
        text = json.dumps({name: api[name] for name in fields if name in api},
                          ensure_ascii=False, sort_keys=True)
        variants[key].add(hashlib.sha256(text.encode()).hexdigest())
        docs.setdefault(key, {"id": endpoint_id(key), "identity": list(key), "text": text})
        if from_catalog:
            catalog_keys.add(key)
        aliases[_alias(key)].add(key)
        return key

    for api in catalog:
        add(api, True)
    if not catalog_keys:
        raise DataError("Full ToolBench toolenv endpoint catalog is empty, refusing a subset experiment")
    supplemental = 0
    for group in ("G1", "G2", "G3"):
        for row in groups[group]:
            for api in row["api_list"]:
                key = canonical_identity(api["tool_name"], api["api_name"])
                if key not in docs and len(aliases.get(_alias(key), ())) == 1:
                    continue
                if key not in docs:
                    supplemental += 1
                add(api)

    def resolve(key):
        if key in docs:
            return key
        possible = aliases.get(_alias(key), set())
        if len(possible) != 1:
            raise DataError(f"Unresolved/ambiguous endpoint label {key!r}: {sorted(possible)!r}")
        return next(iter(possible))

    queries = []
    excluded_annotations = []
    seen_ids = set()
    for group in ("G1", "G2", "G3"):
        for index, row in enumerate(groups[group]):
            query_id = f"{group}:{row.get('query_id', index)}"
            if query_id in seen_ids:
                raise DataError(f"Duplicate source query ID {query_id}")
            seen_ids.add(query_id)
            labels = row.get("relevant APIs")
            if (not isinstance(labels, list) or not labels
                    or any(not isinstance(pair, (list, tuple)) or len(pair) != 2
                           or not all(isinstance(value, str) and value.strip() for value in pair)
                           for pair in labels)):
                excluded_annotations.append({"id": query_id, "labels": labels,
                                             "reason": "invalid_endpoint_identities"})
                continue
            available = {resolve(canonical_identity(api["tool_name"], api["api_name"]))
                         for api in row["api_list"]}
            relevant = set()
            for pair in labels:
                key = resolve(canonical_identity(*pair))
                if key not in available:
                    raise DataError(f"Positive endpoint absent from api_list for {query_id}: {pair!r}")
                relevant.add(docs[key]["id"])
            queries.append({"id": query_id, "text": _query_text(row["query"]),
                            "relevant": sorted(relevant), "group": group})
    audit = {
        "source_queries": sum(len(rows) for rows in groups.values()),
        "retained_queries": len(queries),
        "excluded_invalid_annotations": excluded_annotations,
        "full_catalog_endpoints": len(catalog_keys),
        "instruction_only_endpoints": supplemental,
        "description_variant_identities": sum(len(x) > 1 for x in variants.values()),
        "canonicalized_raw_identity_variants": [
            {"identity": list(key), "raw": sorted(values)}
            for key, values in sorted(raw_identities.items()) if len(values) > 1],
        "ambiguous_slug_aliases": [{"alias": list(key), "identities": sorted(values)}
                                   for key, values in sorted(aliases.items()) if len(values) > 1],
        "unresolved_labels": 0,
    }
    return sorted(docs.values(), key=lambda x: x["id"]), queries, audit


def normalize_toollens(corpus_rows: list[dict], query_rows: list[dict],
                       qrels: dict[str, list[tuple[str, str, float]]]
                       ) -> tuple[list[dict], list[dict], dict]:
    documents = {}
    remap = {}
    for row in corpus_rows:
        source_id = str(row["_id"])
        if source_id in remap:
            raise DataError(f"Duplicate ToolLens corpus ID {source_id}")
        text = str(row["text"])
        match = re.search(r"(?:^|,\s*)tool_name:\s*(.*?),\s*api_name:\s*(.*?),\s*api_description:", text)
        if not match:
            raise DataError(f"Cannot parse ToolLens endpoint identity: {source_id}: {text[:200]}")
        identity = canonical_identity(*match.groups())
        doc_id = endpoint_id(identity)
        remap[source_id] = doc_id
        documents.setdefault(doc_id, {"id": doc_id, "identity": list(identity), "text": text})
    texts = {}
    for row in query_rows:
        query_id = str(row["_id"])
        text = _query_text(row["text"])
        if query_id in texts:
            raise DataError(f"Duplicate ToolLens query ID {query_id}")
        texts[query_id] = text
    labels = {"train": defaultdict(set), "test": defaultdict(set)}
    for split, rows in qrels.items():
        if split not in labels:
            raise DataError(f"Unsupported ToolLens qrels split {split}")
        for query_id, doc_id, score in rows:
            query_id, doc_id = str(query_id), str(doc_id)
            if query_id not in texts or doc_id not in remap:
                raise DataError(f"Unresolved ToolLens qrel {split}: query={query_id}, endpoint={doc_id}")
            if float(score) > 0:
                labels[split][query_id].add(remap[doc_id])
    overlap = set(labels["train"]) & set(labels["test"])
    queries = []
    for split in ("train", "test"):
        for query_id, relevant in sorted(labels[split].items()):
            if split == "train" and query_id in overlap:
                continue
            queries.append({"id": query_id, "text": texts[query_id],
                            "relevant": sorted(relevant), "split": split, "group": "ToolLens"})
    used = set(labels["train"]) | set(labels["test"])
    return sorted(documents.values(), key=lambda x: x["id"]), queries, {
        "source_corpus_rows": len(corpus_rows),
        "deduplicated_endpoint_rows": len(corpus_rows) - len(documents),
        "source_train_queries": len(labels["train"]),
        "source_test_queries": len(labels["test"]),
        "source_train_test_id_overlap": sorted(overlap),
        "removed_train_id_overlap": len(overlap),
        "queries_without_positive_qrels": len(texts) - len(used),
        "unresolved_labels": 0, "ambiguous_identities": 0,
    }


def assign_splits(queries: list[dict], dataset: str, seed: int = 42
                  ) -> tuple[list[dict], list[dict], dict]:
    clusters, audit = near_duplicate_clusters([row["text"] for row in queries])
    removed = set()
    if dataset == "toolbench":
        assignments = split_clusters(clusters, len(queries), seed)
    elif dataset == "toollens":
        train_clusters = []
        for cluster in clusters:
            if any(queries[i]["split"] == "test" for i in cluster):
                removed.update(i for i in cluster if queries[i]["split"] == "train")
            else:
                train_clusters.append(cluster)
        train_size = sum(map(len, train_clusters))
        assignments = split_clusters(train_clusters, train_size, seed, (8 / 9, 1 / 9, 0))
        assignments.update({i: "test" for i, row in enumerate(queries) if row["split"] == "test"})
    else:
        raise ValueError(dataset)
    output = [{**row, "split": assignments[i]} for i, row in enumerate(queries) if i not in removed]
    cluster_rows = []
    cross_split = 0
    for cluster_id, cluster in enumerate(clusters):
        retained_splits = sorted({assignments[i] for i in cluster if i not in removed})
        cross_split += len(retained_splits) > 1
        if len(cluster) > 1:
            cluster_rows.append({"cluster_id": cluster_id, "query_ids": [queries[i]["id"] for i in cluster],
                                 "retained_splits": retained_splits,
                                 "removed_train_ids": [queries[i]["id"] for i in cluster if i in removed]})
    audit.update({"removed_train_near_test": len(removed), "cross_split_duplicate_clusters": cross_split})
    if cross_split:
        raise DataError("Internal split error: near-duplicate cluster crosses splits")
    return output, cluster_rows, audit


def _read_qrels(path: Path) -> list[tuple[str, str, float]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise DataError(f"Unexpected ToolLens qrels columns: {reader.fieldnames}")
        return [(row["query-id"], row["corpus-id"], float(row["score"])) for row in reader]


def _counts(corpus: list[dict], queries: list[dict]) -> dict:
    by_split = Counter(row["split"] for row in queries)
    training = [row for row in queries if row["split"] == "train"]
    exposed = {endpoint for row in training for endpoint in row["relevant"]}
    return {"catalog": len(corpus), "queries": len(queries),
            "splits": {split: by_split[split] for split in ("train", "validation", "test")},
            "groups": dict(Counter(row["group"] for row in queries)),
            "group_splits": dict(Counter(f"{row['group']}/{row['split']}" for row in queries)),
            "positive_labels": sum(len(row["relevant"]) for row in queries),
            "history": {"train_queries": len(training), "train_positive_endpoints": len(exposed),
                        "train_endpoint_combinations": len({tuple(row["relevant"]) for row in training})}}


def prepare_dataset(root: Path, dataset: str, seed: int = 42) -> dict:
    raw = root / "raw" / dataset
    prepared = root / "prepared" / dataset
    prepared.mkdir(parents=True, exist_ok=True)
    audit = {"dataset": dataset, "seed": seed, "status": "preparing"}
    try:
        if dataset == "toolbench":
            from .toolbench_mirror import load
            groups, catalog, sources = load(raw)
            audit["sources"] = sources
            corpus, queries, normalization = normalize_toolbench(groups, catalog)
        elif dataset == "toollens":
            sources = {}
            for name, blob in TOOLLENS_BLOBS.items():
                url = f"https://raw.githubusercontent.com/quchangle1/COLT/{COLT_REVISION}/datasets/ToolLens/{name}"
                sources[name] = _download(url, raw / name, blob)
            audit["sources"] = {"repository_revision": COLT_REVISION, "files": sources}
            corpus, queries, normalization = normalize_toollens(
                list(_jsonl(raw / "corpus.jsonl")), list(_jsonl(raw / "queries.jsonl")),
                {split: _read_qrels(raw / "qrels" / f"{split}.tsv") for split in ("train", "test")})
        else:
            raise ValueError(dataset)
        audit["normalization"] = normalization
        audit["before_decontamination"] = {"queries": len(queries), "catalog": len(corpus)}
        queries, clusters, split_audit = assign_splits(queries, dataset, seed)
        audit["duplicates"] = split_audit
        audit["counts"] = _counts(corpus, queries)
        audit["overlaps"] = {"query_id_split_overlap": 0,
                             "near_duplicate_cluster_split_overlap": split_audit["cross_split_duplicate_clusters"]}
        corpus_ids = {row["id"] for row in corpus}
        ids = [row["id"] for row in queries]
        if len(ids) != len(set(ids)):
            raise DataError("Prepared query IDs are not unique")
        for row in queries:
            if not row["relevant"] or not set(row["relevant"]) <= corpus_ids:
                raise DataError(f"Unresolved output relevance labels: {row['id']}")
        _atomic_jsonl(prepared / "corpus.jsonl", corpus)
        _atomic_jsonl(prepared / "queries.jsonl", queries)
        _atomic_jsonl(prepared / "duplicate_clusters.jsonl", clusters)
        audit["outputs"] = {name: _checksum(prepared / name)
                            for name in ("corpus.jsonl", "queries.jsonl", "duplicate_clusters.jsonl")}
        audit["status"] = "complete"
        _atomic_json(prepared / "audit.json", audit)
        return audit
    except Exception as error:
        audit.update({"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        _atomic_json(prepared / "audit.json", audit)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Data and download directory")
    parser.add_argument("--dataset", choices=("toolbench", "toollens", "all"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    datasets = ("toollens", "toolbench") if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        audit = prepare_dataset(args.root.expanduser().resolve(), dataset, args.seed)
        print(json.dumps({"dataset": dataset, "status": audit["status"], "counts": audit["counts"]}), flush=True)


if __name__ == "__main__":
    main()

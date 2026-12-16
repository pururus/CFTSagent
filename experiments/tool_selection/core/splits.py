"""Shared prepared data and embedding contracts for ToolBench protocols."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from .corpus import DataError, _atomic_json, _atomic_jsonl, _checksum, _counts, _jsonl, canonical_identity

SPLITS = ("train", "validation", "test")


def _fingerprints(directory: Path) -> dict[str, str]:
    return {f"{name}.jsonl": _checksum(directory / f"{name}.jsonl")["sha256"]
            for name in ("corpus", "queries")}



def _load(directory: Path) -> tuple[list[dict], list[dict], dict]:
    corpus = list(_jsonl(directory / "corpus.jsonl"))
    queries = list(_jsonl(directory / "queries.jsonl"))
    if not corpus or not queries:
        raise DataError(f"Empty prepared dataset: {directory}")
    for kind, rows in (("corpus", corpus), ("queries", queries)):
        if any(not isinstance(row.get("id"), str) or not row["id"]
               or not isinstance(row.get("text"), str) or not row["text"].strip()
               for row in rows):
            raise DataError(f"Invalid {kind} IDs/text in {directory}")
        if len({row["id"] for row in rows}) != len(rows):
            raise DataError(f"Duplicate {kind} IDs in {directory}")
    identities = set()
    for row in corpus:
        identity = row.get("identity")
        if not isinstance(identity, list) or len(identity) != 2:
            raise DataError(f"Missing endpoint identity: {directory}/{row['id']}")
        key = canonical_identity(*identity)
        if key in identities:
            raise DataError(f"Ambiguous canonical endpoint identity: {key}")
        identities.add(key)
    corpus_ids = {row["id"] for row in corpus}
    for row in queries:
        relevant = row.get("relevant")
        if (row.get("split") not in SPLITS or not isinstance(row.get("group"), str)
                or not isinstance(relevant, list) or not relevant
                or not all(isinstance(value, str) for value in relevant)
                or len(relevant) != len(set(relevant))
                or not set(relevant) <= corpus_ids):
            raise DataError(f"Invalid prepared query: {directory}/{row['id']}")
    return corpus, queries, _fingerprints(directory)



def _combination(row: dict) -> tuple[str, ...]:
    return tuple(sorted(row["relevant"]))


def _combination_id(relevant) -> str:
    return hashlib.sha256(json.dumps(sorted(relevant), separators=(",", ":")).encode()).hexdigest()



def _write_dataset(output: Path, corpus: list[dict], queries: list[dict],
                   clusters: list[dict], audit: dict) -> None:
    splits = Counter(row["split"] for row in queries)
    if any(not splits[split] for split in SPLITS):
        raise DataError(f"Protocol requires nonempty train, validation, test: {dict(splits)}")
    if len({row["id"] for row in queries}) != len(queries):
        raise DataError("Protocol produced duplicate query IDs")
    corpus_ids = {row["id"] for row in corpus}
    if any(not row["relevant"] or not set(row["relevant"]) <= corpus_ids for row in queries):
        raise DataError("Protocol produced unresolved positive endpoints")
    output.mkdir(parents=True, exist_ok=True)
    _atomic_jsonl(output / "corpus.jsonl", corpus)
    _atomic_jsonl(output / "queries.jsonl", queries)
    _atomic_jsonl(output / "duplicate_clusters.jsonl", clusters)
    audit["counts"] = _counts(corpus, queries)
    audit["data_sha256"] = _fingerprints(output)
    audit["outputs"] = {name: _checksum(output / name) for name in
                        ("corpus.jsonl", "queries.jsonl", "duplicate_clusters.jsonl")}



def _finish(output: Path, audit: dict) -> dict:
    audit["status"] = "complete"
    _atomic_json(output / "audit.json", audit)
    return audit



def _load_embedding_archive(path: Path, directory: Path, corpus: list[dict], queries: list[dict]):
    import numpy as np
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        raise DataError(f"Embedding reuse requires encoder metadata: {sidecar}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if metadata.get("data_sha256") != _fingerprints(directory):
        raise DataError(f"Embedding input fingerprints do not match prepared data: {path}")
    matrices = {}
    with np.load(path, allow_pickle=False) as archive:
        for name, id_key, rows in (("corpus", "corpus_ids", corpus), ("query", "query_ids", queries)):
            ids, matrix = archive[id_key], archive[name]
            expected = [row["id"] for row in rows]
            if (ids.dtype.kind != "U" or ids.ndim != 1 or len(ids) != len(expected)
                    or len(set(ids.tolist())) != len(ids) or set(ids.tolist()) != set(expected)):
                raise DataError(f"Embedding {id_key} do not match prepared IDs: {path}")
            if matrix.dtype != np.float32 or matrix.ndim != 2 or matrix.shape[0] != len(rows) or not matrix.shape[1]:
                raise DataError(f"Invalid float32 {name} matrix: {path}")
            for start in range(0, len(matrix), 8192):
                block = matrix[start:start + 8192]
                norms = np.einsum("ij,ij->i", block, block)
                if not np.isfinite(block).all() or not np.allclose(norms, 1, atol=2e-3, rtol=0):
                    raise DataError(f"Nonfinite or non-unit {name} embeddings: {path}")
            matrices[name] = (matrix, {value: i for i, value in enumerate(ids.tolist())})
    if matrices["corpus"][0].shape[1] != matrices["query"][0].shape[1]:
        raise DataError(f"Corpus/query embedding dimensions disagree: {path}")
    return matrices, metadata


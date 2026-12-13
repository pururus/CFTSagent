"""Compare history, encoder, and reranking ablations over the full catalog.

Run the comparison with ``python -m experiments.tool_selection.evaluate``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import sparse

from .metrics import METRIC_NAMES, retrieval_metrics, selection_metrics, summarize_metrics

NEIGHBORS = (5, 20, 50, 100)
ALPHAS = (1.0, 0.75, 0.5, 0.25, 0.0)
BETAS = (0.0, 0.1, 0.3)
RERANK_METHODS = ("bge_cooccurrence", "hybrid_cooccurrence", "hybrid_cooccurrence_duplicate")
SMOOTHING_WEIGHTS = (0.0, 0.25, 0.5, 1.0)


@dataclass
class Dataset:
    """Hold catalog records and query data on shared row indices.

    The constructor takes ``corpus`` endpoint records, ``queries`` instruction
    records, and ``relevant`` sets of catalog row indices, one set per query.
    ``corpus_ties`` and ``query_ties`` are stable tie-break keys in row order.
    ``train``, ``validation``, and ``test`` contain query row indices for each
    split. ``fingerprints`` holds hashes identifying the source data.
    """

    corpus: list[dict]
    queries: list[dict]
    relevant: list[set[int]]
    corpus_ties: np.ndarray
    query_ties: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    fingerprints: dict[str, str]


def _json_rows(path: Path) -> tuple[list[dict], str]:
    rows = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows, digest.hexdigest()


def _tie_ranks(ids: list[str]) -> np.ndarray:
    order = sorted(range(len(ids)), key=ids.__getitem__)
    result = np.empty(len(ids), dtype=np.int64)
    result[order] = np.arange(len(ids))
    return result


def load_data(path: Path) -> Dataset:
    corpus, corpus_hash = _json_rows(path / "corpus.jsonl")
    queries, queries_hash = _json_rows(path / "queries.jsonl")
    if not corpus or not queries:
        raise ValueError("Both corpus.jsonl and queries.jsonl must be nonempty")
    for kind, rows in (("corpus", corpus), ("queries", queries)):
        for row in rows:
            if not isinstance(row.get("id"), str) or not isinstance(row.get("text"), str):
                raise ValueError(f"Every {kind} row must have string id and text")
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {kind} IDs")
    corpus_index = {row["id"]: index for index, row in enumerate(corpus)}
    relevant = []
    splits: dict[str, list[int]] = {name: [] for name in ("train", "validation", "test")}
    for index, row in enumerate(queries):
        if row.get("split") not in splits:
            raise ValueError(f"Query {row['id']}: invalid or missing split")
        if not isinstance(row.get("group"), str):
            raise ValueError(f"Query {row['id']}: missing string group")
        ids = row.get("relevant")
        if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
            raise ValueError(f"Query {row['id']}: relevant must be a nonempty list of corpus IDs")
        missing = set(ids) - corpus_index.keys()
        if missing:
            raise ValueError(f"Query {row['id']}: relevant IDs absent from catalog: {sorted(missing)[:5]}")
        relevant.append({corpus_index[item] for item in ids})
        splits[row["split"]].append(index)
    if any(not indices for indices in splits.values()):
        raise ValueError("Nonempty train, validation, and test splits are required")
    return Dataset(
        corpus=corpus,
        queries=queries,
        relevant=relevant,
        corpus_ties=_tie_ranks([row["id"] for row in corpus]),
        query_ties=_tie_ranks([row["id"] for row in queries]),
        train=np.asarray(splits["train"], dtype=np.int64),
        validation=np.asarray(splits["validation"], dtype=np.int64),
        test=np.asarray(splits["test"], dtype=np.int64),
        fingerprints={"corpus.jsonl": corpus_hash, "queries.jsonl": queries_hash},
    )


def load_embeddings(path: Path, data: Dataset) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        corpus = archive["corpus"]
        queries = archive["query"]
        for key, rows in (("corpus_ids", data.corpus), ("query_ids", data.queries)):
            ids = archive[key]
            expected = np.asarray([row["id"] for row in rows])
            if ids.dtype.kind != "U" or ids.shape != expected.shape or not np.array_equal(ids, expected):
                raise ValueError(f"Embedding {key} must be Unicode IDs in prepared-data row order")
    if corpus.ndim != 2 or queries.ndim != 2 or corpus.shape[1] != queries.shape[1]:
        raise ValueError("Corpus and query embeddings must be matrices with equal dimension")
    for name, matrix, rows in (("corpus", corpus, data.corpus), ("query", queries, data.queries)):
        if matrix.dtype != np.float32 or matrix.shape[0] != len(rows) or matrix.shape[1] == 0:
            raise ValueError(f"Embedding {name} must be float32, one nonempty vector per row")
        for start in range(0, len(matrix), 8192):
            block = matrix[start : start + 8192]
            norms = np.einsum("ij,ij->i", block, block)
            if not np.isfinite(block).all() or not np.allclose(norms, 1.0, atol=2e-3, rtol=0):
                raise ValueError(f"Embedding {name} contains nonfinite or non-unit vectors")
    return corpus, queries


def top_indices(scores: np.ndarray, count: int, ties: np.ndarray) -> np.ndarray:
    count = min(count, len(scores))
    if count == len(scores):
        return np.lexsort((ties, -scores))
    threshold = np.partition(scores, len(scores) - count)[len(scores) - count]
    above = np.flatnonzero(scores > threshold)
    equal = np.flatnonzero(scores == threshold)
    needed = count - len(above)
    if needed < len(equal):
        chosen = np.argpartition(ties[equal], needed - 1)[:needed]
        equal = equal[chosen]
    indices = np.concatenate((above, equal))
    return indices[np.lexsort((ties[indices], -scores[indices]))]


def normalized(scores: np.ndarray) -> np.ndarray:
    low = scores.min(axis=1, keepdims=True)
    span = scores.max(axis=1, keepdims=True) - low
    result = scores - low
    np.divide(result, span, out=result, where=span > 0)
    return result


def batches(indices: np.ndarray, size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


def interaction_matrix(data: Dataset, train: np.ndarray) -> sparse.csr_matrix:
    lengths = np.fromiter((len(data.relevant[int(index)]) for index in train), dtype=np.int64)
    indptr = np.concatenate(([0], np.cumsum(lengths)))
    indices = np.fromiter(
        (item for index in train for item in sorted(data.relevant[int(index)])), dtype=np.int32
    )
    return sparse.csr_matrix(
        (np.ones(len(indices), dtype=np.float32), indices, indptr),
        shape=(len(train), len(data.corpus)),
    )


class CollaborativeHistory:
    """Build collaborative scores from training query–endpoint interactions.

    The constructor takes a dataset, training query indices, optional query
    embeddings in dataset order, and the block size for neighbor search.
    ``interactions`` stores training relevance, ``frequency`` counts training
    hits per endpoint, and ``cold`` marks endpoints without hits.
    ``train_embeddings``, ``train_ties``, and ``train_chunk_size`` support
    neighbor search. ``item_graph`` and ``cooccurrence`` start unset.

    ``build_item_neighbors`` links supported endpoints to similar cold ones;
    ``smooth_scores`` propagates scores along those links.
    ``build_cooccurrence`` stores normalized endpoint co-occurrence weights.
    ``nearest`` returns training-row indices and similarities per query.
    ``cf_scores`` converts positive neighbor similarities to endpoint scores
    and flags queries without positive neighbors. ``fuse`` blends semantic
    and collaborative scores, using semantic scores alone for flagged rows.
    """

    def __init__(
        self,
        data: Dataset,
        train: np.ndarray,
        query_embeddings: np.ndarray | None,
        train_chunk_size: int,
    ):
        self.interactions = interaction_matrix(data, train)
        self.frequency = np.asarray(self.interactions.sum(axis=0)).ravel()
        self.cold = self.frequency == 0
        self.train_embeddings = query_embeddings[train] if query_embeddings is not None else None
        self.train_ties = data.query_ties[train]
        self.train_chunk_size = train_chunk_size
        self.cooccurrence: sparse.csr_matrix | None = None
        self.item_graph: sparse.csr_matrix | None = None

    def build_item_neighbors(self, embeddings: np.ndarray, ties: np.ndarray, count: int) -> None:
        warm = np.flatnonzero(~self.cold)
        cold = np.flatnonzero(self.cold)
        count = min(count, len(warm))
        if not count or not len(cold):
            return
        warm_vectors = embeddings[warm]
        rows, columns, weights = [], [], []
        for start in range(0, len(cold), 128):
            targets = cold[start:start + 128]
            similarities = embeddings[targets] @ warm_vectors.T
            for target, scores in zip(targets, similarities):
                neighbors = top_indices(scores, count, ties[warm])
                values = np.maximum(scores[neighbors], 0.0)
                total = values.sum()
                if total > 0:
                    rows.extend(warm[neighbors].tolist())
                    columns.extend([int(target)] * len(neighbors))
                    weights.extend((values / total).tolist())
        self.item_graph = sparse.csr_matrix(
            (np.asarray(weights, dtype=np.float32), (rows, columns)),
            shape=(len(embeddings), len(embeddings)),
        )

    def smooth_scores(self, scores: np.ndarray, weight: float) -> np.ndarray:
        if self.item_graph is None or weight == 0:
            return scores
        return normalized(scores + weight * (self.item_graph.T @ scores.T).T)

    def build_cooccurrence(self) -> None:
        matrix = (self.interactions.T @ self.interactions).tocsr()
        matrix.setdiag(0)
        matrix.eliminate_zeros()
        rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
        matrix.data /= np.sqrt(self.frequency[rows] * self.frequency[matrix.indices])
        matrix.sort_indices()
        self.cooccurrence = matrix

    def nearest(self, queries: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        if self.train_embeddings is None:
            raise ValueError("Nearest-neighbor scoring requires embeddings")
        count = min(count, len(self.train_embeddings))
        best_scores = np.empty((len(queries), 0), dtype=np.float32)
        best_indices = np.empty((len(queries), 0), dtype=np.int64)
        for start in range(0, len(self.train_embeddings), self.train_chunk_size):
            stop = min(start + self.train_chunk_size, len(self.train_embeddings))
            similarities = queries @ self.train_embeddings[start:stop].T
            indices = np.broadcast_to(np.arange(start, stop), similarities.shape)
            all_scores = np.concatenate((best_scores, similarities), axis=1)
            all_indices = np.concatenate((best_indices, indices), axis=1)
            keep = min(count, all_scores.shape[1])
            next_scores = np.empty((len(queries), keep), dtype=np.float32)
            next_indices = np.empty((len(queries), keep), dtype=np.int64)
            for row in range(len(queries)):
                chosen = top_indices(all_scores[row], keep, self.train_ties[all_indices[row]])
                next_scores[row] = all_scores[row, chosen]
                next_indices[row] = all_indices[row, chosen]
            best_scores, best_indices = next_scores, next_indices
        return best_indices, best_scores

    def cf_scores(
        self, indices: np.ndarray, similarities: np.ndarray, count: int
    ) -> tuple[np.ndarray, np.ndarray]:
        count = min(count, indices.shape[1])
        weights = np.maximum(similarities[:, :count], 0.0)
        total = weights.sum(axis=1, keepdims=True)
        np.divide(weights, total, out=weights, where=total > 0)
        weights_matrix = sparse.csr_matrix(
            (
                weights.ravel(),
                indices[:, :count].ravel(),
                np.arange(0, (len(indices) + 1) * count, count),
            ),
            shape=(len(indices), self.interactions.shape[0]),
        )
        scores = (weights_matrix @ self.interactions).toarray()
        return normalized(scores), total[:, 0] == 0

    def fuse(
        self, semantic: np.ndarray, collaborative: np.ndarray, no_neighbors: np.ndarray, alpha: float
    ) -> np.ndarray:
        scores = alpha * semantic + (1.0 - alpha) * collaborative
        scores[no_neighbors] = semantic[no_neighbors]
        return scores


def rerank(
    candidates: np.ndarray,
    scores: np.ndarray,
    cooccurrence: np.ndarray,
    duplicates: np.ndarray | None,
    beta: float,
    duplicate_penalty: float,
    ties: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    if beta == 0 and duplicate_penalty == 0:
        return candidates[:count], scores[:count]
    bonus = np.zeros(len(candidates), dtype=np.float32)
    penalty = np.zeros(len(candidates), dtype=np.float32)
    selected = np.zeros(len(candidates), dtype=np.bool_)
    ranking = np.empty(count, dtype=np.int32)
    marginal = np.empty(count, dtype=np.float32)
    local_ties = ties[candidates]
    for position in range(count):
        current = scores + beta * bonus - duplicate_penalty * penalty
        current[selected] = -np.inf
        chosen = int(top_indices(current, 1, local_ties)[0])
        ranking[position] = candidates[chosen]
        marginal[position] = current[chosen]
        selected[chosen] = True
        np.maximum(bonus, cooccurrence[chosen], out=bonus)
        if duplicates is not None and duplicate_penalty:
            np.maximum(penalty, duplicates[chosen], out=penalty)
    return ranking, marginal


def candidate_features(
    scores: np.ndarray,
    data: Dataset,
    history: CollaborativeHistory,
    corpus_embeddings: np.ndarray,
    candidate_count: int,
    with_duplicates: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    candidates = top_indices(scores, candidate_count, data.corpus_ties)
    if history.cooccurrence is None:
        raise ValueError("Cooccurrence has not been constructed")
    cooccurrence = history.cooccurrence[candidates][:, candidates].toarray()
    duplicate = None
    if with_duplicates:
        vectors = corpus_embeddings[candidates]
        duplicate = np.maximum(vectors @ vectors.T, 0.0)
        np.fill_diagonal(duplicate, 0.0)
    return candidates, scores[candidates], cooccurrence, duplicate


def _objective(scores: np.ndarray, data: Dataset, query_indices: np.ndarray) -> np.ndarray:
    result = np.zeros(2, dtype=np.float64)
    for row, query in enumerate(query_indices):
        ranking = top_indices(scores[row], min(10, len(data.corpus)), data.corpus_ties)
        result += selection_metrics(ranking, data.relevant[int(query)])
    return result


def _search_record(method: str, params: dict, totals: np.ndarray, count: int, stage: str) -> dict:
    return {
        "method": method,
        "stage": stage,
        "params": params,
        "queries": count,
        "FullCoverage@10": float(totals[0] / count),
        "Recall@10": float(totals[1] / count),
        "selected": False,
    }


def _choose(records: list[dict], method: str) -> dict:
    candidates = [record for record in records if record["method"] == method]
    chosen = max(candidates, key=lambda record: (record["FullCoverage@10"], record["Recall@10"]))
    chosen["selected"] = True
    return chosen["params"].copy()


def tune(
    data: Dataset,
    history: CollaborativeHistory,
    corpus_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    batch_size: int,
    candidate_count: int,
) -> tuple[dict[str, dict], list[dict]]:
    cf_totals = {m: np.zeros(2, dtype=np.float64) for m in NEIGHBORS}
    hybrid_totals = {(m, alpha): np.zeros(2, dtype=np.float64) for m in NEIGHBORS for alpha in ALPHAS}
    smooth_totals = {
        (m, alpha, weight): np.zeros(2, dtype=np.float64)
        for m in NEIGHBORS for alpha in ALPHAS for weight in SMOOTHING_WEIGHTS
    } if history.item_graph is not None else {}
    for query_indices in batches(data.validation, batch_size):
        queries = query_embeddings[query_indices]
        semantic = normalized(queries @ corpus_embeddings.T)
        neighbors, similarities = history.nearest(queries, max(NEIGHBORS))
        for m in NEIGHBORS:
            collaborative, no_neighbors = history.cf_scores(neighbors, similarities, m)
            cf = collaborative
            cf_totals[m] += _objective(cf, data, query_indices)
            for alpha in ALPHAS:
                scores = history.fuse(semantic, collaborative, no_neighbors, alpha)
                hybrid_totals[m, alpha] += _objective(scores, data, query_indices)
            if smooth_totals:
                for weight in SMOOTHING_WEIGHTS:
                    smoothed = history.smooth_scores(collaborative, weight)
                    for alpha in ALPHAS:
                        scores = history.fuse(semantic, smoothed, no_neighbors, alpha)
                        smooth_totals[m, alpha, weight] += _objective(scores, data, query_indices)
    records = [
        _search_record("knn_cf", {"m": m}, cf_totals[m], len(data.validation), "cf")
        for m in NEIGHBORS
    ]
    records.extend(
        _search_record("hybrid", {"m": m, "alpha": alpha}, hybrid_totals[m, alpha], len(data.validation), "hybrid")
        for m in NEIGHBORS for alpha in ALPHAS
    )
    chosen = {method: _choose(records, method) for method in ("knn_cf", "hybrid")}
    if smooth_totals:
        records.extend(
            _search_record("hybrid_item_smoothing", {"m": m, "alpha": alpha, "weight": weight},
                           totals, len(data.validation), "item_smoothing")
            for (m, alpha, weight), totals in smooth_totals.items()
        )
        chosen["hybrid_item_smoothing"] = _choose(records, "hybrid_item_smoothing")
    if history.cooccurrence is None:
        return chosen, records

    cooc_totals = {
        (method, beta, penalty): np.zeros(2, dtype=np.float64)
        for method in RERANK_METHODS
        for beta in BETAS
        for penalty in (BETAS if method.endswith("duplicate") else (0.0,))
    }
    m = chosen["hybrid"]["m"]
    alpha = chosen["hybrid"]["alpha"]
    count = min(20, len(data.corpus))
    for query_indices in batches(data.validation, batch_size):
        queries = query_embeddings[query_indices]
        semantic = normalized(queries @ corpus_embeddings.T)
        neighbors, similarities = history.nearest(queries, m)
        collaborative, no_neighbors = history.cf_scores(neighbors, similarities, m)
        hybrid = history.fuse(semantic, collaborative, no_neighbors, alpha)
        for row, query in enumerate(query_indices):
            semantic_features = candidate_features(semantic[row], data, history, corpus_embeddings, candidate_count, False)
            hybrid_features = candidate_features(hybrid[row], data, history, corpus_embeddings, candidate_count, True)
            for key in cooc_totals:
                method, beta, penalty = key
                features = semantic_features if method == "bge_cooccurrence" else hybrid_features
                ranking, _ = rerank(*features, beta, penalty, data.corpus_ties, count)
                cooc_totals[key] += selection_metrics(ranking, data.relevant[int(query)])
    for (method, beta, penalty), totals in cooc_totals.items():
        params: dict = {"beta": beta}
        if method.startswith("hybrid"):
            params.update(chosen["hybrid"])
        if method.endswith("duplicate"):
            params["duplicate_penalty"] = penalty
        records.append(_search_record(method, params, totals, len(data.validation), "rerank_after_frozen_hybrid"))
    for method in RERANK_METHODS:
        chosen[method] = _choose(records, method)
    return chosen, records


class EvaluationContext:
    """Group test queries and relevant endpoints for stratified evaluation.

    The constructor takes the dataset, the active training query indices,
    and their collaborative history. ``data`` retains the dataset and
    ``warm`` marks endpoints supported by training interactions.
    ``combinations`` tracks seen and unseen target sets. ``warm_targets``
    and ``cold_targets`` split relevant endpoints for each test query.
    ``masks`` maps reporting categories and labels to test-row masks.
    ``summarize`` aggregates metrics overall, by query stratum, and by
    endpoint warmth, with optional bootstrap intervals.
    """

    def __init__(self, data: Dataset, train: np.ndarray, history: CollaborativeHistory):
        self.data = data
        self.warm = ~history.cold
        train_combinations = {frozenset(data.relevant[int(index)]) for index in train}
        self.combinations = [
            "seen" if frozenset(data.relevant[int(index)]) in train_combinations else "unseen"
            for index in data.test
        ]
        self.warm_targets = [
            {item for item in data.relevant[int(index)] if self.warm[item]} for index in data.test
        ]
        self.cold_targets = [
            data.relevant[int(index)] - warm for index, warm in zip(data.test, self.warm_targets)
        ]
        self.masks: dict[str, dict[str, np.ndarray]] = {}
        categories: dict[str, list[str | None]] = {
            "group": [data.queries[int(index)]["group"] for index in data.test],
            "tool_count": ["single" if len(data.relevant[int(index)]) == 1 else "multi" for index in data.test],
            "combination": self.combinations,
            "multi_tool_combination": [
                combination if len(data.relevant[int(index)]) > 1 else None
                for index, combination in zip(data.test, self.combinations)
            ],
            "query_warmth": [
                "all_warm" if not cold else "all_cold" if not warm else "mixed"
                for warm, cold in zip(self.warm_targets, self.cold_targets)
            ],
            "declared_combination": [data.queries[int(index)].get("combination") for index in data.test],
        }
        if any("external_overlap" in data.queries[int(index)] for index in data.test):
            categories["prior_benchmark_exposure"] = [
                "overlap" if data.queries[int(index)].get("external_overlap") else "clean"
                for index in data.test]
            categories["prior_train_overlap"] = [
                "overlap" if any(value.endswith("/train") for value in
                                 data.queries[int(index)].get("external_overlap", [])) else "clean"
                for index in data.test]
        for category, labels in categories.items():
            groups = {}
            for label in sorted({item for item in labels if item is not None}):
                groups[str(label)] = np.fromiter((item == label for item in labels), dtype=np.bool_)
            if groups:
                self.masks[category] = groups

    def summarize(
        self,
        values: np.ndarray,
        warm_values: np.ndarray,
        cold_values: np.ndarray,
        bootstrap: int,
        seed: int,
        label: str,
    ) -> dict:
        def summary(matrix: np.ndarray, suffix: str) -> dict:
            return summarize_metrics(matrix, bootstrap=bootstrap, seed=seed, label=f"{label}/{suffix}")

        result = {"overall": summary(values, "overall")}
        for category, groups in self.masks.items():
            result[category] = {
                name: summary(values[mask], f"{category}/{name}") for name, mask in groups.items()
            }
        result["relevant_endpoint_warmth"] = {
            "warm": summary(warm_values[np.isfinite(warm_values[:, 0])], "endpoints/warm"),
            "cold": summary(cold_values[np.isfinite(cold_values[:, 0])], "endpoints/cold"),
        }
        return result


class ResultCollector:
    """Write per-query rankings and accumulate metrics for one test run.

    The constructor opens ``path`` as a gzip JSON Lines ``stream`` and keeps
    the evaluation ``context``. ``values``, ``warm_values``, and ``cold_values``
    hold per-query metrics, and ``count`` tracks recorded predictions.
    ``add`` computes metrics for a test row and writes its ranking record.
    ``finish`` closes the stream, checks completeness, and summarizes metrics.
    """

    def __init__(self, path: Path, context: EvaluationContext):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = gzip.open(path, "wt", encoding="utf-8")
        self.context = context
        shape = (len(context.data.test), len(METRIC_NAMES))
        self.values = np.empty(shape, dtype=np.float32)
        self.warm_values = np.full(shape, np.nan, dtype=np.float32)
        self.cold_values = np.full(shape, np.nan, dtype=np.float32)
        self.count = 0

    def add(self, row: int, ranking: np.ndarray, scores: np.ndarray) -> None:
        context = self.context
        data = context.data
        query = int(data.test[row])
        source = data.queries[query]
        self.values[row] = retrieval_metrics(ranking, data.relevant[query])
        self.warm_values[row] = retrieval_metrics(ranking, context.warm_targets[row])
        self.cold_values[row] = retrieval_metrics(ranking, context.cold_targets[row])
        def metric_dict(values: np.ndarray) -> dict:
            return {name: float(value) for name, value in zip(METRIC_NAMES, values)} if np.isfinite(values[0]) else {}
        record = {
            "id": source["id"],
            "split": "test",
            "group": source["group"],
            "tool_count": "single" if len(data.relevant[query]) == 1 else "multi",
            "combination": context.combinations[row],
            "relevant": sorted(data.corpus[item]["id"] for item in data.relevant[query]),
            "warm_relevant": sorted(data.corpus[item]["id"] for item in context.warm_targets[row]),
            "cold_relevant": sorted(data.corpus[item]["id"] for item in context.cold_targets[row]),
            "metrics": metric_dict(self.values[row]),
            "metrics_warm": metric_dict(self.warm_values[row]),
            "metrics_cold": metric_dict(self.cold_values[row]),
            "ranking": [
                {"id": data.corpus[int(item)]["id"], "score": float(score)}
                for item, score in zip(ranking, scores)
            ],
        }
        if "combination" in source:
            record["declared_combination"] = source["combination"]
        self.stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self.count += 1

    def finish(self, bootstrap: int, seed: int, label: str) -> dict:
        self.stream.close()
        if self.count != len(self.context.data.test):
            raise ValueError("Incomplete test predictions")
        return self.context.summarize(
            self.values, self.warm_values, self.cold_values, bootstrap, seed, label
        )


def evaluate_history(
    data: Dataset,
    train: np.ndarray,
    history: CollaborativeHistory,
    chosen: dict[str, dict],
    corpus_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    output: Path,
    batch_size: int,
    candidate_count: int,
    bootstrap: int,
    seed: int,
    label: str,
) -> dict:
    context = EvaluationContext(data, train, history)
    methods = ["bge", *chosen]
    rerank_methods = tuple(method for method in RERANK_METHODS if method in chosen)
    prediction_dir = Path("predictions") / label
    collectors = {method: ResultCollector(output / prediction_dir / f"{method}.jsonl.gz", context)
                  for method in methods}
    count = min(20, len(data.corpus))
    required_m = sorted({params["m"] for method, params in chosen.items()
                         if method in ("knn_cf", "hybrid", "hybrid_item_smoothing")})
    offset = 0
    for query_indices in batches(data.test, batch_size):
        queries = query_embeddings[query_indices]
        semantic = normalized(queries @ corpus_embeddings.T)
        neighbors, similarities = history.nearest(queries, max(required_m))
        collaborative = {m: history.cf_scores(neighbors, similarities, m) for m in required_m}
        cf = collaborative[chosen["knn_cf"]["m"]][0]
        hybrid = history.fuse(
            semantic, *collaborative[chosen["hybrid"]["m"]], chosen["hybrid"]["alpha"]
        )
        scored = [("bge", semantic), ("knn_cf", cf), ("hybrid", hybrid)]
        if "hybrid_item_smoothing" in chosen:
            params = chosen["hybrid_item_smoothing"]
            base, empty = collaborative[params["m"]]
            smoothed = history.smooth_scores(base, params["weight"])
            scored.append(("hybrid_item_smoothing", history.fuse(
                semantic, smoothed, empty, params["alpha"])))
        for row in range(len(query_indices)):
            for method, scores in scored:
                ranking = top_indices(scores[row], count, data.corpus_ties)
                collectors[method].add(offset + row, ranking, scores[row, ranking])
            if not rerank_methods:
                continue
            semantic_features = candidate_features(
                semantic[row], data, history, corpus_embeddings, candidate_count, False
            )
            hybrid_features = candidate_features(
                hybrid[row], data, history, corpus_embeddings, candidate_count, True
            )
            for method in rerank_methods:
                params = chosen[method]
                features = semantic_features if method == "bge_cooccurrence" else hybrid_features
                ranking, scores = rerank(
                    *features, params["beta"], params.get("duplicate_penalty", 0.0),
                    data.corpus_ties, count,
                )
                collectors[method].add(offset + row, ranking, scores)
        offset += len(query_indices)
    summaries = {}
    for method, collector in collectors.items():
        summaries[method] = {
            "parameters": chosen.get(method, {}),
            "predictions": (prediction_dir / f"{method}.jsonl.gz").as_posix(),
            **collector.finish(bootstrap, seed, label),
        }
    hybrid_collector = collectors["hybrid"]
    semantic_collector = collectors["bge"]
    return {"methods": summaries, "paired_hybrid_minus_bge": context.summarize(
        hybrid_collector.values - semantic_collector.values,
        hybrid_collector.warm_values - semantic_collector.warm_values,
        hybrid_collector.cold_values - semantic_collector.cold_values,
        bootstrap, seed, label,
    )}


def parse_fractions(value: str) -> list[float]:
    try:
        fractions = sorted(set(float(item) for item in value.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated history fractions") from error
    if not fractions or any(not math.isfinite(item) or not 0 < item <= 1 for item in fractions):
        raise argparse.ArgumentTypeError("History fractions must lie in (0, 1]")
    return fractions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared corpus.jsonl and queries.jsonl directory")
    parser.add_argument("--embeddings", type=Path, required=True, help="Normalized BGE or Two-Tower embeddings")
    parser.add_argument("--output", type=Path, required=True, help="Results directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000, help="Query bootstrap replicates")
    parser.add_argument("--history-fractions", type=parse_fractions, default=parse_fractions("0.01,0.05,0.2,1"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-chunk-size", type=int, default=8192)
    parser.add_argument("--cooccurrence", action="store_true", help="Also tune and evaluate co-occurrence reranking")
    parser.add_argument("--rerank-candidates", type=int, default=100, help="Globally retrieved candidate pool, must be >=20")
    parser.add_argument("--item-neighbors", type=int, default=0,
                        help="Add cold-item smoothing ablation using N nearest warm items; 0 disables")
    args = parser.parse_args()
    if args.seed < 0 or args.bootstrap < 0 or args.batch_size < 1 or args.train_chunk_size < 1 or args.rerank_candidates < 20:
        parser.error("seed/bootstrap must be nonnegative; batch/chunk sizes positive; rerank-candidates >=20")
    if args.item_neighbors < 0:
        parser.error("--item-neighbors must be nonnegative")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty, preserve earlier experiment artifacts")
    data = load_data(args.data)
    corpus_embeddings, query_embeddings = load_embeddings(args.embeddings, data)
    encoder = None
    sidecar = args.embeddings.with_suffix(".json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text())
        expected = metadata.get("data_sha256")
        if expected is not None and expected != data.fingerprints:
            raise ValueError("Embedding data fingerprints differ from prepared corpus/queries")
        if metadata.get("model") == "twotower" or ("checkpoint" in metadata and "selected" in metadata):
            selected = metadata["selected"]
            encoder = {"model": "twotower", "seed": metadata["seed"], **{
                key: selected[key] for key in ("optimizer_step", "epoch", "checkpoint_kind", "learning_rate")
                if key in selected
            }}
        elif "model" in metadata:
            encoder = {key: metadata[key] for key in ("model", "revision") if key in metadata}
    args.output.mkdir(parents=True, exist_ok=True)
    permutation = np.random.default_rng(args.seed).permutation(data.train)
    with (args.output / "history_order.jsonl").open("w", encoding="utf-8") as stream:
        for position, index in enumerate(permutation):
            stream.write(json.dumps({"position": position, "id": data.queries[int(index)]["id"]}, ensure_ascii=False) + "\n")
    results = {
        "schema_version": 3,
        "data_sha256": data.fingerprints,
        "implementation_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("evaluate.py", "metrics.py")
        },
        "encoder": encoder,
        "seed": args.seed,
        "bootstrap": {"replicates": args.bootstrap, "confidence": 0.95},
        "catalog_size": len(data.corpus),
        "split_sizes": {"train": len(data.train), "validation": len(data.validation), "test": len(data.test)},
        "parameters": {
            "grids": {"m": list(NEIGHBORS), "alpha": list(ALPHAS), **(
                {"beta": list(BETAS), "duplicate_penalty": list(BETAS)} if args.cooccurrence else {}
            )},
            "cooccurrence": args.cooccurrence,
            "item_smoothing": {
                "neighbors": args.item_neighbors,
                "weights": list(SMOOTHING_WEIGHTS),
            },
            "rerank_candidates": min(args.rerank_candidates, len(data.corpus)) if args.cooccurrence else None,
            "batch_size": args.batch_size,
            "train_chunk_size": args.train_chunk_size,
        },
        "history_fractions": [],
    }
    search_path = args.output / "validation_search.jsonl"
    with search_path.open("w", encoding="utf-8") as search:
        for fraction in args.history_fractions:
            size = max(1, math.ceil(fraction * len(data.train)))
            train = np.sort(permutation[:size])
            label = f"history_{fraction!r}"
            history = CollaborativeHistory(data, train, query_embeddings, args.train_chunk_size)
            if args.cooccurrence:
                history.build_cooccurrence()
            if args.item_neighbors:
                history.build_item_neighbors(corpus_embeddings, data.corpus_ties, args.item_neighbors)
            chosen, records = tune(
                data, history, corpus_embeddings, query_embeddings, args.batch_size, args.rerank_candidates
            )
            for record in records:
                search.write(json.dumps({"history_fraction": fraction, "history_queries": size, **record}, allow_nan=False) + "\n")
            search.flush()
            evaluation = evaluate_history(
                data, train, history, chosen, corpus_embeddings, query_embeddings,
                args.output, args.batch_size, args.rerank_candidates,
                args.bootstrap, args.seed, label,
            )
            results["history_fractions"].append({
                "fraction": fraction,
                "history_queries": size,
                "warm_endpoints": int((~history.cold).sum()),
                "cold_endpoints": int(history.cold.sum()),
                "hyperparameters": chosen,
                **evaluation,
            })
            with (args.output / "results.json").open("w", encoding="utf-8") as stream:
                json.dump(results, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")


if __name__ == "__main__":
    main()

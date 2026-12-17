"""Compute binary-relevance retrieval metrics and query-level percentile bootstrap.
"""

from __future__ import annotations

import hashlib

import numpy as np

from experiments.evaluation import CUTOFFS, METRICS, metric_matrix

_COLUMNS = np.asarray(CUTOFFS) - 1
METRIC_NAMES = tuple(
    f"{name}@{cutoff}"
    for cutoff in CUTOFFS
    for name in METRICS
)


def retrieval_metrics(ranking: np.ndarray, relevant: set[int]) -> np.ndarray:
    if not relevant:
        return np.full(len(METRIC_NAMES), np.nan, dtype=np.float32)
    return metric_matrix([ranking], [relevant])[0, :, _COLUMNS].astype(np.float32).reshape(-1)


def selection_metrics(ranking: np.ndarray, relevant: set[int]) -> tuple[float, float]:
    count = sum(int(item) in relevant for item in ranking[:10])
    return float(count == len(relevant)), count / len(relevant)


def summarize_metrics(
    values: np.ndarray, *, bootstrap: int, seed: int, label: str
) -> dict:
    count = len(values)
    if not count:
        return {"queries": 0, "metrics": {}}
    means = values.mean(axis=0, dtype=np.float64)
    intervals = None
    if bootstrap:
        digest = hashlib.sha256(f"{seed}:{label}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        probability = np.full(count, 1.0 / count, dtype=np.float64)
        samples = np.empty((bootstrap, values.shape[1]), dtype=np.float64)
        chunk_size = max(1, min(32, (16 * 1024 * 1024) // (count * 12)))
        for start in range(0, bootstrap, chunk_size):
            stop = min(start + chunk_size, bootstrap)
            weights = rng.multinomial(count, probability, size=stop - start)
            samples[start:stop] = weights.astype(np.float32) @ values / count
        intervals = np.percentile(samples, [2.5, 97.5], axis=0)
    metrics = {}
    for column, name in enumerate(METRIC_NAMES):
        item = {"mean": float(means[column])}
        if intervals is not None:
            item["ci95"] = [float(intervals[0, column]), float(intervals[1, column])]
        metrics[name] = item
    return {"queries": count, "metrics": metrics}

"""Run retrieval, Two-Tower, hybrid, and co-occurrence experiments.

One invocation handles one (encoder_name, api_format, source) cell:
  - Encoders: bge-small, bge-base
  - API formats: full, 4_fields, 4_fields_with_schema
  - Sources: ToolLens, ToolBench-G3

Evaluates on:
  - validation (full tuning grids + mode comparison)
  - in_domain/test (frozen winners)
  - transfer/<dataset>/<group> (frozen winners on all 3 transfer targets)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.search_plots import save_search_plots
from experiments.exp1_shared import EXP1_ROOT, publish_best
from scipy import sparse
import torch

from experiments.dataset_io import Dataset, apply_api_mapping
from experiments.evaluation import CUTOFFS, METRICS, metric_matrix, paired_intervals
from experiments.tool_selection.core.data_io import (
    API_FORMATS,
    DatasetLocation,
    SOURCES,
    TOOLBENCH,
    TOOLLENS,
    data_with_catalogues,
    load_experiment_inputs,
    select_splits,
    transfer_mappings,
)
from experiments.tool_selection.core.embed_cache import (
    atomic_write_json,
    load_cached_corpus,
    load_cached_queries,
    location_slug,
)
from experiments.tool_selection.core.two_tower import (
    TWO_TOWER_MODES,
    TwoTower,
    TwoTowerModeResult,
    project_vectors,
    topk_from_scores,
    train_two_tower_mode,
)

NEIGHBORS_GRID = (5, 10, 20, 50, 100)
ALPHAS_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
COOC_BETAS_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
COOC_CANDIDATE_COUNT = 100

METRIC_COLUMNS = tuple(f"{metric}@{k}" for metric in METRICS for k in CUTOFFS)
AP_COLUMNS = tuple(f"AP@{k}" for k in CUTOFFS)
SELECTION_COLS = ("FullCoverage@10", "Recall@10", "NDCG@10")


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _trial_id(model: str, fit_cfg: dict, inf_cfg: dict) -> str:
    return hashlib.sha256(_json({"model": model, "fit": fit_cfg, "inf": inf_cfg}).encode("utf-8")).hexdigest()[:16]


def _rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _mean_ap(rankings: list[list[int]], labels: list[set[int]]) -> np.ndarray:
    """Exact copy of experiments/hyperparameter_search.py:_mean_ap."""
    kmax = max(CUTOFFS)
    totals = np.zeros(len(CUTOFFS), dtype=np.float64)
    for ranking, relevant in zip(rankings, labels, strict=True):
        hits = np.fromiter((api in relevant for api in ranking[:kmax]), dtype=np.float64)
        if len(hits) < kmax:
            hits = np.pad(hits, (0, kmax - len(hits)))
        precision = np.cumsum(hits) / np.arange(1, kmax + 1)
        cumulative_ap = np.cumsum(precision * hits)
        for idx, k in enumerate(CUTOFFS):
            totals[idx] += cumulative_ap[k - 1] / min(len(relevant), k)
    return totals / len(labels)


def _min_max_rows(scores: np.ndarray) -> np.ndarray:
    low = scores.min(axis=1, keepdims=True)
    span = scores.max(axis=1, keepdims=True) - low
    out = scores - low
    np.divide(out, span, out=out, where=span > 0)
    return out


def _coverage_table(catalogue: set[int], labels: list[set[int]], train_api_ids: set[int], split: str) -> pd.DataFrame:
    active = [items for items in labels if items]
    positives = np.asarray([len(items) for items in active], dtype=np.float64)
    in_cat = np.asarray([len(items & catalogue) for items in active], dtype=np.float64)
    in_hist = np.asarray([len(items & train_api_ids) for items in active], dtype=np.float64)
    return pd.DataFrame(
        [
            {
                "split": split,
                "queries": len(labels),
                "evaluated_queries": len(active),
                "excluded_no_positive": len(labels) - len(active),
                "catalogue_size": len(catalogue),
                "known_candidates": len(catalogue & train_api_ids),
                "in_catalogue_macro": float((in_cat / positives).mean()),
                "in_catalogue_micro": float(in_cat.sum() / positives.sum()),
                "in_train_history_macro": float((in_hist / positives).mean()),
                "in_train_history_micro": float(in_hist.sum() / positives.sum()),
            }
        ]
    )


def _align_corpus_embeddings(
    raw_ids: np.ndarray,
    raw_vecs: np.ndarray,
    target_corpus: dict[int, dict],
    mapping: pd.DataFrame | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (sorted_aligned_api_ids, aligned_vecs) matching target_corpus keys."""
    raw_index = {int(api_id): idx for idx, api_id in enumerate(raw_ids)}
    if mapping is None:
        aligned_ids = np.asarray(sorted(target_corpus), dtype=np.int64)
        rows = [raw_index[int(i)] for i in aligned_ids]
        return aligned_ids, raw_vecs[rows]
    # mapping: target_id -> aligned_id
    aligned_to_raw = dict(zip(mapping["aligned_id"].astype(int), mapping["target_id"].astype(int), strict=True))
    aligned_ids = np.asarray(sorted(target_corpus), dtype=np.int64)
    rows = [raw_index[aligned_to_raw[int(i)]] for i in aligned_ids]
    return aligned_ids, raw_vecs[rows]


@dataclass
class TrainHistory:
    train_query_ids: np.ndarray
    train_api_ids: np.ndarray
    api_id_to_col: dict[int, int]
    interactions: sparse.csr_matrix  # (n_train_queries, n_train_apis)
    cooccurrence: sparse.csr_matrix  # (n_train_apis, n_train_apis)


def build_train_history(data: Dataset, train_query_ids: np.ndarray) -> TrainHistory:
    """Build binary train interaction matrix and normalized co-occurrence matrix strictly from train."""
    qrels = data.qrels["train"]
    train_api_ids = np.asarray(
        sorted({api for qid in train_query_ids for api, rel in qrels.get(int(qid), {}).items() if rel > 0}),
        dtype=np.int64,
    )
    api_id_to_col = {int(api): idx for idx, api in enumerate(train_api_ids)}
    indptr = [0]
    indices = []
    for qid in train_query_ids:
        pos = sorted(api_id_to_col[api] for api, rel in qrels.get(int(qid), {}).items() if rel > 0)
        indices.extend(pos)
        indptr.append(len(indices))
    interactions = sparse.csr_matrix(
        (np.ones(len(indices), dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(train_query_ids), len(train_api_ids)),
    )
    freq = np.asarray(interactions.sum(axis=0)).ravel().astype(np.float64)
    cooc = (interactions.T @ interactions).tocsr().astype(np.float64)
    cooc.setdiag(0.0)
    cooc.eliminate_zeros()
    rows = np.repeat(np.arange(cooc.shape[0]), np.diff(cooc.indptr))
    denom = np.sqrt(freq[rows] * freq[cooc.indices])
    cooc.data = np.divide(cooc.data, denom, out=np.zeros_like(cooc.data), where=denom > 0).astype(np.float32)
    cooc.sort_indices()
    return TrainHistory(
        train_query_ids=train_query_ids,
        train_api_ids=train_api_ids,
        api_id_to_col=api_id_to_col,
        interactions=interactions,
        cooccurrence=cooc,
    )


def find_nearest_train_queries(
    eval_q_vecs: np.ndarray,
    train_q_vecs: np.ndarray,
    train_q_ids: np.ndarray,
    max_m: int,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-max_m nearest train queries with ascending train_q_id tie-break."""
    n_eval = len(eval_q_vecs)
    max_m = min(max_m, len(train_q_vecs))
    out_idx = np.empty((n_eval, max_m), dtype=np.int64)
    out_sim = np.empty((n_eval, max_m), dtype=np.float32)
    train_t = torch.from_numpy(train_q_vecs).to(device)
    with torch.inference_mode():
        for start in range(0, n_eval, batch_size):
            end = min(start + batch_size, n_eval)
            q_t = torch.from_numpy(eval_q_vecs[start:end]).to(device)
            sims = (q_t @ train_t.T).cpu().numpy()
            for offset, row in enumerate(sims):
                if max_m == len(row):
                    order = np.lexsort((train_q_ids, -row))
                else:
                    thr = np.partition(row, len(row) - max_m)[len(row) - max_m]
                    above = np.flatnonzero(row > thr)
                    equal = np.flatnonzero(row == thr)
                    need = max_m - len(above)
                    if need < len(equal):
                        equal = equal[np.argpartition(train_q_ids[equal], need - 1)[:need]]
                    pool = np.concatenate((above, equal))
                    order = pool[np.lexsort((train_q_ids[pool], -row[pool]))]
                out_idx[start + offset] = order
                out_sim[start + offset] = row[order]
    return out_idx, out_sim


def compute_semantic_scores(
    eval_q_vecs: np.ndarray,
    cand_vecs: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Min-max normalized cosine similarity matrix (n_eval, n_cands) in float32."""
    n_eval = len(eval_q_vecs)
    n_cands = len(cand_vecs)
    out = np.empty((n_eval, n_cands), dtype=np.float32)
    c_t = torch.from_numpy(cand_vecs).to(device)
    with torch.inference_mode():
        for start in range(0, n_eval, batch_size):
            end = min(start + batch_size, n_eval)
            q_t = torch.from_numpy(eval_q_vecs[start:end]).to(device)
            raw = (q_t @ c_t.T).cpu().numpy()
            out[start:end] = _min_max_rows(raw)
    return out


def compute_cf_scores(
    nn_idx: np.ndarray,
    nn_sim: np.ndarray,
    m: int,
    history: TrainHistory,
    cand_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct Query-kNN CF scores aligned to cand_ids, min-max normalized per query."""
    n_eval = len(nn_idx)
    n_cands = len(cand_ids)
    k = min(m, nn_idx.shape[1])
    weights = np.maximum(nn_sim[:, :k], 0.0).astype(np.float32)
    totals = weights.sum(axis=1, keepdims=True)
    no_neighbors = totals[:, 0] == 0.0
    np.divide(weights, totals, out=weights, where=totals > 0)
    w_mat = sparse.csr_matrix(
        (weights.ravel(), nn_idx[:, :k].ravel(), np.arange(0, (n_eval + 1) * k, k, dtype=np.int64)),
        shape=(n_eval, history.interactions.shape[0]),
    )
    train_scores = (w_mat @ history.interactions).toarray().astype(np.float32)

    # Map known candidate columns from train_api_ids -> cand_ids
    cand_cols = []
    train_cols = []
    for c_pos, cid in enumerate(cand_ids):
        t_col = history.api_id_to_col.get(int(cid))
        if t_col is not None:
            cand_cols.append(c_pos)
            train_cols.append(t_col)

    full_scores = np.zeros((n_eval, n_cands), dtype=np.float32)
    if cand_cols:
        full_scores[:, np.asarray(cand_cols, dtype=np.int64)] = train_scores[:, np.asarray(train_cols, dtype=np.int64)]
    return _min_max_rows(full_scores), no_neighbors


def fuse_scores(semantic: np.ndarray, cf: np.ndarray, no_neighbors: np.ndarray, alpha: float) -> np.ndarray:
    scores = alpha * semantic + (1.0 - alpha) * cf
    if np.any(no_neighbors):
        scores[no_neighbors] = semantic[no_neighbors]
    return scores


def rerank_cooc_batch(
    scores: np.ndarray,
    cand_ids: np.ndarray,
    history: TrainHistory,
    beta: float,
    candidate_count: int = COOC_CANDIDATE_COUNT,
    top_k: int = 20,
) -> list[list[int]]:
    """Greedy marginal co-occurrence reranking over top-candidate_count items."""
    if beta == 0.0:
        return topk_from_scores(scores, cand_ids, k=top_k)

    n_cands = len(cand_ids)
    pool_k = min(candidate_count, n_cands)
    out_k = min(top_k, pool_k)
    cand_to_train = np.asarray([history.api_id_to_col.get(int(cid), -1) for cid in cand_ids], dtype=np.int64)
    cooc_dense = history.cooccurrence.toarray()

    rankings: list[list[int]] = []
    for row in scores:
        if pool_k == n_cands:
            cands = np.lexsort((cand_ids, -row))
        else:
            thr = np.partition(row, n_cands - pool_k)[n_cands - pool_k]
            above = np.flatnonzero(row > thr)
            equal = np.flatnonzero(row == thr)
            need = pool_k - len(above)
            if need < len(equal):
                equal = equal[np.argpartition(cand_ids[equal], need - 1)[:need]]
            pool = np.concatenate((above, equal))
            cands = pool[np.lexsort((cand_ids[pool], -row[pool]))]

        local_ids = cand_ids[cands]
        local_scores = row[cands]
        t_cols = cand_to_train[cands]
        warm_pos = np.flatnonzero(t_cols >= 0)

        cooc_sub = np.zeros((pool_k, pool_k), dtype=np.float32)
        if len(warm_pos) >= 2:
            warm_t = t_cols[warm_pos]
            cooc_sub[np.ix_(warm_pos, warm_pos)] = cooc_dense[np.ix_(warm_t, warm_t)]

        bonus = np.zeros(pool_k, dtype=np.float32)
        selected = np.zeros(pool_k, dtype=np.bool_)
        chosen_ids = np.empty(out_k, dtype=np.int64)
        for pos in range(out_k):
            current = local_scores + beta * bonus
            current[selected] = -np.inf
            best_val = current.max()
            tied = np.flatnonzero(current == best_val)
            pick = int(tied[np.argmin(local_ids[tied])])
            chosen_ids[pos] = local_ids[pick]
            selected[pick] = True
            np.maximum(bonus, cooc_sub[pick], out=bonus)
        rankings.append(chosen_ids.tolist())
    return rankings


def _evaluate_rankings(
    model_name: str,
    base_model: str,
    fit_cfg: dict,
    inf_cfg: dict,
    rankings: list[list[int]],
    labels: list[set[int]],
    *,
    fit_s: float,
    prepare_s: float,
    rank_s: float,
) -> tuple[dict, np.ndarray]:
    values = metric_matrix(rankings, labels, kmax=max(CUTOFFS))[:, :, np.asarray(CUTOFFS) - 1]
    means = values.mean(axis=0).ravel()
    ap = _mean_ap(rankings, labels)
    tid = _trial_id(model_name, fit_cfg, inf_cfg)
    fid = _trial_id(base_model, fit_cfg, {})
    rec = {
        "trial_id": tid,
        "fit_id": fid,
        "model": model_name,
        "base_model": base_model,
        "fit_config": _json(fit_cfg),
        "inference_config": _json(inf_cfg),
        "fit_s": float(fit_s),
        "prepare_s": float(prepare_s),
        "rank_s": float(rank_s),
        "status": "ok",
        "reason": "",
        "process_peak_rss_bytes": _rss_bytes(),
    }
    rec.update(zip(METRIC_COLUMNS, [float(x) for x in means], strict=True))
    rec.update(zip(AP_COLUMNS, [float(x) for x in ap], strict=True))
    return rec, values


def _selection_key(rec: dict, *, prefer_smaller_beta: bool = False) -> tuple:
    base = (-rec["FullCoverage@10"], -rec["Recall@10"], -rec["NDCG@10"])
    if prefer_smaller_beta:
        inf = json.loads(rec["inference_config"])
        return (*base, float(inf.get("beta", 0.0)), rec["trial_id"])
    return (*base, rec["trial_id"])


def _save_split_outputs(
    out_dir: Path,
    *,
    split_name: str,
    all_query_ids: np.ndarray,
    eval_query_ids: np.ndarray,
    cand_ids: np.ndarray,
    coverage_df: pd.DataFrame,
    trials_records: list[dict],
    winner_records: dict[str, dict],
    winner_scores: dict[str, np.ndarray],
    winner_rankings: dict[str, list[list[int]]],
    paired_base_map: dict[str, str],
    bootstrap_seed: int,
    train_query_ids: np.ndarray | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record all queries in the split.
    split_rows = []
    if train_query_ids is not None:
        split_rows.extend(("train", int(i)) for i in train_query_ids)
    split_rows.extend((split_name, int(i)) for i in all_query_ids)
    pd.DataFrame(split_rows, columns=["split", "Request_id"]).to_csv(out_dir / "split_ids.csv", index=False)
    pd.DataFrame({"API_id": cand_ids}).to_csv(out_dir / "candidate_ids.csv", index=False)
    coverage_df.to_csv(out_dir / "coverage.csv", index=False)

    columns = [
        "trial_id", "fit_id", "model", "base_model", "fit_config", "inference_config",
        "fit_s", "prepare_s", "rank_s", "status", "reason", "process_peak_rss_bytes",
        *METRIC_COLUMNS, *AP_COLUMNS,
    ]
    pd.DataFrame(trials_records).reindex(columns=columns).to_csv(out_dir / "trials.csv", index=False)
    best_df = pd.DataFrame(winner_records.values()).reindex(columns=columns)
    best_df.to_csv(out_dir / "best.csv", index=False)

    selected = {
        name: {
            "trial_id": rec["trial_id"],
            "base_model": rec["base_model"],
            "fit_config": json.loads(rec["fit_config"]),
            "inference_config": json.loads(rec["inference_config"]),
        }
        for name, rec in winner_records.items()
    }
    atomic_write_json(out_dir / "best_configs.json", selected)

    # Paired bootstrap confidence intervals relative to frozen BGE.
    paired_intervals(winner_scores, seed=bootstrap_seed, reference="BGE").to_csv(
        out_dir / "paired_intervals.csv", index=False
    )

    # Paired bootstrap CIs of each +Cooc / hybrid directly against its exact base model
    valid_pairs = {m: ref for m, ref in paired_base_map.items() if m in winner_scores and ref in winner_scores}
    if valid_pairs:
        diffs = {m: winner_scores[m] - winner_scores[ref] for m, ref in valid_pairs.items()}
        zero = "__zero_control__"
        diffs[zero] = np.zeros_like(next(iter(diffs.values())))
        vs_base = paired_intervals(diffs, seed=bootstrap_seed, reference=zero)
        vs_base = vs_base[vs_base["model"] != zero].copy()
        vs_base["reference"] = vs_base["model"].map(valid_pairs)
        vs_base[["model", "reference", "metric", "k", "delta", "delta_low", "delta_high"]].to_csv(
            out_dir / "paired_vs_base.csv", index=False
        )

    # Save compact predictions for downstream slicing (e.g. Experiment 5)
    pred_arrays = {"request_ids": eval_query_ids}
    pred_index = {}
    for idx, (name, ranks) in enumerate(winner_rankings.items()):
        key = f"m_{idx:02d}"
        pred_arrays[key] = np.asarray(ranks, dtype=np.int64)
        pred_index[key] = name
    np.savez_compressed(out_dir / "predictions.npz", **pred_arrays)
    atomic_write_json(out_dir / "predictions_index.json", pred_index)


def _extract_active_split(data: Dataset, split: str, query_ids: np.ndarray, query_vecs: np.ndarray):
    qrels = data.qrels[split]
    q_index = {int(qid): idx for idx, qid in enumerate(query_ids)}
    all_ids = np.asarray(sorted(data.queries[split]), dtype=np.int64)
    all_labels = [{api for api, rel in qrels.get(int(qid), {}).items() if rel > 0} for qid in all_ids]
    active_mask = np.asarray([bool(lbl) for lbl in all_labels], dtype=bool)
    active_ids = all_ids[active_mask]
    active_labels = [lbl for lbl, ok in zip(all_labels, active_mask) if ok]
    active_vecs = query_vecs[[q_index[int(qid)] for qid in active_ids]]
    return all_ids, all_labels, active_ids, active_labels, active_vecs


def run_cell(
    *,
    repo_root: Path,
    embeddings_dir: Path,
    encoder_name: str,
    api_format: str,
    source_name: str,
    output_root: Path,
    device_str: str = "cuda",
    seed: int = 67,
    bootstrap_seed: int = 68,
    tt_epochs: int = 5,
    tt_learning_rates: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
    tt_positive_weights: tuple[float, ...] = (1.0, 5.0),
    tt_negatives_per_positive: tuple[int, ...] = (1, 3),
    tt_validation_steps: int = 100,
) -> Path:
    if api_format not in API_FORMATS:
        raise ValueError(f"Invalid api_format: {api_format}")
    source = next((loc for loc in SOURCES if loc.name.replace(" ", "-") == source_name or loc.name == source_name), None)
    if source is None:
        raise ValueError(f"Unknown source: {source_name}")
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    started_all = perf_counter()
    prepared, provenance = load_experiment_inputs(repo_root)
    mappings = transfer_mappings(prepared)
    datasets = data_with_catalogues(prepared, provenance[api_format], api_format)
    source_data = datasets[source]
    emb_manifest = json.loads((embeddings_dir / "manifest.json").read_text(encoding="utf-8"))

    run_dir = output_root / encoder_name / api_format / location_slug(source)
    run_dir.mkdir(parents=True, exist_ok=True)

    protocol = {
        "experiment": "exp1_retrieval",
        "encoder_name": encoder_name,
        "encoder_weights": emb_manifest.get("weights"),
        "encoder_dimension": emb_manifest.get("dimension"),
        "api_format": api_format,
        "source": source.name,
        "selected_on": f"{source.name} validation",
        "split_policy": "prepared_splits",
        "seed": seed,
        "bootstrap_seed": bootstrap_seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "source_tables": provenance[api_format][source],
        "grids": {
            "neighbors": list(NEIGHBORS_GRID),
            "alphas": list(ALPHAS_GRID),
            "cooc_betas": list(COOC_BETAS_GRID),
            "cooc_candidate_count": COOC_CANDIDATE_COUNT,
            "two_tower_modes": list(TWO_TOWER_MODES),
            "two_tower_epochs": tt_epochs,
            "two_tower_learning_rates": list(tt_learning_rates),
            "two_tower_positive_weights": list(tt_positive_weights),
            "two_tower_negatives_per_positive": list(tt_negatives_per_positive),
        },
    }
    atomic_write_json(run_dir / "protocol.json", protocol)

    print(f"=== Running {encoder_name} | {api_format} | {source.name} on {device} ===", flush=True)

    # Load source cached query & corpus embeddings
    src_q_ids_map, src_q_vecs_map = load_cached_queries(embeddings_dir, source)
    raw_src_api_ids, raw_src_api_vecs = load_cached_corpus(embeddings_dir, api_format, source)
    src_cand_ids, src_cand_vecs = _align_corpus_embeddings(raw_src_api_ids, raw_src_api_vecs, source_data.corpus, None)

    # Train split
    train_q_ids = np.asarray(sorted(source_data.queries["train"]), dtype=np.int64)
    train_q_index = {int(qid): i for i, qid in enumerate(src_q_ids_map["train"])}
    train_q_vecs = src_q_vecs_map["train"][[train_q_index[int(qid)] for qid in train_q_ids]]

    t_hist_start = perf_counter()
    history = build_train_history(source_data, train_q_ids)
    history_fit_s = perf_counter() - t_hist_start
    train_api_set = set(int(i) for i in history.train_api_ids)

    # Train-only item vectors (no leakage of unseen catalog items into Two-Tower training)
    src_api_pos = {int(cid): i for i, cid in enumerate(src_cand_ids)}
    train_item_vecs = src_cand_vecs[[src_api_pos[int(aid)] for aid in history.train_api_ids]]
    train_positives = [
        np.asarray(
            sorted(history.api_id_to_col[api] for api, rel in source_data.qrels["train"].get(int(qid), {}).items() if rel > 0),
            dtype=np.int64,
        )
        for qid in train_q_ids
    ]

    # Validation split (active queries only for metric aggregation, full split recorded in coverage/split_ids)
    val_all_ids, val_all_labels, val_active_ids, val_labels, val_q_vecs = _extract_active_split(
        source_data, "val", src_q_ids_map["val"], src_q_vecs_map["val"]
    )
    val_coverage = _coverage_table(set(source_data.corpus), val_all_labels, train_api_set, "validation")

    # 1. Train Two-Tower in all 3 regimes (MSE, BPR/random, BPR/semantic)
    tt_results: dict[str, TwoTowerModeResult] = {}
    tt_models: dict[str, TwoTower] = {}
    tt_mode_rows = []
    all_tt_history = []
    dim = src_cand_vecs.shape[1]
    for mode in TWO_TOWER_MODES:
        print(f"Training Two-Tower ({mode})...", flush=True)
        res = train_two_tower_mode(
            mode=mode,
            train_query_vecs=train_q_vecs,
            train_item_vecs=train_item_vecs,
            train_positives=train_positives,
            val_query_vecs=val_q_vecs,
            val_corpus_vecs=src_cand_vecs,
            val_corpus_ids=src_cand_ids,
            val_labels=val_labels,
            device=device,
            seed=seed,
            epochs=tt_epochs,
            learning_rates=tt_learning_rates,
            positive_weights=tt_positive_weights,
            negatives_per_positive_grid=tt_negatives_per_positive,
            validation_steps=tt_validation_steps,
        )
        tt_results[mode] = res
        model = TwoTower(dim).to(device)
        model.load_state_dict(res.state_dict)
        model.eval()
        tt_models[mode] = model
        all_tt_history.extend(res.history)
        tt_mode_rows.append(
            {
                "mode": mode,
                "FullCoverage@10": res.best_record["FullCoverage@10"],
                "Recall@10": res.best_record["Recall@10"],
                "NDCG@10": res.best_record["NDCG@10"],
                "learning_rate": res.best_record["learning_rate"],
                "positive_weight": res.best_record.get("positive_weight"),
                "negatives_per_positive": res.best_record.get("negatives_per_positive"),
                "epoch": res.best_record["epoch"],
                "optimizer_step": res.best_record["optimizer_step"],
                "checkpoint_kind": res.best_record["checkpoint_kind"],
                "fit_s": res.fit_s,
            }
        )

    tt_mode_df = pd.DataFrame(tt_mode_rows)
    best_tt_mode = min(
        TWO_TOWER_MODES,
        key=lambda m: (
            -tt_results[m].best_record["FullCoverage@10"],
            -tt_results[m].best_record["Recall@10"],
            -tt_results[m].best_record["NDCG@10"],
            m,
        ),
    )
    tt_mode_df["is_winner"] = tt_mode_df["mode"] == best_tt_mode
    print(f"Selected Two-Tower winning mode on validation: {best_tt_mode}", flush=True)

    # Save checkpoints & search history
    ckpt_dir = run_dir / "two_tower_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for mode, res in tt_results.items():
        slug = mode.lower().replace("/", "_")
        torch.save(
            {"mode": mode, "dimension": dim, "best_record": res.best_record, "state_dict": res.state_dict},
            ckpt_dir / f"{slug}.pt",
        )
    atomic_write_json(
        run_dir / "two_tower_search_history.json",
        {"winning_mode": best_tt_mode, "records": all_tt_history},
    )
    tt_mode_df.to_csv(run_dir / "two_tower_modes.csv", index=False)

    # Pre-project train queries for winning Two-Tower (used by Two-Tower + Direct Query-kNN CF)
    best_tt_model = tt_models[best_tt_mode]
    tt_train_q_vecs = project_vectors(best_tt_model.query, train_q_vecs, device)

    # 2. Tune all methods on source validation
    print("Tuning Direct Query-kNN CF, Hybrids, and Cooc on validation...", flush=True)
    val_trials: list[dict] = []
    val_winners: dict[str, dict] = {}
    val_winner_scores: dict[str, np.ndarray] = {}
    val_winner_rankings: dict[str, list[list[int]]] = {}

    bge_fit_cfg = {"encoder": encoder_name, "max_length": 512, "pooling": "CLS"}

    # (a) BGE
    t0 = perf_counter()
    val_bge_scores = compute_semantic_scores(val_q_vecs, src_cand_vecs, device)
    val_bge_ranks = topk_from_scores(val_bge_scores, src_cand_ids, k=max(CUTOFFS))
    rank_s = perf_counter() - t0
    rec, mat = _evaluate_rankings("BGE", "BGE", bge_fit_cfg, {}, val_bge_ranks, val_labels, fit_s=0.0, prepare_s=0.0, rank_s=rank_s)
    val_trials.append(rec)
    val_winners["BGE"], val_winner_scores["BGE"], val_winner_rankings["BGE"] = rec, mat, val_bge_ranks

    # (b) Two-Tower (all 3 modes + alias for winner)
    val_tt_scores_best = None
    for mode in TWO_TOWER_MODES:
        t0 = perf_counter()
        model = tt_models[mode]
        q_p = project_vectors(model.query, val_q_vecs, device)
        i_p = project_vectors(model.item, src_cand_vecs, device)
        prep_s = perf_counter() - t0
        t1 = perf_counter()
        sc = compute_semantic_scores(q_p, i_p, device)
        ranks = topk_from_scores(sc, src_cand_ids, k=max(CUTOFFS))
        r_s = perf_counter() - t1
        fit_cfg = {
            "encoder": encoder_name,
            "mode": mode,
            "learning_rate": tt_results[mode].best_record["learning_rate"],
            "positive_weight": tt_results[mode].best_record.get("positive_weight"),
            "negatives_per_positive": tt_results[mode].best_record.get("negatives_per_positive"),
            "epoch": tt_results[mode].best_record["epoch"],
            "optimizer_step": tt_results[mode].best_record["optimizer_step"],
            "checkpoint_kind": tt_results[mode].best_record["checkpoint_kind"],
        }
        m_name = f"Two-Tower ({mode})"
        rec, mat = _evaluate_rankings(m_name, "Two-Tower", fit_cfg, {}, ranks, val_labels, fit_s=tt_results[mode].fit_s, prepare_s=prep_s, rank_s=r_s)
        val_trials.append(rec)
        val_winners[m_name], val_winner_scores[m_name], val_winner_rankings[m_name] = rec, mat, ranks
        if mode == best_tt_mode:
            val_tt_scores_best = sc
            win_fit_cfg = {**fit_cfg, "selected_mode": best_tt_mode}
            rec_w, mat_w = _evaluate_rankings("Two-Tower", "Two-Tower", win_fit_cfg, {}, ranks, val_labels, fit_s=tt_results[mode].fit_s, prepare_s=prep_s, rank_s=r_s)
            val_trials.append(rec_w)
            val_winners["Two-Tower"], val_winner_scores["Two-Tower"], val_winner_rankings["Two-Tower"] = rec_w, mat_w, ranks

    # (c) Direct Query-kNN CF & BGE + Direct Query-kNN CF
    t0 = perf_counter()
    val_bge_nn_idx, val_bge_nn_sim = find_nearest_train_queries(val_q_vecs, train_q_vecs, train_q_ids, max(NEIGHBORS_GRID), device)
    bge_nn_prep_s = perf_counter() - t0
    cf_fit_cfg = {"encoder": encoder_name, "neighbor_weighting": "cosine"}

    val_cf_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    best_cf_choice = None
    best_bge_hyb_choice = None
    for m in NEIGHBORS_GRID:
        t1 = perf_counter()
        cf_sc, no_nn = compute_cf_scores(val_bge_nn_idx, val_bge_nn_sim, m, history, src_cand_ids)
        val_cf_cache[m] = (cf_sc, no_nn)
        cf_ranks = topk_from_scores(cf_sc, src_cand_ids, k=max(CUTOFFS))
        r_s = perf_counter() - t1
        rec, mat = _evaluate_rankings(
            "Direct Query-kNN CF", "Direct Query-kNN CF", cf_fit_cfg, {"m": m},
            cf_ranks, val_labels, fit_s=history_fit_s, prepare_s=bge_nn_prep_s, rank_s=r_s,
        )
        val_trials.append(rec)
        if best_cf_choice is None or _selection_key(rec) < _selection_key(best_cf_choice[0]):
            best_cf_choice = (rec, mat, cf_ranks, m)

        for alpha in ALPHAS_GRID:
            t2 = perf_counter()
            hyb_sc = fuse_scores(val_bge_scores, cf_sc, no_nn, alpha)
            hyb_ranks = topk_from_scores(hyb_sc, src_cand_ids, k=max(CUTOFFS))
            r_h = perf_counter() - t2
            rec_h, mat_h = _evaluate_rankings(
                "BGE + Direct Query-kNN CF", "BGE + Direct Query-kNN CF", cf_fit_cfg, {"m": m, "alpha": alpha},
                hyb_ranks, val_labels, fit_s=history_fit_s, prepare_s=bge_nn_prep_s, rank_s=r_h,
            )
            val_trials.append(rec_h)
            if best_bge_hyb_choice is None or _selection_key(rec_h) < _selection_key(best_bge_hyb_choice[0]):
                best_bge_hyb_choice = (rec_h, mat_h, hyb_ranks, m, alpha, hyb_sc)

    val_winners["Direct Query-kNN CF"], val_winner_scores["Direct Query-kNN CF"], val_winner_rankings["Direct Query-kNN CF"], best_cf_m = best_cf_choice
    val_winners["BGE + Direct Query-kNN CF"], val_winner_scores["BGE + Direct Query-kNN CF"], val_winner_rankings["BGE + Direct Query-kNN CF"], best_bge_hyb_m, best_bge_hyb_alpha, val_bge_hyb_scores = best_bge_hyb_choice

    # (d) Two-Tower + Direct Query-kNN CF (query kNN in learned Two-Tower query space)
    t0 = perf_counter()
    val_tt_q_vecs = project_vectors(best_tt_model.query, val_q_vecs, device)
    val_tt_nn_idx, val_tt_nn_sim = find_nearest_train_queries(val_tt_q_vecs, tt_train_q_vecs, train_q_ids, max(NEIGHBORS_GRID), device)
    tt_nn_prep_s = perf_counter() - t0
    tt_hyb_fit_cfg = {**json.loads(val_winners["Two-Tower"]["fit_config"]), "neighbor_weighting": "cosine"}

    best_tt_hyb_choice = None
    for m in NEIGHBORS_GRID:
        cf_sc, no_nn = compute_cf_scores(val_tt_nn_idx, val_tt_nn_sim, m, history, src_cand_ids)
        for alpha in ALPHAS_GRID:
            t2 = perf_counter()
            hyb_sc = fuse_scores(val_tt_scores_best, cf_sc, no_nn, alpha)
            hyb_ranks = topk_from_scores(hyb_sc, src_cand_ids, k=max(CUTOFFS))
            r_h = perf_counter() - t2
            rec_h, mat_h = _evaluate_rankings(
                "Two-Tower + Direct Query-kNN CF", "Two-Tower + Direct Query-kNN CF", tt_hyb_fit_cfg,
                {"m": m, "alpha": alpha}, hyb_ranks, val_labels,
                fit_s=tt_results[best_tt_mode].fit_s + history_fit_s, prepare_s=tt_nn_prep_s, rank_s=r_h,
            )
            val_trials.append(rec_h)
            if best_tt_hyb_choice is None or _selection_key(rec_h) < _selection_key(best_tt_hyb_choice[0]):
                best_tt_hyb_choice = (rec_h, mat_h, hyb_ranks, m, alpha, hyb_sc)

    val_winners["Two-Tower + Direct Query-kNN CF"], val_winner_scores["Two-Tower + Direct Query-kNN CF"], val_winner_rankings["Two-Tower + Direct Query-kNN CF"], best_tt_hyb_m, best_tt_hyb_alpha, val_tt_hyb_scores = best_tt_hyb_choice

    # (e) Co-occurrence reranking on exact frozen base models & hybrid weights
    cooc_bases = [
        ("BGE + Cooc", "BGE", val_bge_scores, bge_fit_cfg, {}, history_fit_s),
        ("Direct Query-kNN CF + Cooc", "Direct Query-kNN CF", val_cf_cache[best_cf_m][0], cf_fit_cfg, {"m": best_cf_m}, history_fit_s),
        ("Two-Tower + Cooc", "Two-Tower", val_tt_scores_best, json.loads(val_winners["Two-Tower"]["fit_config"]), {}, tt_results[best_tt_mode].fit_s + history_fit_s),
        ("BGE + Direct Query-kNN CF + Cooc", "BGE + Direct Query-kNN CF", val_bge_hyb_scores, cf_fit_cfg, {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha}, history_fit_s),
        ("Two-Tower + Direct Query-kNN CF + Cooc", "Two-Tower + Direct Query-kNN CF", val_tt_hyb_scores, tt_hyb_fit_cfg, {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha}, tt_results[best_tt_mode].fit_s + history_fit_s),
    ]
    frozen_cooc_betas: dict[str, float] = {}
    for cooc_name, base_name, base_scores, base_fit_cfg, base_inf_cfg, base_fit_s in cooc_bases:
        best_cooc = None
        for beta in COOC_BETAS_GRID:
            t1 = perf_counter()
            ranks = rerank_cooc_batch(base_scores, src_cand_ids, history, beta=beta, candidate_count=COOC_CANDIDATE_COUNT, top_k=max(CUTOFFS))
            r_s = perf_counter() - t1
            inf_cfg = {**base_inf_cfg, "beta": beta, "candidate_count": COOC_CANDIDATE_COUNT}
            rec_c, mat_c = _evaluate_rankings(cooc_name, base_name, base_fit_cfg, inf_cfg, ranks, val_labels, fit_s=base_fit_s, prepare_s=0.0, rank_s=r_s)
            val_trials.append(rec_c)
            if best_cooc is None or _selection_key(rec_c, prefer_smaller_beta=True) < _selection_key(best_cooc[0], prefer_smaller_beta=True):
                best_cooc = (rec_c, mat_c, ranks, beta)
        val_winners[cooc_name], val_winner_scores[cooc_name], val_winner_rankings[cooc_name], frozen_cooc_betas[cooc_name] = best_cooc

    paired_base_map = {
        "BGE + Cooc": "BGE",
        "Direct Query-kNN CF + Cooc": "Direct Query-kNN CF",
        "Two-Tower + Cooc": "Two-Tower",
        "BGE + Direct Query-kNN CF + Cooc": "BGE + Direct Query-kNN CF",
        "Two-Tower + Direct Query-kNN CF + Cooc": "Two-Tower + Direct Query-kNN CF",
        "BGE + Direct Query-kNN CF": "BGE",
        "Two-Tower + Direct Query-kNN CF": "Two-Tower",
        "Two-Tower": "BGE",
    }

    # Preserve clean deterministic order of models in best.csv
    model_order = [
        "BGE",
        "BGE + Cooc",
        "Direct Query-kNN CF",
        "Direct Query-kNN CF + Cooc",
        "Two-Tower (MSE)",
        "Two-Tower (BPR/random)",
        "Two-Tower (BPR/semantic)",
        "Two-Tower",
        "Two-Tower + Cooc",
        "BGE + Direct Query-kNN CF",
        "BGE + Direct Query-kNN CF + Cooc",
        "Two-Tower + Direct Query-kNN CF",
        "Two-Tower + Direct Query-kNN CF + Cooc",
    ]
    ordered_val_winners = {m: val_winners[m] for m in model_order}
    ordered_val_scores = {m: val_winner_scores[m] for m in model_order}
    ordered_val_rankings = {m: val_winner_rankings[m] for m in model_order}

    val_dir = run_dir / "validation"
    _save_split_outputs(
        val_dir,
        split_name="val",
        all_query_ids=val_all_ids,
        eval_query_ids=val_active_ids,
        cand_ids=src_cand_ids,
        coverage_df=val_coverage,
        trials_records=val_trials,
        winner_records=ordered_val_winners,
        winner_scores=ordered_val_scores,
        winner_rankings=ordered_val_rankings,
        paired_base_map=paired_base_map,
        bootstrap_seed=bootstrap_seed,
        train_query_ids=train_q_ids,
    )
    atomic_write_json(
        val_dir / "manifest.json",
        {
            "encoder_name": encoder_name,
            "api_format": api_format,
            "source": source.name,
            "split": "val",
            "seed": seed,
            "bootstrap_seed": bootstrap_seed,
            "winning_two_tower_mode": best_tt_mode,
            "frozen_cf_m": best_cf_m,
            "frozen_bge_hybrid": {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha},
            "frozen_tt_hybrid": {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha},
            "frozen_cooc_betas": frozen_cooc_betas,
            "planned_trials": len(val_trials),
            "memory": "process_peak_rss_bytes",
            "intervals": "paired_validation_bootstrap",
        },
    )
    print(
        f"Validation done: BGE FC@10={ordered_val_winners['BGE']['FullCoverage@10']:.4f}, "
        f"DirectCF FC@10={ordered_val_winners['Direct Query-kNN CF']['FullCoverage@10']:.4f}, "
        f"TT({best_tt_mode}) FC@10={ordered_val_winners['Two-Tower']['FullCoverage@10']:.4f}, "
        f"BGE+CF FC@10={ordered_val_winners['BGE + Direct Query-kNN CF']['FullCoverage@10']:.4f}, "
        f"TT+CF FC@10={ordered_val_winners['Two-Tower + Direct Query-kNN CF']['FullCoverage@10']:.4f}",
        flush=True,
    )

    # 3. Evaluate FROZEN winners on in_domain/test and all 3 transfer targets
    best = pd.DataFrame(ordered_val_winners.values())
    hybrids = pd.DataFrame([
        {"model": model, "metric": metric, "k": k, "value": row[f"{metric}@{k}"]}
        for model, row in ordered_val_winners.items() if " + " in model
        for metric in METRICS for k in CUTOFFS
    ])
    save_search_plots(
        {"trials": pd.DataFrame(val_trials), "best": best}, hybrids,
        run_dir / "plots" / location_slug(source) / "validation",
        context=f"{encoder_name} · {api_format} · {source.name}",
        semantic_model="BGE", validation_source=f"{source.name} validation",
    )
    publish_best(encoder_name, api_format, source.name, source.name, "validation", best)

    def evaluate_target(target_loc: DatasetLocation, out_dir: Path, *, same_source: bool) -> dict:
        target_data = select_splits(datasets[target_loc], "test")
        mapping_df = None
        if not same_source:
            mapping_df = mappings[source, target_loc]
            target_data = apply_api_mapping(target_data, mapping_df)

        tgt_q_ids_map, tgt_q_vecs_map = load_cached_queries(embeddings_dir, target_loc)
        raw_tgt_api_ids, raw_tgt_api_vecs = load_cached_corpus(embeddings_dir, api_format, target_loc)
        tgt_cand_ids, tgt_cand_vecs = _align_corpus_embeddings(raw_tgt_api_ids, raw_tgt_api_vecs, target_data.corpus, mapping_df)

        all_ids, all_labels, active_ids, labels, q_vecs = _extract_active_split(
            target_data, "test", tgt_q_ids_map["test"], tgt_q_vecs_map["test"]
        )
        cov = _coverage_table(set(target_data.corpus), all_labels, train_api_set, "test")

        winners: dict[str, dict] = {}
        w_scores: dict[str, np.ndarray] = {}
        w_ranks: dict[str, list[list[int]]] = {}

        # BGE
        t0 = perf_counter()
        bge_sc = compute_semantic_scores(q_vecs, tgt_cand_vecs, device)
        bge_r = topk_from_scores(bge_sc, tgt_cand_ids, k=max(CUTOFFS))
        winners["BGE"], w_scores["BGE"] = _evaluate_rankings("BGE", "BGE", bge_fit_cfg, {}, bge_r, labels, fit_s=0.0, prepare_s=0.0, rank_s=perf_counter() - t0)
        w_ranks["BGE"] = bge_r

        # Two-Tower (all 3 modes + winning alias)
        tt_sc_best = None
        for mode in TWO_TOWER_MODES:
            t0 = perf_counter()
            model = tt_models[mode]
            qp = project_vectors(model.query, q_vecs, device)
            ip = project_vectors(model.item, tgt_cand_vecs, device)
            prep_s = perf_counter() - t0
            t1 = perf_counter()
            sc = compute_semantic_scores(qp, ip, device)
            rk = topk_from_scores(sc, tgt_cand_ids, k=max(CUTOFFS))
            r_s = perf_counter() - t1
            m_name = f"Two-Tower ({mode})"
            fit_cfg = json.loads(ordered_val_winners[m_name]["fit_config"])
            winners[m_name], w_scores[m_name] = _evaluate_rankings(m_name, "Two-Tower", fit_cfg, {}, rk, labels, fit_s=tt_results[mode].fit_s, prepare_s=prep_s, rank_s=r_s)
            w_ranks[m_name] = rk
            if mode == best_tt_mode:
                tt_sc_best = sc
                win_cfg = json.loads(ordered_val_winners["Two-Tower"]["fit_config"])
                winners["Two-Tower"], w_scores["Two-Tower"] = _evaluate_rankings("Two-Tower", "Two-Tower", win_cfg, {}, rk, labels, fit_s=tt_results[mode].fit_s, prepare_s=prep_s, rank_s=r_s)
                w_ranks["Two-Tower"] = rk

        # Direct Query-kNN CF & BGE + Direct Query-kNN CF
        max_bge_m = max(best_cf_m, best_bge_hyb_m)
        t0 = perf_counter()
        nn_idx, nn_sim = find_nearest_train_queries(q_vecs, train_q_vecs, train_q_ids, max_bge_m, device)
        nn_prep_s = perf_counter() - t0

        t1 = perf_counter()
        cf_sc, cf_no_nn = compute_cf_scores(nn_idx, nn_sim, best_cf_m, history, tgt_cand_ids)
        cf_r = topk_from_scores(cf_sc, tgt_cand_ids, k=max(CUTOFFS))
        winners["Direct Query-kNN CF"], w_scores["Direct Query-kNN CF"] = _evaluate_rankings(
            "Direct Query-kNN CF", "Direct Query-kNN CF", cf_fit_cfg, {"m": best_cf_m}, cf_r, labels,
            fit_s=history_fit_s, prepare_s=nn_prep_s, rank_s=perf_counter() - t1,
        )
        w_ranks["Direct Query-kNN CF"] = cf_r

        t1 = perf_counter()
        if best_bge_hyb_m == best_cf_m:
            hyb_cf_sc, hyb_no_nn = cf_sc, cf_no_nn
        else:
            hyb_cf_sc, hyb_no_nn = compute_cf_scores(nn_idx, nn_sim, best_bge_hyb_m, history, tgt_cand_ids)
        bge_hyb_sc = fuse_scores(bge_sc, hyb_cf_sc, hyb_no_nn, best_bge_hyb_alpha)
        bge_hyb_r = topk_from_scores(bge_hyb_sc, tgt_cand_ids, k=max(CUTOFFS))
        winners["BGE + Direct Query-kNN CF"], w_scores["BGE + Direct Query-kNN CF"] = _evaluate_rankings(
            "BGE + Direct Query-kNN CF", "BGE + Direct Query-kNN CF", cf_fit_cfg,
            {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha}, bge_hyb_r, labels,
            fit_s=history_fit_s, prepare_s=nn_prep_s, rank_s=perf_counter() - t1,
        )
        w_ranks["BGE + Direct Query-kNN CF"] = bge_hyb_r

        # Two-Tower + Direct Query-kNN CF
        t0 = perf_counter()
        tt_q_p = project_vectors(best_tt_model.query, q_vecs, device)
        tt_nn_idx, tt_nn_sim = find_nearest_train_queries(tt_q_p, tt_train_q_vecs, train_q_ids, best_tt_hyb_m, device)
        tt_prep_s = perf_counter() - t0
        t1 = perf_counter()
        tt_cf_sc, tt_no_nn = compute_cf_scores(tt_nn_idx, tt_nn_sim, best_tt_hyb_m, history, tgt_cand_ids)
        tt_hyb_sc = fuse_scores(tt_sc_best, tt_cf_sc, tt_no_nn, best_tt_hyb_alpha)
        tt_hyb_r = topk_from_scores(tt_hyb_sc, tgt_cand_ids, k=max(CUTOFFS))
        winners["Two-Tower + Direct Query-kNN CF"], w_scores["Two-Tower + Direct Query-kNN CF"] = _evaluate_rankings(
            "Two-Tower + Direct Query-kNN CF", "Two-Tower + Direct Query-kNN CF", tt_hyb_fit_cfg,
            {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha}, tt_hyb_r, labels,
            fit_s=tt_results[best_tt_mode].fit_s + history_fit_s, prepare_s=tt_prep_s, rank_s=perf_counter() - t1,
        )
        w_ranks["Two-Tower + Direct Query-kNN CF"] = tt_hyb_r

        # Cooc ablations (exact frozen base models & frozen betas)
        tgt_cooc_specs = [
            ("BGE + Cooc", "BGE", bge_sc, bge_fit_cfg, {}, history_fit_s),
            ("Direct Query-kNN CF + Cooc", "Direct Query-kNN CF", cf_sc, cf_fit_cfg, {"m": best_cf_m}, history_fit_s),
            ("Two-Tower + Cooc", "Two-Tower", tt_sc_best, json.loads(ordered_val_winners["Two-Tower"]["fit_config"]), {}, tt_results[best_tt_mode].fit_s + history_fit_s),
            ("BGE + Direct Query-kNN CF + Cooc", "BGE + Direct Query-kNN CF", bge_hyb_sc, cf_fit_cfg, {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha}, history_fit_s),
            ("Two-Tower + Direct Query-kNN CF + Cooc", "Two-Tower + Direct Query-kNN CF", tt_hyb_sc, tt_hyb_fit_cfg, {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha}, tt_results[best_tt_mode].fit_s + history_fit_s),
        ]
        for c_name, b_name, b_sc, b_fcfg, b_icfg, b_fs in tgt_cooc_specs:
            beta = frozen_cooc_betas[c_name]
            t1 = perf_counter()
            rk = rerank_cooc_batch(b_sc, tgt_cand_ids, history, beta=beta, candidate_count=COOC_CANDIDATE_COUNT, top_k=max(CUTOFFS))
            inf_cfg = {**b_icfg, "beta": beta, "candidate_count": COOC_CANDIDATE_COUNT}
            winners[c_name], w_scores[c_name] = _evaluate_rankings(c_name, b_name, b_fcfg, inf_cfg, rk, labels, fit_s=b_fs, prepare_s=0.0, rank_s=perf_counter() - t1)
            w_ranks[c_name] = rk

        ordered_w = {m: winners[m] for m in model_order}
        ordered_s = {m: w_scores[m] for m in model_order}
        ordered_r = {m: w_ranks[m] for m in model_order}

        _save_split_outputs(
            out_dir,
            split_name="test",
            all_query_ids=all_ids,
            eval_query_ids=active_ids,
            cand_ids=tgt_cand_ids,
            coverage_df=cov,
            trials_records=list(ordered_w.values()),
            winner_records=ordered_w,
            winner_scores=ordered_s,
            winner_rankings=ordered_r,
            paired_base_map=paired_base_map,
            bootstrap_seed=bootstrap_seed,
        )
        if mapping_df is not None:
            mapping_df.to_csv(out_dir / "api_mapping.csv", index=False)
        atomic_write_json(out_dir / "data_source.json", provenance[api_format][target_loc])
        publish_best(encoder_name, api_format, source.name, target_loc.name, "test",
                     pd.DataFrame(ordered_w.values()))
        gc.collect()
        print(
            f"  Target {target_loc.name} ({'in_domain' if same_source else 'transfer'}): "
            f"BGE={ordered_w['BGE']['FullCoverage@10']:.4f}, "
            f"DirectCF={ordered_w['Direct Query-kNN CF']['FullCoverage@10']:.4f}, "
            f"TT={ordered_w['Two-Tower']['FullCoverage@10']:.4f}, "
            f"BGE+CF={ordered_w['BGE + Direct Query-kNN CF']['FullCoverage@10']:.4f}, "
            f"TT+CF={ordered_w['Two-Tower + Direct Query-kNN CF']['FullCoverage@10']:.4f}",
            flush=True,
        )
        return {
            "target": target_loc.name,
            "same_source": same_source,
            "directory": str(out_dir),
            "bge_fc10": ordered_w["BGE"]["FullCoverage@10"],
            "bge_cf_fc10": ordered_w["BGE + Direct Query-kNN CF"]["FullCoverage@10"],
            "tt_fc10": ordered_w["Two-Tower"]["FullCoverage@10"],
            "tt_cf_fc10": ordered_w["Two-Tower + Direct Query-kNN CF"]["FullCoverage@10"],
        }

    eval_summaries = []
    eval_summaries.append(evaluate_target(source, run_dir / "in_domain" / "test", same_source=True))
    for tb_loc in TOOLBENCH:
        if tb_loc != source:
            eval_summaries.append(evaluate_target(tb_loc, run_dir / "transfer" / "ToolBench" / tb_loc.group, same_source=False))
    if source != TOOLLENS:
        eval_summaries.append(evaluate_target(TOOLLENS, run_dir / "transfer" / "ToolLens" / "test", same_source=False))

    atomic_write_json(
        run_dir / "cell_summary.json",
        {
            "status": "completed",
            "encoder_name": encoder_name,
            "api_format": api_format,
            "source": source.name,
            "winning_two_tower_mode": best_tt_mode,
            "elapsed_s": perf_counter() - started_all,
            "evaluations": eval_summaries,
        },
    )
    print(f"=== Completed {encoder_name} | {api_format} | {source.name} in {perf_counter() - started_all:.1f}s ===", flush=True)
    return run_dir


def _float_tuple(text: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())


def _int_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in text.split(",") if x.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--encoder-name", required=True, choices=("bge-small", "bge-base"))
    parser.add_argument("--api-format", required=True, choices=API_FORMATS)
    parser.add_argument("--source", required=True, choices=("ToolLens", "ToolBench-G3"))
    parser.add_argument("--output-root", type=Path, default=EXP1_ROOT / "fix")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--bootstrap-seed", type=int, default=68)
    parser.add_argument("--tt-epochs", type=int, default=5)
    parser.add_argument("--tt-learning-rates", type=_float_tuple, default=(1e-5, 1e-4, 1e-3))
    parser.add_argument("--tt-positive-weights", type=_float_tuple, default=(1.0, 5.0))
    parser.add_argument("--tt-negatives-per-positive", type=_int_tuple, default=(1, 3))
    parser.add_argument("--tt-validation-steps", type=int, default=100)
    args = parser.parse_args()
    run_cell(
        repo_root=args.repo_root,
        embeddings_dir=args.embeddings_dir,
        encoder_name=args.encoder_name,
        api_format=args.api_format,
        source_name=args.source,
        output_root=args.output_root,
        device_str=args.device,
        seed=args.seed,
        bootstrap_seed=args.bootstrap_seed,
        tt_epochs=args.tt_epochs,
        tt_learning_rates=args.tt_learning_rates,
        tt_positive_weights=args.tt_positive_weights,
        tt_negatives_per_positive=args.tt_negatives_per_positive,
        tt_validation_steps=args.tt_validation_steps,
    )


if __name__ == "__main__":
    main()

"""Experiment 3: Impact of training history size (1%, 5%, 20%, 100%).

Uses nested train subsets (1% ⊂ 5% ⊂ 20% ⊂ 100%) with fixed seed, rebuilding history,
retraining Two-Tower (all 3 modes), retuning Direct Query-kNN CF / Hybrids / Cooc on
validation for each fraction, and evaluating on the common test split & full catalog.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.dataset_io import Dataset
from experiments.evaluation import CUTOFFS
from experiments.tool_selection.core.embed_cache import (
    atomic_write_json,
    load_cached_corpus,
    load_cached_queries,
    location_slug,
)
from experiments.tool_selection.core.data_io import (
    API_FORMATS,
    SOURCES,
    data_with_catalogues,
    load_experiment_inputs,
)
from experiments.tool_selection.exp1_retrieval import (
    ALPHAS_GRID,
    COOC_BETAS_GRID,
    COOC_CANDIDATE_COUNT,
    NEIGHBORS_GRID,
    _align_corpus_embeddings,
    _coverage_table,
    _evaluate_rankings,
    _extract_active_split,
    _save_split_outputs,
    _selection_key,
    build_train_history,
    compute_cf_scores,
    compute_semantic_scores,
    find_nearest_train_queries,
    fuse_scores,
    rerank_cooc_batch,
)
from experiments.tool_selection.core.two_tower import (
    TWO_TOWER_MODES,
    TwoTower,
    project_vectors,
    topk_from_scores,
    train_two_tower_mode,
)

HISTORY_FRACTIONS = (0.01, 0.05, 0.20, 1.00)


def nested_train_prefix(train_query_ids: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Deterministic nested prefix of train_query_ids (f1 < f2 => subset(f1) ⊂ subset(f2))."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_query_ids))
    count = len(train_query_ids) if fraction >= 1.0 else max(1, math.ceil(len(train_query_ids) * fraction))
    chosen = np.sort(perm[:count])
    return train_query_ids[chosen]


def run_history_size(
    *,
    repo_root: Path,
    embeddings_dir: Path,
    encoder_name: str,
    api_format: str,
    source_name: str,
    output_root: Path,
    fractions: tuple[float, ...] = HISTORY_FRACTIONS,
    device_str: str = "cuda",
    seed: int = 67,
    bootstrap_seed: int = 68,
    tt_epochs: int = 5,
    tt_learning_rates: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
    tt_positive_weights: tuple[float, ...] = (1.0, 5.0),
    tt_negatives_per_positive: tuple[int, ...] = (1, 3),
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
    datasets = data_with_catalogues(prepared, provenance[api_format], api_format)
    source_data = datasets[source]

    run_dir = output_root / encoder_name / api_format / location_slug(source)
    run_dir.mkdir(parents=True, exist_ok=True)

    src_q_ids_map, src_q_vecs_map = load_cached_queries(embeddings_dir, source)
    raw_src_api_ids, raw_src_api_vecs = load_cached_corpus(embeddings_dir, api_format, source)
    cand_ids, cand_vecs = _align_corpus_embeddings(raw_src_api_ids, raw_src_api_vecs, source_data.corpus, None)
    cand_pos = {int(cid): i for i, cid in enumerate(cand_ids)}

    full_train_ids = np.asarray(sorted(source_data.queries["train"]), dtype=np.int64)
    train_q_index = {int(qid): i for i, qid in enumerate(src_q_ids_map["train"])}

    val_all_ids, val_all_labels, val_active_ids, val_labels, val_q_vecs = _extract_active_split(
        source_data, "val", src_q_ids_map["val"], src_q_vecs_map["val"]
    )
    test_all_ids, test_all_labels, test_active_ids, test_labels, test_q_vecs = _extract_active_split(
        source_data, "test", src_q_ids_map["test"], src_q_vecs_map["test"]
    )

    # Precompute frozen BGE scores on val and test once (shared across all history fractions)
    bge_fit_cfg = {"encoder": encoder_name, "max_length": 512, "pooling": "CLS"}
    val_bge_scores = compute_semantic_scores(val_q_vecs, cand_vecs, device)
    val_bge_ranks = topk_from_scores(val_bge_scores, cand_ids, k=max(CUTOFFS))
    test_bge_scores = compute_semantic_scores(test_q_vecs, cand_vecs, device)
    test_bge_ranks = topk_from_scores(test_bge_scores, cand_ids, k=max(CUTOFFS))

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

    summary_frames = []
    coverage_frames = []
    tt_mode_frames = []
    dim = cand_vecs.shape[1]

    for frac in fractions:
        frac_pct = int(round(frac * 100))
        frac_slug = f"frac_{frac_pct:03d}"
        frac_dir = run_dir / frac_slug
        sub_train_ids = nested_train_prefix(full_train_ids, frac, seed=seed)
        sub_train_vecs = src_q_vecs_map["train"][[train_q_index[int(qid)] for qid in sub_train_ids]]

        print(f"=== Exp3 {encoder_name} | {api_format} | {source.name} | {frac_pct}% ({len(sub_train_ids)} train queries) ===", flush=True)

        # Subset train data strictly to available history
        sub_train_queries = {int(qid): source_data.queries["train"][int(qid)] for qid in sub_train_ids}
        sub_train_qrels = {int(qid): source_data.qrels["train"][int(qid)] for qid in sub_train_ids}
        sub_data = Dataset(
            source_data.corpus,
            {"train": sub_train_queries, "val": source_data.queries["val"], "test": source_data.queries["test"]},
            {"train": sub_train_qrels, "val": source_data.qrels["val"], "test": source_data.qrels["test"]},
        )

        t_h = perf_counter()
        history = build_train_history(sub_data, sub_train_ids)
        hist_fit_s = perf_counter() - t_h
        train_api_set = set(int(i) for i in history.train_api_ids)

        val_cov = _coverage_table(set(source_data.corpus), val_all_labels, train_api_set, "validation")
        val_cov.insert(0, "n_train_queries", len(sub_train_ids))
        val_cov.insert(0, "history_fraction", frac)
        test_cov = _coverage_table(set(source_data.corpus), test_all_labels, train_api_set, "test")
        test_cov.insert(0, "n_train_queries", len(sub_train_ids))
        test_cov.insert(0, "history_fraction", frac)
        coverage_frames.append(test_cov)

        train_item_vecs = cand_vecs[[cand_pos[int(aid)] for aid in history.train_api_ids]]
        train_positives = [
            np.asarray(
                sorted(history.api_id_to_col[api] for api, rel in sub_train_qrels.get(int(qid), {}).items() if rel > 0),
                dtype=np.int64,
            )
            for qid in sub_train_ids
        ]

        # 1. Train Two-Tower in all 3 modes on sub_train only
        tt_results = {}
        tt_models = {}
        tt_rows = []
        for mode in TWO_TOWER_MODES:
            res = train_two_tower_mode(
                mode=mode,
                train_query_vecs=sub_train_vecs,
                train_item_vecs=train_item_vecs,
                train_positives=train_positives,
                val_query_vecs=val_q_vecs,
                val_corpus_vecs=cand_vecs,
                val_corpus_ids=cand_ids,
                val_labels=val_labels,
                device=device,
                seed=seed,
                epochs=tt_epochs,
                learning_rates=tt_learning_rates,
                positive_weights=tt_positive_weights,
                negatives_per_positive_grid=tt_negatives_per_positive,
            )
            tt_results[mode] = res
            m = TwoTower(dim).to(device)
            m.load_state_dict(res.state_dict)
            m.eval()
            tt_models[mode] = m
            tt_rows.append(
                {
                    "encoder": encoder_name,
                    "api_format": api_format,
                    "source": source.name,
                    "history_fraction": frac,
                    "n_train_queries": len(sub_train_ids),
                    "mode": mode,
                    "FullCoverage@10": res.best_record["FullCoverage@10"],
                    "Recall@10": res.best_record["Recall@10"],
                    "NDCG@10": res.best_record["NDCG@10"],
                    "learning_rate": res.best_record["learning_rate"],
                    "epoch": res.best_record["epoch"],
                    "fit_s": res.fit_s,
                }
            )
        best_tt_mode = min(
            TWO_TOWER_MODES,
            key=lambda md: (
                -tt_results[md].best_record["FullCoverage@10"],
                -tt_results[md].best_record["Recall@10"],
                -tt_results[md].best_record["NDCG@10"],
                md,
            ),
        )
        tt_df = pd.DataFrame(tt_rows)
        tt_df["is_winner"] = tt_df["mode"] == best_tt_mode
        tt_mode_frames.append(tt_df)
        best_tt_model = tt_models[best_tt_mode]
        tt_train_vecs = project_vectors(best_tt_model.query, sub_train_vecs, device)

        # 2. Tune Direct Query-kNN CF, Hybrids, and Cooc strictly on validation
        val_trials = []
        val_winners = {}
        val_scores = {}
        val_ranks = {}

        rec, mat = _evaluate_rankings("BGE", "BGE", bge_fit_cfg, {}, val_bge_ranks, val_labels, fit_s=0.0, prepare_s=0.0, rank_s=0.0)
        val_trials.append(rec)
        val_winners["BGE"], val_scores["BGE"], val_ranks["BGE"] = rec, mat, val_bge_ranks

        val_tt_sc_best = None
        for mode in TWO_TOWER_MODES:
            qp = project_vectors(tt_models[mode].query, val_q_vecs, device)
            ip = project_vectors(tt_models[mode].item, cand_vecs, device)
            sc = compute_semantic_scores(qp, ip, device)
            rk = topk_from_scores(sc, cand_ids, k=max(CUTOFFS))
            fcfg = {"encoder": encoder_name, "history_fraction": frac, "mode": mode, "learning_rate": tt_results[mode].best_record["learning_rate"], "epoch": tt_results[mode].best_record["epoch"]}
            m_name = f"Two-Tower ({mode})"
            rec, mat = _evaluate_rankings(m_name, "Two-Tower", fcfg, {}, rk, val_labels, fit_s=tt_results[mode].fit_s, prepare_s=0.0, rank_s=0.0)
            val_trials.append(rec)
            val_winners[m_name], val_scores[m_name], val_ranks[m_name] = rec, mat, rk
            if mode == best_tt_mode:
                val_tt_sc_best = sc
                wcfg = {**fcfg, "selected_mode": best_tt_mode}
                rec_w, mat_w = _evaluate_rankings("Two-Tower", "Two-Tower", wcfg, {}, rk, val_labels, fit_s=tt_results[mode].fit_s, prepare_s=0.0, rank_s=0.0)
                val_trials.append(rec_w)
                val_winners["Two-Tower"], val_scores["Two-Tower"], val_ranks["Two-Tower"] = rec_w, mat_w, rk

        active_m_grid = tuple(sorted({min(m, len(sub_train_ids)) for m in NEIGHBORS_GRID}))
        cf_fcfg = {"encoder": encoder_name, "history_fraction": frac, "neighbor_weighting": "cosine"}
        val_nn_idx, val_nn_sim = find_nearest_train_queries(val_q_vecs, sub_train_vecs, sub_train_ids, max(active_m_grid), device)

        val_cf_cache = {}
        best_cf = None
        best_bge_hyb = None
        for m in active_m_grid:
            cf_sc, no_nn = compute_cf_scores(val_nn_idx, val_nn_sim, m, history, cand_ids)
            val_cf_cache[m] = (cf_sc, no_nn)
            rk = topk_from_scores(cf_sc, cand_ids, k=max(CUTOFFS))
            rec, mat = _evaluate_rankings("Direct Query-kNN CF", "Direct Query-kNN CF", cf_fcfg, {"m": m}, rk, val_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
            val_trials.append(rec)
            if best_cf is None or _selection_key(rec) < _selection_key(best_cf[0]):
                best_cf = (rec, mat, rk, m)
            for alpha in ALPHAS_GRID:
                hsc = fuse_scores(val_bge_scores, cf_sc, no_nn, alpha)
                hrk = topk_from_scores(hsc, cand_ids, k=max(CUTOFFS))
                rech, math_ = _evaluate_rankings("BGE + Direct Query-kNN CF", "BGE + Direct Query-kNN CF", cf_fcfg, {"m": m, "alpha": alpha}, hrk, val_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
                val_trials.append(rech)
                if best_bge_hyb is None or _selection_key(rech) < _selection_key(best_bge_hyb[0]):
                    best_bge_hyb = (rech, math_, hrk, m, alpha, hsc)

        val_winners["Direct Query-kNN CF"], val_scores["Direct Query-kNN CF"], val_ranks["Direct Query-kNN CF"], best_cf_m = best_cf
        val_winners["BGE + Direct Query-kNN CF"], val_scores["BGE + Direct Query-kNN CF"], val_ranks["BGE + Direct Query-kNN CF"], best_bge_hyb_m, best_bge_hyb_alpha, val_bge_hyb_sc = best_bge_hyb

        val_tt_q = project_vectors(best_tt_model.query, val_q_vecs, device)
        val_tt_nn_idx, val_tt_nn_sim = find_nearest_train_queries(val_tt_q, tt_train_vecs, sub_train_ids, max(active_m_grid), device)
        tt_hyb_fcfg = {**json.loads(val_winners["Two-Tower"]["fit_config"]), "neighbor_weighting": "cosine"}
        best_tt_hyb = None
        for m in active_m_grid:
            cf_sc, no_nn = compute_cf_scores(val_tt_nn_idx, val_tt_nn_sim, m, history, cand_ids)
            for alpha in ALPHAS_GRID:
                hsc = fuse_scores(val_tt_sc_best, cf_sc, no_nn, alpha)
                hrk = topk_from_scores(hsc, cand_ids, k=max(CUTOFFS))
                rech, math_ = _evaluate_rankings("Two-Tower + Direct Query-kNN CF", "Two-Tower + Direct Query-kNN CF", tt_hyb_fcfg, {"m": m, "alpha": alpha}, hrk, val_labels, fit_s=tt_results[best_tt_mode].fit_s + hist_fit_s, prepare_s=0.0, rank_s=0.0)
                val_trials.append(rech)
                if best_tt_hyb is None or _selection_key(rech) < _selection_key(best_tt_hyb[0]):
                    best_tt_hyb = (rech, math_, hrk, m, alpha, hsc)

        val_winners["Two-Tower + Direct Query-kNN CF"], val_scores["Two-Tower + Direct Query-kNN CF"], val_ranks["Two-Tower + Direct Query-kNN CF"], best_tt_hyb_m, best_tt_hyb_alpha, val_tt_hyb_sc = best_tt_hyb

        cooc_specs = [
            ("BGE + Cooc", "BGE", val_bge_scores, bge_fit_cfg, {}, hist_fit_s),
            ("Direct Query-kNN CF + Cooc", "Direct Query-kNN CF", val_cf_cache[best_cf_m][0], cf_fcfg, {"m": best_cf_m}, hist_fit_s),
            ("Two-Tower + Cooc", "Two-Tower", val_tt_sc_best, json.loads(val_winners["Two-Tower"]["fit_config"]), {}, tt_results[best_tt_mode].fit_s + hist_fit_s),
            ("BGE + Direct Query-kNN CF + Cooc", "BGE + Direct Query-kNN CF", val_bge_hyb_sc, cf_fcfg, {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha}, hist_fit_s),
            ("Two-Tower + Direct Query-kNN CF + Cooc", "Two-Tower + Direct Query-kNN CF", val_tt_hyb_sc, tt_hyb_fcfg, {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha}, tt_results[best_tt_mode].fit_s + hist_fit_s),
        ]
        frozen_betas = {}
        for cname, bname, bsc, bfcfg, bicfg, bfs in cooc_specs:
            best_c = None
            for beta in COOC_BETAS_GRID:
                rk = rerank_cooc_batch(bsc, cand_ids, history, beta=beta, candidate_count=COOC_CANDIDATE_COUNT, top_k=max(CUTOFFS))
                icfg = {**bicfg, "beta": beta, "candidate_count": COOC_CANDIDATE_COUNT}
                rec_c, mat_c = _evaluate_rankings(cname, bname, bfcfg, icfg, rk, val_labels, fit_s=bfs, prepare_s=0.0, rank_s=0.0)
                val_trials.append(rec_c)
                if best_c is None or _selection_key(rec_c, prefer_smaller_beta=True) < _selection_key(best_c[0], prefer_smaller_beta=True):
                    best_c = (rec_c, mat_c, rk, beta)
            val_winners[cname], val_scores[cname], val_ranks[cname], frozen_betas[cname] = best_c

        _save_split_outputs(
            frac_dir / "validation",
            split_name="val",
            all_query_ids=val_all_ids,
            eval_query_ids=val_active_ids,
            cand_ids=cand_ids,
            coverage_df=val_cov,
            trials_records=val_trials,
            winner_records={m: val_winners[m] for m in model_order},
            winner_scores={m: val_scores[m] for m in model_order},
            winner_rankings={m: val_ranks[m] for m in model_order},
            paired_base_map=paired_base_map,
            bootstrap_seed=bootstrap_seed,
            train_query_ids=sub_train_ids,
        )
        tt_df.to_csv(frac_dir / "two_tower_modes.csv", index=False)

        # 3. Evaluate FROZEN winners on the common test split & full catalog
        tw = {}
        ts = {}
        tr = {}
        tw["BGE"], ts["BGE"] = _evaluate_rankings("BGE", "BGE", bge_fit_cfg, {}, test_bge_ranks, test_labels, fit_s=0.0, prepare_s=0.0, rank_s=0.0)
        tr["BGE"] = test_bge_ranks

        test_tt_sc_best = None
        for mode in TWO_TOWER_MODES:
            qp = project_vectors(tt_models[mode].query, test_q_vecs, device)
            ip = project_vectors(tt_models[mode].item, cand_vecs, device)
            sc = compute_semantic_scores(qp, ip, device)
            rk = topk_from_scores(sc, cand_ids, k=max(CUTOFFS))
            m_name = f"Two-Tower ({mode})"
            fcfg = json.loads(val_winners[m_name]["fit_config"])
            tw[m_name], ts[m_name] = _evaluate_rankings(m_name, "Two-Tower", fcfg, {}, rk, test_labels, fit_s=tt_results[mode].fit_s, prepare_s=0.0, rank_s=0.0)
            tr[m_name] = rk
            if mode == best_tt_mode:
                test_tt_sc_best = sc
                wcfg = json.loads(val_winners["Two-Tower"]["fit_config"])
                tw["Two-Tower"], ts["Two-Tower"] = _evaluate_rankings("Two-Tower", "Two-Tower", wcfg, {}, rk, test_labels, fit_s=tt_results[mode].fit_s, prepare_s=0.0, rank_s=0.0)
                tr["Two-Tower"] = rk

        t_nn_idx, t_nn_sim = find_nearest_train_queries(test_q_vecs, sub_train_vecs, sub_train_ids, max(best_cf_m, best_bge_hyb_m), device)
        t_cf_sc, t_cf_no_nn = compute_cf_scores(t_nn_idx, t_nn_sim, best_cf_m, history, cand_ids)
        t_cf_rk = topk_from_scores(t_cf_sc, cand_ids, k=max(CUTOFFS))
        tw["Direct Query-kNN CF"], ts["Direct Query-kNN CF"] = _evaluate_rankings("Direct Query-kNN CF", "Direct Query-kNN CF", cf_fcfg, {"m": best_cf_m}, t_cf_rk, test_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
        tr["Direct Query-kNN CF"] = t_cf_rk

        h_cf_sc, h_no_nn = (t_cf_sc, t_cf_no_nn) if best_bge_hyb_m == best_cf_m else compute_cf_scores(t_nn_idx, t_nn_sim, best_bge_hyb_m, history, cand_ids)
        t_bge_hyb_sc = fuse_scores(test_bge_scores, h_cf_sc, h_no_nn, best_bge_hyb_alpha)
        t_bge_hyb_rk = topk_from_scores(t_bge_hyb_sc, cand_ids, k=max(CUTOFFS))
        tw["BGE + Direct Query-kNN CF"], ts["BGE + Direct Query-kNN CF"] = _evaluate_rankings("BGE + Direct Query-kNN CF", "BGE + Direct Query-kNN CF", cf_fcfg, {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha}, t_bge_hyb_rk, test_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
        tr["BGE + Direct Query-kNN CF"] = t_bge_hyb_rk

        t_tt_q = project_vectors(best_tt_model.query, test_q_vecs, device)
        t_tt_nn_idx, t_tt_nn_sim = find_nearest_train_queries(t_tt_q, tt_train_vecs, sub_train_ids, best_tt_hyb_m, device)
        t_tt_cf_sc, t_tt_no_nn = compute_cf_scores(t_tt_nn_idx, t_tt_nn_sim, best_tt_hyb_m, history, cand_ids)
        t_tt_hyb_sc = fuse_scores(test_tt_sc_best, t_tt_cf_sc, t_tt_no_nn, best_tt_hyb_alpha)
        t_tt_hyb_rk = topk_from_scores(t_tt_hyb_sc, cand_ids, k=max(CUTOFFS))
        tw["Two-Tower + Direct Query-kNN CF"], ts["Two-Tower + Direct Query-kNN CF"] = _evaluate_rankings("Two-Tower + Direct Query-kNN CF", "Two-Tower + Direct Query-kNN CF", tt_hyb_fcfg, {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha}, t_tt_hyb_rk, test_labels, fit_s=tt_results[best_tt_mode].fit_s + hist_fit_s, prepare_s=0.0, rank_s=0.0)
        tr["Two-Tower + Direct Query-kNN CF"] = t_tt_hyb_rk

        t_cooc_specs = [
            ("BGE + Cooc", "BGE", test_bge_scores, bge_fit_cfg, {}, hist_fit_s),
            ("Direct Query-kNN CF + Cooc", "Direct Query-kNN CF", t_cf_sc, cf_fcfg, {"m": best_cf_m}, hist_fit_s),
            ("Two-Tower + Cooc", "Two-Tower", test_tt_sc_best, json.loads(val_winners["Two-Tower"]["fit_config"]), {}, tt_results[best_tt_mode].fit_s + hist_fit_s),
            ("BGE + Direct Query-kNN CF + Cooc", "BGE + Direct Query-kNN CF", t_bge_hyb_sc, cf_fcfg, {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha}, hist_fit_s),
            ("Two-Tower + Direct Query-kNN CF + Cooc", "Two-Tower + Direct Query-kNN CF", t_tt_hyb_sc, tt_hyb_fcfg, {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha}, tt_results[best_tt_mode].fit_s + hist_fit_s),
        ]
        for cname, bname, bsc, bfcfg, bicfg, bfs in t_cooc_specs:
            beta = frozen_betas[cname]
            rk = rerank_cooc_batch(bsc, cand_ids, history, beta=beta, candidate_count=COOC_CANDIDATE_COUNT, top_k=max(CUTOFFS))
            icfg = {**bicfg, "beta": beta, "candidate_count": COOC_CANDIDATE_COUNT}
            tw[cname], ts[cname] = _evaluate_rankings(cname, bname, bfcfg, icfg, rk, test_labels, fit_s=bfs, prepare_s=0.0, rank_s=0.0)
            tr[cname] = rk

        _save_split_outputs(
            frac_dir / "test",
            split_name="test",
            all_query_ids=test_all_ids,
            eval_query_ids=test_active_ids,
            cand_ids=cand_ids,
            coverage_df=test_cov,
            trials_records=[tw[m] for m in model_order],
            winner_records={m: tw[m] for m in model_order},
            winner_scores={m: ts[m] for m in model_order},
            winner_rankings={m: tr[m] for m in model_order},
            paired_base_map=paired_base_map,
            bootstrap_seed=bootstrap_seed,
        )
        t_df = pd.DataFrame([tw[m] for m in model_order])
        t_df.insert(0, "in_train_history_macro", float(test_cov["in_train_history_macro"].iloc[0]))
        t_df.insert(0, "n_train_queries", len(sub_train_ids))
        t_df.insert(0, "history_fraction", frac)
        t_df.insert(0, "source", source.name)
        t_df.insert(0, "api_format", api_format)
        t_df.insert(0, "encoder", encoder_name)
        summary_frames.append(t_df)
        print(
            f"  Test ({frac_pct}%, hist_cov={float(test_cov['in_train_history_macro'].iloc[0]):.3f}): "
            f"BGE={tw['BGE']['FullCoverage@10']:.4f}, DirectCF={tw['Direct Query-kNN CF']['FullCoverage@10']:.4f}, "
            f"TT({best_tt_mode})={tw['Two-Tower']['FullCoverage@10']:.4f}, "
            f"BGE+CF={tw['BGE + Direct Query-kNN CF']['FullCoverage@10']:.4f}, "
            f"TT+CF={tw['Two-Tower + Direct Query-kNN CF']['FullCoverage@10']:.4f}",
            flush=True,
        )

    pd.concat(summary_frames, ignore_index=True).to_csv(run_dir / "history_test_summary.csv", index=False)
    pd.concat(coverage_frames, ignore_index=True).to_csv(run_dir / "history_coverage.csv", index=False)
    pd.concat(tt_mode_frames, ignore_index=True).to_csv(run_dir / "history_two_tower_modes.csv", index=False)
    atomic_write_json(
        run_dir / "status.json",
        {
            "status": "completed",
            "encoder_name": encoder_name,
            "api_format": api_format,
            "source": source.name,
            "fractions": list(fractions),
            "elapsed_s": perf_counter() - started_all,
        },
    )
    print(f"=== Completed Exp3 {encoder_name} | {api_format} | {source.name} in {perf_counter() - started_all:.1f}s ===", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--encoder-name", required=True, choices=("bge-small", "bge-base"))
    parser.add_argument("--api-format", default="full", choices=API_FORMATS)
    parser.add_argument("--source", required=True, choices=("ToolLens", "ToolBench-G3"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--bootstrap-seed", type=int, default=68)
    args = parser.parse_args()
    run_history_size(
        repo_root=args.repo_root,
        embeddings_dir=args.embeddings_dir,
        encoder_name=args.encoder_name,
        api_format=args.api_format,
        source_name=args.source,
        output_root=args.output_root,
        device_str=args.device,
        seed=args.seed,
        bootstrap_seed=args.bootstrap_seed,
    )


if __name__ == "__main__":
    main()

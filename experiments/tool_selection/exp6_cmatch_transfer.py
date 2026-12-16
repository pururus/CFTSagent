"""Experiment 6: C-match transfer from combined ToolBench (G1+G2+G3) to official ToolLens test.

Builds the mapped transfer split via `exp6_cmatch_prepare`
and evaluates all 13 models: BGE, Direct Query-kNN CF, Two-Tower (MSE, BPR/random,
BPR/semantic + winning mode), BGE + Direct Query-kNN CF, Two-Tower + Direct Query-kNN CF,
and + Cooc ablations, for both bge-small and bge-base.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from experiments.dataset_io import Dataset
from experiments.evaluation import CUTOFFS
from experiments.tool_selection.core.embed_cache import atomic_write_json, encode_texts
from experiments.tool_selection.core.data_io import QUERY_INSTRUCTION
from experiments.tool_selection.exp1_retrieval import (
    ALPHAS_GRID,
    COOC_BETAS_GRID,
    COOC_CANDIDATE_COUNT,
    NEIGHBORS_GRID,
    _coverage_table,
    _evaluate_rankings,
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
from experiments.tool_selection.exp6_cmatch_prepare import prepare_transfer


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_exp6_cmatch(
    *,
    source_prepared: Path,
    target_prepared: Path,
    cmatch_data_dir: Path,
    weights: Path,
    encoder_name: str,
    output_root: Path,
    device_str: str = "cuda",
    seed: int = 67,
    bootstrap_seed: int = 68,
    batch_size: int = 128,
    max_length: int = 512,
    tt_epochs: int = 5,
    tt_learning_rates: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
    tt_positive_weights: tuple[float, ...] = (1.0, 5.0),
    tt_negatives_per_positive: tuple[int, ...] = (1, 3),
) -> Path:
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    started = perf_counter()
    # 1. Prepare exact C-match dataset
    if not (cmatch_data_dir / "audit.json").is_file():
        print(f"Preparing C-match dataset into {cmatch_data_dir}...", flush=True)
        prepare_transfer(source_prepared, target_prepared, cmatch_data_dir, full_source=False)
    audit = json.loads((cmatch_data_dir / "audit.json").read_text(encoding="utf-8"))

    corpus_rows = _load_jsonl(cmatch_data_dir / "corpus.jsonl")
    query_rows = _load_jsonl(cmatch_data_dir / "queries.jsonl")

    # Assign deterministic integer IDs sorted by canonical string ID (matches tie-break order)
    corpus_rows = sorted(corpus_rows, key=lambda r: r["id"])
    str_to_api_id = {row["id"]: idx for idx, row in enumerate(corpus_rows)}
    corpus_dict = {idx: {"description": row["text"], "str_id": row["id"]} for idx, row in enumerate(corpus_rows)}
    cand_ids = np.arange(len(corpus_rows), dtype=np.int64)

    queries_by_split: dict[str, dict[int, str]] = {"train": {}, "val": {}, "test": {}}
    qrels_by_split: dict[str, dict[int, dict[int, float]]] = {"train": {}, "val": {}, "test": {}}
    split_map = {"train": "train", "validation": "val", "test": "test"}

    query_rows = sorted(query_rows, key=lambda r: (split_map[r["split"]], r["id"]))
    for q_int_id, row in enumerate(query_rows):
        sp = split_map[row["split"]]
        queries_by_split[sp][q_int_id] = row["text"]
        qrels_by_split[sp][q_int_id] = {str_to_api_id[a]: 1.0 for a in row["relevant"]}

    data = Dataset(corpus_dict, queries_by_split, qrels_by_split)

    # 2. Encode corpus & queries with BGE CLS embeddings (cached per encoder)
    run_dir = output_root / encoder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    emb_path = run_dir / "embeddings.npz"
    if emb_path.is_file():
        with np.load(emb_path, allow_pickle=False) as arc:
            cand_vecs = arc["corpus"].astype(np.float32)
            train_q_vecs = arc["train_q"].astype(np.float32)
            val_q_vecs = arc["val_q"].astype(np.float32)
            test_q_vecs = arc["test_q"].astype(np.float32)
    else:
        print(f"[{encoder_name}] Encoding C-match corpus ({len(corpus_rows)}) & queries ({len(query_rows)})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
        model = AutoModel.from_pretrained(str(weights), local_files_only=True).to(device).eval()
        cand_vecs = encode_texts([r["text"] for r in corpus_rows], tokenizer, model, device=device_str, batch_size=batch_size, max_length=max_length)
        train_ids_ord = sorted(queries_by_split["train"])
        val_ids_ord = sorted(queries_by_split["val"])
        test_ids_ord = sorted(queries_by_split["test"])
        train_q_vecs = encode_texts([QUERY_INSTRUCTION + queries_by_split["train"][i] for i in train_ids_ord], tokenizer, model, device=device_str, batch_size=batch_size, max_length=max_length)
        val_q_vecs = encode_texts([QUERY_INSTRUCTION + queries_by_split["val"][i] for i in val_ids_ord], tokenizer, model, device=device_str, batch_size=batch_size, max_length=max_length)
        test_q_vecs = encode_texts([QUERY_INSTRUCTION + queries_by_split["test"][i] for i in test_ids_ord], tokenizer, model, device=device_str, batch_size=batch_size, max_length=max_length)
        del model, tokenizer
        torch.cuda.empty_cache()
        np.savez(emb_path, corpus=cand_vecs, train_q=train_q_vecs, val_q=val_q_vecs, test_q=test_q_vecs)

    train_q_ids = np.asarray(sorted(queries_by_split["train"]), dtype=np.int64)
    val_q_ids = np.asarray(sorted(queries_by_split["val"]), dtype=np.int64)
    test_q_ids = np.asarray(sorted(queries_by_split["test"]), dtype=np.int64)
    val_labels = [set(qrels_by_split["val"][int(i)]) for i in val_q_ids]
    test_labels = [set(qrels_by_split["test"][int(i)]) for i in test_q_ids]

    t_h = perf_counter()
    history = build_train_history(data, train_q_ids)
    hist_fit_s = perf_counter() - t_h
    train_api_set = set(int(i) for i in history.train_api_ids)

    all_warm_test_queries = sum(lbl.issubset(train_api_set) for lbl in test_labels)
    val_cov = _coverage_table(set(corpus_dict), val_labels, train_api_set, "validation")
    test_cov = _coverage_table(set(corpus_dict), test_labels, train_api_set, "test")
    test_cov["all_relevant_in_train_queries"] = int(all_warm_test_queries)
    test_cov["all_relevant_in_train_share"] = float(all_warm_test_queries / len(test_labels))
    test_cov["train_history_queries"] = int(len(train_q_ids))

    # 3. Train Two-Tower in all 3 modes on filtered ToolBench train
    train_item_vecs = cand_vecs[history.train_api_ids]
    train_positives = [
        np.asarray(sorted(history.api_id_to_col[api] for api in qrels_by_split["train"][int(qid)]), dtype=np.int64)
        for qid in train_q_ids
    ]

    dim = cand_vecs.shape[1]
    tt_results = {}
    tt_models = {}
    tt_rows = []
    for mode in TWO_TOWER_MODES:
        print(f"[{encoder_name}] C-match Training Two-Tower ({mode})...", flush=True)
        res = train_two_tower_mode(
            mode=mode,
            train_query_vecs=train_q_vecs,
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
    tt_df.to_csv(run_dir / "two_tower_modes.csv", index=False)
    best_tt_model = tt_models[best_tt_mode]
    tt_train_vecs = project_vectors(best_tt_model.query, train_q_vecs, device)

    # 4. Tune all methods strictly on ToolBench C-match validation
    bge_fit_cfg = {"encoder": encoder_name, "max_length": max_length, "pooling": "CLS"}
    cf_fcfg = {"encoder": encoder_name, "neighbor_weighting": "cosine"}

    val_bge_sc = compute_semantic_scores(val_q_vecs, cand_vecs, device)
    val_bge_rk = topk_from_scores(val_bge_sc, cand_ids, k=max(CUTOFFS))

    val_trials = []
    val_winners = {}
    val_scores = {}
    val_ranks = {}
    rec, mat = _evaluate_rankings("BGE", "BGE", bge_fit_cfg, {}, val_bge_rk, val_labels, fit_s=0.0, prepare_s=0.0, rank_s=0.0)
    val_trials.append(rec)
    val_winners["BGE"], val_scores["BGE"], val_ranks["BGE"] = rec, mat, val_bge_rk

    val_tt_sc_best = None
    for mode in TWO_TOWER_MODES:
        qp = project_vectors(tt_models[mode].query, val_q_vecs, device)
        ip = project_vectors(tt_models[mode].item, cand_vecs, device)
        sc = compute_semantic_scores(qp, ip, device)
        rk = topk_from_scores(sc, cand_ids, k=max(CUTOFFS))
        fcfg = {"encoder": encoder_name, "mode": mode, "learning_rate": tt_results[mode].best_record["learning_rate"], "epoch": tt_results[mode].best_record["epoch"]}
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

    val_nn_idx, val_nn_sim = find_nearest_train_queries(val_q_vecs, train_q_vecs, train_q_ids, max(NEIGHBORS_GRID), device)
    val_cf_cache = {}
    best_cf = None
    best_bge_hyb = None
    for m in NEIGHBORS_GRID:
        cf_sc, no_nn = compute_cf_scores(val_nn_idx, val_nn_sim, m, history, cand_ids)
        val_cf_cache[m] = (cf_sc, no_nn)
        rk = topk_from_scores(cf_sc, cand_ids, k=max(CUTOFFS))
        rec, mat = _evaluate_rankings("Direct Query-kNN CF", "Direct Query-kNN CF", cf_fcfg, {"m": m}, rk, val_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
        val_trials.append(rec)
        if best_cf is None or _selection_key(rec) < _selection_key(best_cf[0]):
            best_cf = (rec, mat, rk, m)
        for alpha in ALPHAS_GRID:
            hsc = fuse_scores(val_bge_sc, cf_sc, no_nn, alpha)
            hrk = topk_from_scores(hsc, cand_ids, k=max(CUTOFFS))
            rech, math_ = _evaluate_rankings("BGE + Direct Query-kNN CF", "BGE + Direct Query-kNN CF", cf_fcfg, {"m": m, "alpha": alpha}, hrk, val_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
            val_trials.append(rech)
            if best_bge_hyb is None or _selection_key(rech) < _selection_key(best_bge_hyb[0]):
                best_bge_hyb = (rech, math_, hrk, m, alpha, hsc)

    val_winners["Direct Query-kNN CF"], val_scores["Direct Query-kNN CF"], val_ranks["Direct Query-kNN CF"], best_cf_m = best_cf
    val_winners["BGE + Direct Query-kNN CF"], val_scores["BGE + Direct Query-kNN CF"], val_ranks["BGE + Direct Query-kNN CF"], best_bge_hyb_m, best_bge_hyb_alpha, val_bge_hyb_sc = best_bge_hyb

    val_tt_q = project_vectors(best_tt_model.query, val_q_vecs, device)
    val_tt_nn_idx, val_tt_nn_sim = find_nearest_train_queries(val_tt_q, tt_train_vecs, train_q_ids, max(NEIGHBORS_GRID), device)
    tt_hyb_fcfg = {**json.loads(val_winners["Two-Tower"]["fit_config"]), "neighbor_weighting": "cosine"}
    best_tt_hyb = None
    for m in NEIGHBORS_GRID:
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
        ("BGE + Cooc", "BGE", val_bge_sc, bge_fit_cfg, {}, hist_fit_s),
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
        "BGE", "BGE + Cooc",
        "Direct Query-kNN CF", "Direct Query-kNN CF + Cooc",
        "Two-Tower (MSE)", "Two-Tower (BPR/random)", "Two-Tower (BPR/semantic)",
        "Two-Tower", "Two-Tower + Cooc",
        "BGE + Direct Query-kNN CF", "BGE + Direct Query-kNN CF + Cooc",
        "Two-Tower + Direct Query-kNN CF", "Two-Tower + Direct Query-kNN CF + Cooc",
    ]

    _save_split_outputs(
        run_dir / "validation",
        split_name="val",
        all_query_ids=val_q_ids,
        eval_query_ids=val_q_ids,
        cand_ids=cand_ids,
        coverage_df=val_cov,
        trials_records=val_trials,
        winner_records={m: val_winners[m] for m in model_order},
        winner_scores={m: val_scores[m] for m in model_order},
        winner_rankings={m: val_ranks[m] for m in model_order},
        paired_base_map=paired_base_map,
        bootstrap_seed=bootstrap_seed,
        train_query_ids=train_q_ids,
    )

    # 5. Evaluate FROZEN models on official ToolLens test (full 464 catalog, no ToolLens history)
    test_bge_sc = compute_semantic_scores(test_q_vecs, cand_vecs, device)
    test_bge_rk = topk_from_scores(test_bge_sc, cand_ids, k=max(CUTOFFS))

    tw = {}
    ts = {}
    tr = {}
    tw["BGE"], ts["BGE"] = _evaluate_rankings("BGE", "BGE", bge_fit_cfg, {}, test_bge_rk, test_labels, fit_s=0.0, prepare_s=0.0, rank_s=0.0)
    tr["BGE"] = test_bge_rk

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

    t_nn_idx, t_nn_sim = find_nearest_train_queries(test_q_vecs, train_q_vecs, train_q_ids, max(best_cf_m, best_bge_hyb_m), device)
    t_cf_sc, t_cf_no_nn = compute_cf_scores(t_nn_idx, t_nn_sim, best_cf_m, history, cand_ids)
    t_cf_rk = topk_from_scores(t_cf_sc, cand_ids, k=max(CUTOFFS))
    tw["Direct Query-kNN CF"], ts["Direct Query-kNN CF"] = _evaluate_rankings("Direct Query-kNN CF", "Direct Query-kNN CF", cf_fcfg, {"m": best_cf_m}, t_cf_rk, test_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
    tr["Direct Query-kNN CF"] = t_cf_rk

    h_cf_sc, h_no_nn = (t_cf_sc, t_cf_no_nn) if best_bge_hyb_m == best_cf_m else compute_cf_scores(t_nn_idx, t_nn_sim, best_bge_hyb_m, history, cand_ids)
    t_bge_hyb_sc = fuse_scores(test_bge_sc, h_cf_sc, h_no_nn, best_bge_hyb_alpha)
    t_bge_hyb_rk = topk_from_scores(t_bge_hyb_sc, cand_ids, k=max(CUTOFFS))
    tw["BGE + Direct Query-kNN CF"], ts["BGE + Direct Query-kNN CF"] = _evaluate_rankings("BGE + Direct Query-kNN CF", "BGE + Direct Query-kNN CF", cf_fcfg, {"m": best_bge_hyb_m, "alpha": best_bge_hyb_alpha}, t_bge_hyb_rk, test_labels, fit_s=hist_fit_s, prepare_s=0.0, rank_s=0.0)
    tr["BGE + Direct Query-kNN CF"] = t_bge_hyb_rk

    t_tt_q = project_vectors(best_tt_model.query, test_q_vecs, device)
    t_tt_nn_idx, t_tt_nn_sim = find_nearest_train_queries(t_tt_q, tt_train_vecs, train_q_ids, best_tt_hyb_m, device)
    t_tt_cf_sc, t_tt_no_nn = compute_cf_scores(t_tt_nn_idx, t_tt_nn_sim, best_tt_hyb_m, history, cand_ids)
    t_tt_hyb_sc = fuse_scores(test_tt_sc_best, t_tt_cf_sc, t_tt_no_nn, best_tt_hyb_alpha)
    t_tt_hyb_rk = topk_from_scores(t_tt_hyb_sc, cand_ids, k=max(CUTOFFS))
    tw["Two-Tower + Direct Query-kNN CF"], ts["Two-Tower + Direct Query-kNN CF"] = _evaluate_rankings("Two-Tower + Direct Query-kNN CF", "Two-Tower + Direct Query-kNN CF", tt_hyb_fcfg, {"m": best_tt_hyb_m, "alpha": best_tt_hyb_alpha}, t_tt_hyb_rk, test_labels, fit_s=tt_results[best_tt_mode].fit_s + hist_fit_s, prepare_s=0.0, rank_s=0.0)
    tr["Two-Tower + Direct Query-kNN CF"] = t_tt_hyb_rk

    t_cooc_specs = [
        ("BGE + Cooc", "BGE", test_bge_sc, bge_fit_cfg, {}, hist_fit_s),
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
        run_dir / "test",
        split_name="test",
        all_query_ids=test_q_ids,
        eval_query_ids=test_q_ids,
        cand_ids=cand_ids,
        coverage_df=test_cov,
        trials_records=[tw[m] for m in model_order],
        winner_records={m: tw[m] for m in model_order},
        winner_scores={m: ts[m] for m in model_order},
        winner_rankings={m: tr[m] for m in model_order},
        paired_base_map=paired_base_map,
        bootstrap_seed=bootstrap_seed,
    )

    atomic_write_json(
        run_dir / "cmatch_summary.json",
        {
            "status": "completed",
            "encoder_name": encoder_name,
            "winning_two_tower_mode": best_tt_mode,
            "train_history_queries": int(len(train_q_ids)),
            "val_queries": int(len(val_q_ids)),
            "test_queries": int(len(test_q_ids)),
            "all_relevant_in_train_queries": int(all_warm_test_queries),
            "all_relevant_in_train_share": float(all_warm_test_queries / len(test_labels)),
            "transfer_audit": audit,
            "elapsed_s": perf_counter() - started,
        },
    )
    print(
        f"=== Completed Exp6 C-match ({encoder_name}) in {perf_counter() - started:.1f}s | "
        f"train={len(train_q_ids)}, all_warm_test={all_warm_test_queries}/{len(test_labels)} | "
        f"BGE={tw['BGE']['FullCoverage@10']:.4f}, BGE+CF={tw['BGE + Direct Query-kNN CF']['FullCoverage@10']:.4f}, "
        f"TT({best_tt_mode})={tw['Two-Tower']['FullCoverage@10']:.4f}, TT+CF={tw['Two-Tower + Direct Query-kNN CF']['FullCoverage@10']:.4f} ===",
        flush=True,
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-prepared", type=Path, required=True)
    parser.add_argument("--target-prepared", type=Path, required=True)
    parser.add_argument("--cmatch-data-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--encoder-name", required=True, choices=("bge-small", "bge-base"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--bootstrap-seed", type=int, default=68)
    args = parser.parse_args()
    run_exp6_cmatch(
        source_prepared=args.source_prepared,
        target_prepared=args.target_prepared,
        cmatch_data_dir=args.cmatch_data_dir,
        weights=args.weights,
        encoder_name=args.encoder_name,
        output_root=args.output_root,
        device_str=args.device,
        seed=args.seed,
        bootstrap_seed=args.bootstrap_seed,
    )


if __name__ == "__main__":
    main()

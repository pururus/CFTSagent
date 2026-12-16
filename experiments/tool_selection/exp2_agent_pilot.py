"""Experiment 2 (H4): LLM-agent pilot over frozen retrieval winners.

Uses local Qwen3-4B-Instruct-2507, MirrorAPI-Cache simulator, FAC judge,
and bounded SDPA attention on 100 held-out ToolBench G3 test tasks.

Compact high-contrast method lineup (4 methods x 4 K x 100 tasks = 1,600 episodes):
  - oracle            (full-gold positive control, padded with bge_base up to K)
  - bge_base          (frozen BGE-base, Exp 1 full/ToolBench-G3)
  - two_tower_base    (Two-Tower MSE over BGE-base, Exp 1 full/ToolBench-G3)
  - tt_direct_cf_base (Two-Tower + Direct Query-kNN CF over BGE-base, Exp 1 full/ToolBench-G3)
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.tool_selection.core.data_io import TOOLBENCH, load_experiment_inputs
from experiments.tool_selection.exp2_runtime import (
    KS,
    LIMITS,
    LocalModel,
    MODELS,
    REVISION,
    digest,
    load,
    memory_stress,
    run_task,
    save,
    simulator_bridge,
    tool_name,
    upstream_symbols,
)
from experiments.tool_selection.core.corpus import canonical_identity

METHODS = ("oracle", "bge_base", "two_tower_base", "tt_direct_cf_base")
METHOD_TO_EXP1_NAME = {
    "bge_base": "BGE",
    "two_tower_base": "Two-Tower",
    "tt_direct_cf_base": "Two-Tower + Direct Query-kNN CF",
}
COLT_PAT = re.compile(
    r"category_name:(?P<cat>.*?), tool_name:(?P<tool>.*?), api_name:(?P<api>.*?), api_description:",
    re.DOTALL,
)


def _load_tb_corpus_schemas(prepared_tb_corpus: Path) -> dict[tuple[str, str], dict]:
    by_ident = {}
    with prepared_tb_corpus.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = canonical_identity(*r["identity"])
            by_ident[key] = {"id": r["id"], "identity": r["identity"], "schema": json.loads(r["text"])}
    return by_ident


def prepare_bind(args: argparse.Namespace) -> None:
    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "tasks.json").exists():
        print(f"Already prepared: {out / 'tasks.json'}", flush=True)
        return

    prepared, provenance = load_experiment_inputs(args.repo_root)
    g3 = prepared[TOOLBENCH[2]]

    # 1. Map all 1,419 G3 API_ids -> full JSON schemas from prepared/toolbench/corpus.jsonl
    tb_schemas = _load_tb_corpus_schemas(args.prepared_tb / "corpus.jsonl")
    api_id_to_str: dict[int, str] = {}
    endpoints: dict[str, dict] = {}
    for api_id, doc in sorted(g3.corpus.items()):
        m = COLT_PAT.match(doc["description"])
        if not m:
            raise ValueError(f"Cannot parse COLT description for G3 API_id={api_id}")
        key = canonical_identity(m.group("tool").strip(), m.group("api").strip())
        if key not in tb_schemas:
            raise ValueError(f"Missing prepared/toolbench schema for G3 API_id={api_id} {key}")
        entry = tb_schemas[key]
        sid = f"g{api_id:04d}_{entry['id']}"
        api_id_to_str[int(api_id)] = sid
        endpoints[sid] = {
            "g3_api_id": int(api_id),
            "tb_endpoint_id": entry["id"],
            "identity": entry["identity"],
            "schema": entry["schema"],
            "function_name": tool_name(sid, entry["schema"]),
        }

    aliases = [e["function_name"] for e in endpoints.values()]
    if len(aliases) != len(set(aliases)):
        raise ValueError("Function name collision across G3 catalog")

    # 2. Load frozen Experiment 1 predictions (bge-base / full / ToolBench-G3 / in_domain / test)
    pred_dir: Path = args.exp1_pred_dir
    pred_index = load(pred_dir / "predictions_index.json")
    name_to_key = {v: k for k, v in pred_index.items()}
    with np.load(pred_dir / "predictions.npz", allow_pickle=False) as arc:
        req_ids = arc["request_ids"].astype(np.int64)
        req_to_row = {int(qid): idx for idx, qid in enumerate(req_ids)}
        raw_preds = {
            method: arc[name_to_key[exp1_name]].astype(np.int64)
            for method, exp1_name in METHOD_TO_EXP1_NAME.items()
        }

    # 3. Identify StableToolBench certified solvable queries strictly inside ToolBench G3 [test]
    solvable_texts: dict[str, list[str]] = {}
    for path in sorted((args.raw / "source/solvable_queries/test_instruction").glob("G[23]*.json")):
        for row in load(path):
            solvable_texts.setdefault(row["query"], []).append(path.stem)

    heldout = []
    for qid in sorted(g3.queries["test"]):
        pos_ids = sorted(api for api, rel in g3.qrels["test"].get(int(qid), {}).items() if rel > 0)
        if not pos_ids or int(qid) not in req_to_row:
            continue
        text = g3.queries["test"][int(qid)]
        heldout.append(
            {
                "id": f"G3:{qid}",
                "g3_request_id": int(qid),
                "group": "G3",
                "split": "test",
                "text": text,
                "relevant": [api_id_to_str[a] for a in pos_ids],
                "known_solvable": text in solvable_texts,
                "solvable_source_groups": solvable_texts.get(text, []),
                "oracle_capacity": {str(k): len(pos_ids) <= k for k in KS},
            }
        )

    certified = sorted((q for q in heldout if q["known_solvable"]), key=lambda q: q["id"])
    rest = sorted((q for q in heldout if not q["known_solvable"]), key=lambda q: q["id"])
    random.Random(42).shuffle(rest)
    if args.count < len(certified) or args.count > len(heldout):
        raise ValueError(f"Invalid count={args.count} for certified={len(certified)}, heldout={len(heldout)}")
    selected = certified + rest[: args.count - len(certified)]
    random.Random(42).shuffle(selected)

    rankings: dict[str, dict[str, list[str]]] = {m: {} for m in METHOD_TO_EXP1_NAME}
    for task in selected:
        row_idx = req_to_row[task["g3_request_id"]]
        for method, mat in raw_preds.items():
            ranked_sids = [api_id_to_str[int(a)] for a in mat[row_idx][:20]]
            if len(ranked_sids) < 20 or len(set(ranked_sids)) != 20:
                raise ValueError(f"Invalid top-20 ranking for {method} on {task['id']}")
            rankings[method][task["id"]] = ranked_sids

    protocol = {
        "protocol": "exp2_agent_pilot_unified_cf_experiments",
        "source_dataset": "ToolBench G3 (CF-experiments full / bge-base)",
        "requested_count": args.count,
        "actual_count": len(selected),
        "sampling": {"seed": 42, "split": "ToolBench G3 test (0 overlap with train/val)"},
        "selected_strata": dict(Counter(f"G3:known_solvable={q['known_solvable']}" for q in selected)),
        "methods": list(METHODS),
        "method_to_exp1": METHOD_TO_EXP1_NAME,
        "k": list(KS),
        "limits": LIMITS,
        "oracle": "full-gold",
        "source_tables": provenance["full"][TOOLBENCH[2]],
        "exp1_predictions_sha256": digest(pred_dir / "predictions.npz"),
        "source_revision": REVISION,
        "models": {k: {"repository": v[0], "revision": v[1]} for k, v in MODELS.items()},
    }
    save(out / "tasks.json", {"protocol": protocol, "tasks": selected})
    save(
        out / "candidates.json",
        {
            "tasks_sha256": digest(out / "tasks.json"),
            "exp1_predictions_sha256": digest(pred_dir / "predictions.npz"),
            "methods": list(METHODS),
            "rankings": rankings,
        },
    )
    save(out / "endpoints.json", endpoints)

    # Report retrieval metrics on the selected 100 tasks for quick sanity check
    for method in METHOD_TO_EXP1_NAME:
        fc10 = np.mean([set(t["relevant"]).issubset(set(rankings[method][t["id"]][:10])) for t in selected])
        r10 = np.mean([len(set(t["relevant"]) & set(rankings[method][t["id"]][:10])) / len(t["relevant"]) for t in selected])
        print(f"  100-task pilot slice {method:18s}: FC@10={fc10:.3f}, R@10={r10:.3f}", flush=True)
    print(json.dumps({"tasks": len(selected), "strata": protocol["selected_strata"], "output": str(out)}), flush=True)


def run_shard(args: argparse.Namespace) -> None:
    import torch

    torch.manual_seed(42)
    task_path = args.output / "tasks.json"
    cand_path = args.output / "candidates.json"
    ep_path = args.output / "endpoints.json"
    frozen = load(task_path)
    bound = load(cand_path)
    endpoints = load(ep_path)
    documents = {sid: info["schema"] for sid, info in endpoints.items()}

    provenance = {
        "tasks_sha256": digest(task_path),
        "candidates_sha256": digest(cand_path),
        "source_sha256": digest(__file__),
    }
    if bound["tasks_sha256"] != provenance["tasks_sha256"]:
        raise ValueError("Bound candidates refer to a different tasks.json")
    if not args.smoke and not (args.output / "smoke.json").exists():
        raise ValueError("Full-stack smoke proof must pass before running shards")

    methods = tuple(frozen["protocol"]["methods"])
    conditions = [(m, k) for m in methods for k in KS]
    if args.smoke:
        method, k = "oracle", 20
        tasks = [q for q in frozen["tasks"] if q["known_solvable"]][:1]
        out_path = args.output / "smoke-records.jsonl"
    else:
        cond_idx = args.array_idx // args.shards
        shard_idx = args.array_idx % args.shards
        method, k = conditions[cond_idx]
        tasks = frozen["tasks"][shard_idx:: args.shards]
        out_path = args.output / "records" / f"{method}-k{k}-shard{shard_idx}.jsonl"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    judged_path = out_path.with_suffix(".judged.json")
    if judged_path.exists() and not args.smoke:
        existing = load(judged_path)
        if all(existing.get(key) == val for key, val in provenance.items()):
            print(f"Already complete: {judged_path}", flush=True)
            return

    ckpt_dir = args.output / ".checkpoints" / out_path.stem
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpts = {q["id"]: ckpt_dir / (q["id"].replace(":", "_") + ".json") for q in tasks}
    completed = {}
    for qid, p in ckpts.items():
        if p.exists():
            rec = load(p)
            if all(rec.get(key) == val for key, val in provenance.items()):
                completed[qid] = rec

    todo = [q for q in tasks if q["id"] not in completed]
    if todo:
        agent = LocalModel(args.model_root / "agent")
        simulator = LocalModel(args.model_root / "simulator")
        if args.smoke:
            memory_stress(agent, simulator, args.output)
        simulate, usage = simulator_bridge(args.raw, simulator)
        for task in todo:
            semantic = bound["rankings"]["bge_base"][task["id"]]
            if method == "oracle":
                cands = sorted(task["relevant"])
                cands += [i for i in semantic if i not in task["relevant"]][: max(0, k - len(cands))]
            else:
                cands = bound["rankings"][method][task["id"]][:k]
            rec = run_task(task, cands, documents, agent, simulate, usage, method, k)
            rec.update(provenance)
            save(ckpts[task["id"]], rec)
            completed[task["id"]] = rec
            print(
                json.dumps({"id": task["id"], "method": method, "k": k, "status": rec["status"], "calls": rec["calls"], "seconds": round(rec["seconds"], 1)}),
                flush=True,
            )
        del simulate, agent, simulator
        gc.collect()
        torch.cuda.empty_cache()

    judge = None
    official = None
    published_fields = (
        "id", "method", "k", "known_solvable", "candidates", "candidate_count", "oracle_over_k",
        "status", "observation_truncation", "context_limit_tokens", "calls",
        "agent_prompt_tokens", "agent_completion_tokens", "simulator_prompt_tokens",
        "simulator_completion_tokens", "judge_prompt_tokens", "judge_completion_tokens",
        "seconds", "tasks_sha256", "candidates_sha256", "fac_success",
    )
    judged = []
    for task in tasks:
        rec = completed[task["id"]]
        if "fac_success" not in rec:
            final = rec["final_answer"]
            if final:
                if judge is None:
                    judge = LocalModel(args.model_root / "judge")
                    official = upstream_symbols(args.raw / "source/toolbench/tooleval/fac_eval.py", {"PROMPT", "get_response"})
                prompt = official["PROMPT"].format(query=task["text"], answer=final)
                text, inputs, outputs = judge.generate([{"role": "user", "content": prompt}], LIMITS["judge_output_tokens"])
                success = official["get_response"](text)
            else:
                text, inputs, outputs, success = "Answer Status: \nUnsolved\nReason: No final answer", 0, 0, 0
            rec.update(fac_success=success, fac_judgment=text, judge_prompt_tokens=inputs, judge_completion_tokens=outputs)
            save(ckpts[task["id"]], rec)
        judged.append({key: rec[key] for key in published_fields})

    save(judged_path, {**provenance, "versions": {"torch": torch.__version__}, "records": judged})
    if args.smoke:
        executed = bool(
            judged and judged[0]["calls"] > 0
            and judged[0].get("simulator_completion_tokens", 0) > 0
            and judged[0].get("judge_completion_tokens", 0) > 0
        )
        save(args.output / "smoke.json", {"full_stack_executed": executed, "artifact": judged_path.name})
        if not executed:
            raise RuntimeError("Smoke proof failed to exercise full agent + simulator + judge stack")
    print(f"Saved {judged_path}", flush=True)


def summarize(args: argparse.Namespace) -> None:
    frozen = load(args.output / "tasks.json")
    methods = tuple(frozen["protocol"]["methods"])
    tasks_by_id = {q["id"]: q for q in frozen["tasks"]}
    expected = set(tasks_by_id)

    conditions = {}
    all_episodes = []
    for method in methods:
        for k in KS:
            items = [
                r
                for p in sorted((args.output / "records").glob(f"{method}-k{k}-shard*.judged.json"))
                for r in load(p)["records"]
            ]
            conditions[method, k] = {r["id"]: r for r in items}
            all_episodes.extend(items)

    complete = all(set(c) == expected for c in conditions.values())
    rows_summary = []
    for method in methods:
        for k in KS:
            recs = conditions[method, k]
            vals = np.asarray([r["fac_success"] for r in recs.values() if r["fac_success"] is not None], dtype=np.float64)
            rng = np.random.default_rng(68)
            ci_lo, ci_hi = (
                np.quantile(vals[rng.integers(len(vals), size=(1000, len(vals)))].mean(axis=1), [0.025, 0.975]).tolist()
                if len(vals) >= 2
                else (np.nan, np.nan)
            )
            # Retrieval coverage on these exact episodes
            recalls = []
            fcs = []
            for tid, r in recs.items():
                rel = set(tasks_by_id[tid]["relevant"])
                cset = set(r["candidates"])
                recalls.append(len(rel & cset) / len(rel))
                fcs.append(1.0 if rel.issubset(cset) else 0.0)
            rows_summary.append(
                {
                    "method": method,
                    "k": k,
                    "tasks_received": len(recs),
                    "expected_tasks": len(expected),
                    "fac_success_rate": float(vals.mean()) if len(vals) else np.nan,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "retrieval_recall": float(np.mean(recalls)) if recalls else np.nan,
                    "retrieval_full_coverage": float(np.mean(fcs)) if fcs else np.nan,
                    "total_calls": int(sum(r.get("calls", 0) for r in recs.values())),
                    "total_agent_tokens": int(sum(r.get("agent_prompt_tokens", 0) + r.get("agent_completion_tokens", 0) for r in recs.values())),
                    "total_simulator_tokens": int(sum(r.get("simulator_prompt_tokens", 0) + r.get("simulator_completion_tokens", 0) for r in recs.values())),
                }
            )

    paired_rows = []
    pairs = [
        ("two_tower_base", "bge_base"),
        ("tt_direct_cf_base", "bge_base"),
        ("tt_direct_cf_base", "two_tower_base"),
        ("oracle", "bge_base"),
        ("oracle", "two_tower_base"),
        ("oracle", "tt_direct_cf_base"),
    ]
    for k in KS:
        for left, right in pairs:
            if left not in methods or right not in methods:
                continue
            a, b = conditions[left, k], conditions[right, k]
            common = sorted(i for i in (set(a) & set(b)) if a[i]["fac_success"] is not None and b[i]["fac_success"] is not None)
            if len(common) < 2:
                continue
            diff = np.asarray([a[i]["fac_success"] - b[i]["fac_success"] for i in common], dtype=np.float64)
            rng = np.random.default_rng(68)
            draws = diff[rng.integers(len(diff), size=(1000, len(diff)))].mean(axis=1)
            paired_rows.append(
                {
                    "k": k,
                    "left": left,
                    "right": right,
                    "tasks": len(common),
                    "left_rate": float(np.mean([a[i]["fac_success"] for i in common])),
                    "right_rate": float(np.mean([b[i]["fac_success"] for i in common])),
                    "delta": float(diff.mean()),
                    "delta_low": float(np.quantile(draws, 0.025)),
                    "delta_high": float(np.quantile(draws, 0.975)),
                }
            )

    # Spearman correlation between retrieval Recall / FC and FAC success across non-oracle episodes
    non_oracle = [r for r in all_episodes if r["method"] != "oracle" and r["fac_success"] is not None]
    corr = {}
    if len(non_oracle) >= 10:
        r_vec = [len(set(tasks_by_id[r["id"]]["relevant"]) & set(r["candidates"])) / len(tasks_by_id[r["id"]]["relevant"]) for r in non_oracle]
        fc_vec = [1.0 if set(tasks_by_id[r["id"]]["relevant"]).issubset(set(r["candidates"])) else 0.0 for r in non_oracle]
        s_vec = [r["fac_success"] for r in non_oracle]
        sp_r = spearmanr(r_vec, s_vec)
        sp_fc = spearmanr(fc_vec, s_vec)
        corr = {
            "n_non_oracle_episodes": len(non_oracle),
            "spearman_recall_vs_success": float(sp_r.statistic),
            "spearman_recall_pvalue": float(sp_r.pvalue),
            "spearman_fc_vs_success": float(sp_fc.statistic),
            "spearman_fc_pvalue": float(sp_fc.pvalue),
        }

    pd.DataFrame(rows_summary).to_csv(args.output / "summary_table.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(args.output / "paired_differences.csv", index=False)
    save(
        args.output / "summary.json",
        {
            "pilot_complete": complete,
            "expected_tasks": len(expected),
            "total_episodes": len(all_episodes),
            "expected_episodes": len(methods) * len(KS) * len(expected),
            "correlations": corr,
            "summary_rows": rows_summary,
            "paired_rows": paired_rows,
        },
    )
    print(json.dumps({"pilot_complete": complete, "total_episodes": len(all_episodes), "correlations": corr}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_prep = sub.add_parser("prepare_bind")
    p_prep.add_argument("--repo-root", type=Path, required=True)
    p_prep.add_argument("--prepared-tb", type=Path, required=True)
    p_prep.add_argument("--raw", type=Path, required=True)
    p_prep.add_argument("--exp1-pred-dir", type=Path, required=True)
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--count", type=int, default=100)

    p_run = sub.add_parser("run_shard")
    p_run.add_argument("--raw", type=Path, required=True)
    p_run.add_argument("--model-root", type=Path, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--array-idx", type=int, default=0)
    p_run.add_argument("--shards", type=int, default=10)
    p_run.add_argument("--smoke", action="store_true")

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    globals()[args.action](args)


if __name__ == "__main__":
    main()

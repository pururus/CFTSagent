"""Experiment 5: Retrieval quality stratified by exact number of relevant APIs (1, 2, 3, ...).

Uses frozen Experiment 1 predictions without any re-tuning inside groups.
Marks cases where n_relevant > K (so FullCoverage@K is trivially 0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.dataset_io import apply_api_mapping
from experiments.evaluation import CUTOFFS, METRICS, metric_matrix, paired_intervals
from experiments.tool_selection.exp1_aggregate import ENCODERS, SOURCES, TARGETS
from experiments.tool_selection.core.data_io import (
    API_FORMATS,
    DATASETS,
    load_experiment_inputs,
    select_splits,
    transfer_mappings,
)

PAIRED_BASE_MAP = {
    "BGE + Cooc": "BGE",
    "Direct Query-kNN CF + Cooc": "Direct Query-kNN CF",
    "Two-Tower + Cooc": "Two-Tower",
    "BGE + Direct Query-kNN CF + Cooc": "BGE + Direct Query-kNN CF",
    "Two-Tower + Direct Query-kNN CF + Cooc": "Two-Tower + Direct Query-kNN CF",
    "BGE + Direct Query-kNN CF": "BGE",
    "Two-Tower + Direct Query-kNN CF": "Two-Tower",
    "Two-Tower": "BGE",
}


def _find_location(name: str):
    for loc in DATASETS:
        if loc.name.replace(" ", "-") == name or loc.name == name:
            return loc
    raise ValueError(f"Unknown dataset location: {name}")


def _paired_ci_safe(scores: dict[str, np.ndarray], *, seed: int, reference: str) -> pd.DataFrame:
    n = len(next(iter(scores.values())))
    if n >= 2:
        return paired_intervals(scores, seed=seed, repetitions=1000, reference=reference)
    # Single-query group: point estimate only, CI is NaN
    rows = []
    ref_vals = scores[reference][0]
    for model, cube in scores.items():
        pt = cube[0]
        for mi, metric in enumerate(METRICS):
            for ki, k in enumerate(CUTOFFS):
                rows.append(
                    {
                        "model": model,
                        "metric": metric,
                        "k": int(k),
                        "reference": reference,
                        "mean": float(pt[mi, ki]),
                        "low": np.nan,
                        "high": np.nan,
                        "delta": float(pt[mi, ki] - ref_vals[mi, ki]),
                        "delta_low": np.nan,
                        "delta_high": np.nan,
                    }
                )
    return pd.DataFrame(rows)


def run_exp5(
    repo_root: Path,
    exp1_root: Path,
    output_dir: Path,
    *,
    bootstrap_seed: int = 68,
) -> dict:
    prepared, _ = load_experiment_inputs(repo_root)
    mappings = transfer_mappings(prepared)

    metric_rows = []
    vs_bge_frames = []
    vs_base_frames = []
    ks_idx = np.asarray(CUTOFFS) - 1

    for encoder in ENCODERS:
        for api_format in API_FORMATS:
            for source_name in SOURCES:
                src_loc = _find_location(source_name)
                cell_dir = exp1_root / encoder / api_format / source_name
                if not (cell_dir / "cell_summary.json").is_file():
                    continue

                for eval_kind, target_name, rel_path in TARGETS[source_name]:
                    t_dir = cell_dir / rel_path
                    pred_path = t_dir / "predictions.npz"
                    idx_path = t_dir / "predictions_index.json"
                    if not pred_path.is_file() or not idx_path.is_file():
                        continue

                    tgt_loc = _find_location(target_name)
                    target_data = select_splits(prepared[tgt_loc], "test")
                    if eval_kind == "transfer":
                        target_data = apply_api_mapping(target_data, mappings[src_loc, tgt_loc])

                    pred_index = json.loads(idx_path.read_text(encoding="utf-8"))
                    with np.load(pred_path, allow_pickle=False) as archive:
                        req_ids = archive["request_ids"].astype(np.int64)
                        model_rankings = {
                            model_name: archive[key].tolist()
                            for key, model_name in pred_index.items()
                        }

                    qrels = target_data.qrels["test"]
                    labels = [{api for api, rel in qrels.get(int(qid), {}).items() if rel > 0} for qid in req_ids]
                    n_rel_arr = np.asarray([len(lbl) for lbl in labels], dtype=np.int64)

                    # Compute per-query metrics once per model for this target
                    model_cubes = {
                        model_name: metric_matrix(ranks, labels, kmax=max(CUTOFFS))[:, :, ks_idx]
                        for model_name, ranks in model_rankings.items()
                    }

                    for n_rel in sorted(set(int(x) for x in n_rel_arr)):
                        mask = n_rel_arr == n_rel
                        n_queries = int(mask.sum())
                        sub_cubes = {m: cube[mask] for m, cube in model_cubes.items()}

                        for model_name, cube in sub_cubes.items():
                            means = cube.mean(axis=0)
                            for mi, metric in enumerate(METRICS):
                                for ki, k in enumerate(CUTOFFS):
                                    metric_rows.append(
                                        {
                                            "encoder": encoder,
                                            "api_format": api_format,
                                            "source": source_name,
                                            "eval_kind": eval_kind,
                                            "target": target_name,
                                            "n_relevant": n_rel,
                                            "n_queries": n_queries,
                                            "model": model_name,
                                            "metric": metric,
                                            "k": int(k),
                                            "fc_trivially_zero": bool(metric == "FullCoverage" and n_rel > k),
                                            "value": float(means[mi, ki]),
                                        }
                                    )

                        # Paired vs BGE
                        p_bge = _paired_ci_safe(sub_cubes, seed=bootstrap_seed, reference="BGE")
                        p_bge.insert(0, "n_queries", n_queries)
                        p_bge.insert(0, "n_relevant", n_rel)
                        p_bge.insert(0, "target", target_name)
                        p_bge.insert(0, "eval_kind", eval_kind)
                        p_bge.insert(0, "source", source_name)
                        p_bge.insert(0, "api_format", api_format)
                        p_bge.insert(0, "encoder", encoder)
                        p_bge["fc_trivially_zero"] = (p_bge["metric"] == "FullCoverage") & (p_bge["n_relevant"] > p_bge["k"])
                        vs_bge_frames.append(p_bge)

                        # Paired vs exact base (Cooc & Hybrids)
                        valid_pairs = {m: r for m, r in PAIRED_BASE_MAP.items() if m in sub_cubes and r in sub_cubes}
                        if valid_pairs:
                            diffs = {m: sub_cubes[m] - sub_cubes[r] for m, r in valid_pairs.items()}
                            zero = "__zero__"
                            diffs[zero] = np.zeros_like(next(iter(diffs.values())))
                            p_base = _paired_ci_safe(diffs, seed=bootstrap_seed, reference=zero)
                            p_base = p_base[p_base["model"] != zero].copy()
                            p_base["reference"] = p_base["model"].map(valid_pairs)
                            p_base.insert(0, "n_queries", n_queries)
                            p_base.insert(0, "n_relevant", n_rel)
                            p_base.insert(0, "target", target_name)
                            p_base.insert(0, "eval_kind", eval_kind)
                            p_base.insert(0, "source", source_name)
                            p_base.insert(0, "api_format", api_format)
                            p_base.insert(0, "encoder", encoder)
                            p_base["fc_trivially_zero"] = (p_base["metric"] == "FullCoverage") & (p_base["n_relevant"] > p_base["k"])
                            vs_base_frames.append(
                                p_base[
                                    [
                                        "encoder", "api_format", "source", "eval_kind", "target",
                                        "n_relevant", "n_queries", "model", "reference", "metric", "k",
                                        "fc_trivially_zero", "delta", "delta_low", "delta_high",
                                    ]
                                ]
                            )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(output_dir / "exp5_metrics_by_nrel.csv", index=False)
    if vs_bge_frames:
        pd.concat(vs_bge_frames, ignore_index=True).to_csv(output_dir / "exp5_paired_vs_bge.csv", index=False)
    if vs_base_frames:
        pd.concat(vs_base_frames, ignore_index=True).to_csv(output_dir / "exp5_paired_vs_base.csv", index=False)

    # Compact in-domain summary for full format at K=10
    ind_full = metrics_df[
        (metrics_df["eval_kind"] == "in_domain")
        & (metrics_df["api_format"] == "full")
        & (metrics_df["k"] == 10)
        & (metrics_df["metric"] == "FullCoverage")
    ]
    if not ind_full.empty:
        piv = ind_full.pivot_table(
            index=["source", "encoder", "n_relevant", "n_queries", "fc_trivially_zero"],
            columns="model",
            values="value",
        ).reset_index()
        piv.to_csv(output_dir / "exp5_in_domain_full_fc10.csv", index=False)

    summary = {
        "rows_metrics": len(metrics_df),
        "output_dir": str(output_dir),
    }
    (output_dir / "status.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--exp1-root", type=Path, default=Path("output/exp1_res/fix"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/exp5_relevant_count"))
    parser.add_argument("--bootstrap-seed", type=int, default=68)
    args = parser.parse_args()
    run_exp5(args.repo_root, args.exp1_root, args.output_dir, bootstrap_seed=args.bootstrap_seed)


if __name__ == "__main__":
    main()

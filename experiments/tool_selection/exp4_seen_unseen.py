"""Experiment 4: Seen vs Unseen API combinations with frequency-matched pairs on ToolBench.

Evaluation setup:
  - Single test split (ToolBench G3 test), multi-API queries (>= 2 relevant APIs)
    where EVERY relevant API appeared in train.
  - Seen: exact set of relevant APIs appeared in train >= 1 time.
  - Unseen: exact set did not appear in train (subsets may have appeared).
  - Popularity of each API = count of train queries where it is relevant.
  - Match 1-to-1 pairs (Unseen, Seen) with identical n_relevant and close sorted
    popularity lists, fixing the proximity caliper strictly on validation.
  - Report frequency balance before & after matching, unmatched counts per group,
    hybrid gains over semantic in both groups, and paired 95% bootstrap CI for
    the difference of gains (Unseen - Seen) across matched pairs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from experiments.evaluation import CUTOFFS, METRICS, metric_matrix
from experiments.tool_selection.exp1_aggregate import ENCODERS
from experiments.tool_selection.core.data_io import API_FORMATS, TOOLBENCH, load_experiment_inputs

CALIPER_GRID = (0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00)
HYBRID_COMPARISONS = [
    ("BGE + Direct Query-kNN CF", "BGE"),
    ("BGE + Direct Query-kNN CF + Cooc", "BGE"),
    ("Two-Tower + Direct Query-kNN CF", "Two-Tower"),
    ("Two-Tower + Direct Query-kNN CF + Cooc", "Two-Tower"),
    ("Direct Query-kNN CF", "BGE"),
    ("BGE + Cooc", "BGE"),
    ("Two-Tower + Cooc", "Two-Tower"),
]


def _extract_groups(qrels_split: dict[int, dict[int, float]], train_freq: Counter, train_combos: set[frozenset[int]]):
    seen_rows = []
    unseen_rows = []
    counts = Counter()
    for qid in sorted(qrels_split):
        pos = frozenset(api for api, rel in qrels_split[qid].items() if rel > 0)
        if not pos:
            counts["no_positive"] += 1
            continue
        if len(pos) < 2:
            counts["single_api"] += 1
            continue
        if any(train_freq[a] == 0 for a in pos):
            counts["has_cold_api"] += 1
            continue
        freqs = sorted(int(train_freq[a]) for a in pos)
        log_freqs = np.log1p(np.asarray(freqs, dtype=np.float64))
        entry = {
            "request_id": int(qid),
            "n_relevant": len(pos),
            "freqs": freqs,
            "log_freqs": log_freqs,
            "mean_freq": float(np.mean(freqs)),
            "min_freq": int(freqs[0]),
            "max_freq": int(freqs[-1]),
            "mean_log_freq": float(np.mean(log_freqs)),
        }
        if pos in train_combos:
            seen_rows.append(entry)
            counts["seen_eligible"] += 1
        else:
            unseen_rows.append(entry)
            counts["unseen_eligible"] += 1
    return seen_rows, unseen_rows, dict(counts)


def _match_pairs(seen_rows: list[dict], unseen_rows: list[dict], caliper: float) -> list[dict]:
    """Exact 1-to-1 min-cost bipartite matching within each n_relevant under L_inf log-freq caliper."""
    by_n_seen: dict[int, list[dict]] = {}
    by_n_unseen: dict[int, list[dict]] = {}
    for row in seen_rows:
        by_n_seen.setdefault(row["n_relevant"], []).append(row)
    for row in unseen_rows:
        by_n_unseen.setdefault(row["n_relevant"], []).append(row)

    matched = []
    big_cost = 1e6
    for n_rel in sorted(set(by_n_seen) & set(by_n_unseen)):
        s_list = sorted(by_n_seen[n_rel], key=lambda r: r["request_id"])
        u_list = sorted(by_n_unseen[n_rel], key=lambda r: r["request_id"])
        s_mat = np.stack([r["log_freqs"] for r in s_list], axis=0)  # (Ns, n_rel)
        u_mat = np.stack([r["log_freqs"] for r in u_list], axis=0)  # (Nu, n_rel)
        # Pairwise L_inf distance on sorted log1p(freq) vectors
        diff = np.abs(u_mat[:, None, :] - s_mat[None, :, :])
        linf = diff.max(axis=2)  # (Nu, Ns)
        l1 = diff.mean(axis=2)
        # Primary: maximize number of valid matches (big_cost penalty for > caliper), secondary: minimize L_inf + tiny L1 tie-break
        cost = np.where(linf <= caliper, linf + 1e-3 * l1, big_cost + linf)
        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, ci in zip(row_ind, col_ind):
            if linf[ri, ci] <= caliper:
                u = u_list[int(ri)]
                s = s_list[int(ci)]
                matched.append(
                    {
                        "n_relevant": n_rel,
                        "unseen_request_id": u["request_id"],
                        "seen_request_id": s["request_id"],
                        "linf_log_dist": float(linf[ri, ci]),
                        "l1_log_dist": float(l1[ri, ci]),
                        "unseen_freqs": u["freqs"],
                        "seen_freqs": s["freqs"],
                        "unseen_mean_log_freq": u["mean_log_freq"],
                        "seen_mean_log_freq": s["mean_log_freq"],
                        "unseen_mean_freq": u["mean_freq"],
                        "seen_mean_freq": s["mean_freq"],
                    }
                )
    return matched


def _balance_stats(seen_rows: list[dict], unseen_rows: list[dict], stage: str, split: str) -> dict:
    s_raw = np.asarray([r["mean_freq"] for r in seen_rows], dtype=np.float64)
    u_raw = np.asarray([r["mean_freq"] for r in unseen_rows], dtype=np.float64)
    s_log = np.asarray([r["mean_log_freq"] for r in seen_rows], dtype=np.float64)
    u_log = np.asarray([r["mean_log_freq"] for r in unseen_rows], dtype=np.float64)
    s_min = np.asarray([np.log1p(r["min_freq"]) for r in seen_rows], dtype=np.float64)
    u_min = np.asarray([np.log1p(r["min_freq"]) for r in unseen_rows], dtype=np.float64)
    s_max = np.asarray([np.log1p(r["max_freq"]) for r in seen_rows], dtype=np.float64)
    u_max = np.asarray([np.log1p(r["max_freq"]) for r in unseen_rows], dtype=np.float64)

    def smd(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2 or len(b) < 2:
            return float("nan")
        pooled = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
        return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0

    return {
        "split": split,
        "stage": stage,
        "n_seen": len(seen_rows),
        "n_unseen": len(unseen_rows),
        "seen_mean_freq": float(s_raw.mean()) if len(s_raw) else np.nan,
        "unseen_mean_freq": float(u_raw.mean()) if len(u_raw) else np.nan,
        "seen_median_freq": float(np.median(s_raw)) if len(s_raw) else np.nan,
        "unseen_median_freq": float(np.median(u_raw)) if len(u_raw) else np.nan,
        "seen_mean_log_freq": float(s_log.mean()) if len(s_log) else np.nan,
        "unseen_mean_log_freq": float(u_log.mean()) if len(u_log) else np.nan,
        "smd_mean_log_freq": smd(u_log, s_log),
        "smd_min_log_freq": smd(u_min, s_min),
        "smd_max_log_freq": smd(u_max, s_max),
        "smd_mean_raw_freq": smd(u_raw, s_raw),
    }


def _select_caliper_on_val(val_seen: list[dict], val_unseen: list[dict]) -> tuple[float, pd.DataFrame]:
    """Select tightest L_inf log-freq caliper on validation with max |SMD| < 0.10 and retention >= 0.75."""
    s_by_id = {r["request_id"]: r for r in val_seen}
    u_by_id = {r["request_id"]: r for r in val_unseen}
    rows = []
    for cal in CALIPER_GRID:
        pairs = _match_pairs(val_seen, val_unseen, cal)
        m_seen = [s_by_id[p["seen_request_id"]] for p in pairs]
        m_unseen = [u_by_id[p["unseen_request_id"]] for p in pairs]
        bal = _balance_stats(m_seen, m_unseen, f"matched_cal_{cal}", "validation")
        max_abs_smd = max(
            abs(bal["smd_mean_log_freq"]),
            abs(bal["smd_min_log_freq"]),
            abs(bal["smd_max_log_freq"]),
        )
        retention = len(pairs) / max(1, len(val_unseen))
        rows.append(
            {
                "caliper_linf_log1p": cal,
                "matched_pairs": len(pairs),
                "unseen_retention": retention,
                "unmatched_unseen": len(val_unseen) - len(pairs),
                "unmatched_seen": len(val_seen) - len(pairs),
                "max_abs_smd_log": max_abs_smd,
                "smd_mean_log_freq": bal["smd_mean_log_freq"],
                "smd_min_log_freq": bal["smd_min_log_freq"],
                "smd_max_log_freq": bal["smd_max_log_freq"],
                "mean_pair_linf_dist": float(np.mean([p["linf_log_dist"] for p in pairs])) if pairs else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    eligible = df[(df["max_abs_smd_log"] < 0.10) & (df["unseen_retention"] >= 0.75)]
    if not eligible.empty:
        chosen = float(eligible.iloc[0]["caliper_linf_log1p"])
    else:
        # Fallback: best balance among calipers retaining >= 50%
        ok = df[df["unseen_retention"] >= 0.50]
        chosen = float((ok if not ok.empty else df).sort_values(["max_abs_smd_log", "caliper_linf_log1p"]).iloc[0]["caliper_linf_log1p"])
    df["selected"] = df["caliper_linf_log1p"] == chosen
    return chosen, df


def _bootstrap_ci(values: np.ndarray, *, seed: int = 68, reps: int = 1000) -> tuple[float, float, float]:
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    draws = values[idx].mean(axis=1)
    return mean, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def run_exp4(
    repo_root: Path,
    exp1_root: Path,
    output_dir: Path,
    *,
    bootstrap_seed: int = 68,
) -> dict:
    prepared, _ = load_experiment_inputs(repo_root)
    g3 = prepared[TOOLBENCH[2]]

    train_freq = Counter(api for links in g3.qrels["train"].values() for api, r in links.items() if r > 0)
    train_combos = {
        frozenset(api for api, r in links.items() if r > 0)
        for links in g3.qrels["train"].values()
        if any(r > 0 for r in links.values())
    }

    val_seen, val_unseen, val_counts = _extract_groups(g3.qrels["val"], train_freq, train_combos)
    test_seen, test_unseen, test_counts = _extract_groups(g3.qrels["test"], train_freq, train_combos)

    caliper, val_cal_df = _select_caliper_on_val(val_seen, val_unseen)
    test_pairs = _match_pairs(test_seen, test_unseen, caliper)

    s_test_by_id = {r["request_id"]: r for r in test_seen}
    u_test_by_id = {r["request_id"]: r for r in test_unseen}
    matched_test_seen = [s_test_by_id[p["seen_request_id"]] for p in test_pairs]
    matched_test_unseen = [u_test_by_id[p["unseen_request_id"]] for p in test_pairs]

    val_pairs = _match_pairs(val_seen, val_unseen, caliper)
    s_val_by_id = {r["request_id"]: r for r in val_seen}
    u_val_by_id = {r["request_id"]: r for r in val_unseen}
    balance_df = pd.DataFrame(
        [
            _balance_stats(val_seen, val_unseen, "before_matching", "validation"),
            _balance_stats([s_val_by_id[p["seen_request_id"]] for p in val_pairs],
                           [u_val_by_id[p["unseen_request_id"]] for p in val_pairs],
                           "after_matching", "validation"),
            _balance_stats(test_seen, test_unseen, "before_matching", "test"),
            _balance_stats(matched_test_seen, matched_test_unseen, "after_matching", "test"),
        ]
    )

    # Per-n_relevant matching counts on test
    nrel_counts = []
    for n_rel in sorted({r["n_relevant"] for r in test_seen} | {r["n_relevant"] for r in test_unseen}):
        tot_s = sum(r["n_relevant"] == n_rel for r in test_seen)
        tot_u = sum(r["n_relevant"] == n_rel for r in test_unseen)
        m_cnt = sum(p["n_relevant"] == n_rel for p in test_pairs)
        nrel_counts.append(
            {
                "n_relevant": n_rel,
                "seen_total": tot_s,
                "unseen_total": tot_u,
                "matched_pairs": m_cnt,
                "unmatched_seen": tot_s - m_cnt,
                "unmatched_unseen": tot_u - m_cnt,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    val_cal_df.to_csv(output_dir / "caliper_selection_val.csv", index=False)
    balance_df.to_csv(output_dir / "balance_before_after.csv", index=False)
    pd.DataFrame(nrel_counts).to_csv(output_dir / "matching_counts_by_nrel.csv", index=False)
    pd.DataFrame(test_pairs).to_csv(output_dir / "matched_pairs_test.csv", index=False)

    # Evaluate all Experiment 1 ToolBench-G3 in_domain predictions on matched Seen vs Unseen pairs
    ks_idx = np.asarray(CUTOFFS) - 1
    seen_all_ids = [r["request_id"] for r in test_seen]
    unseen_all_ids = [r["request_id"] for r in test_unseen]
    pair_seen_ids = [p["seen_request_id"] for p in test_pairs]
    pair_unseen_ids = [p["unseen_request_id"] for p in test_pairs]

    group_metric_rows = []
    gain_rows = []

    for encoder in ENCODERS:
        for api_format in API_FORMATS:
            t_dir = exp1_root / encoder / api_format / "ToolBench-G3" / "in_domain" / "test"
            if not (t_dir / "predictions.npz").is_file():
                continue
            pred_index = json.loads((t_dir / "predictions_index.json").read_text(encoding="utf-8"))
            with np.load(t_dir / "predictions.npz", allow_pickle=False) as archive:
                req_ids = archive["request_ids"].astype(np.int64)
                id_to_row = {int(qid): idx for idx, qid in enumerate(req_ids)}
                model_rankings = {name: archive[key].tolist() for key, name in pred_index.items()}

            labels = [{api for api, r in g3.qrels["test"].get(int(qid), {}).items() if r > 0} for qid in req_ids]
            model_cubes = {
                name: metric_matrix(ranks, labels, kmax=max(CUTOFFS))[:, :, ks_idx]
                for name, ranks in model_rankings.items()
            }

            idx_seen_all = np.asarray([id_to_row[i] for i in seen_all_ids], dtype=np.int64)
            idx_unseen_all = np.asarray([id_to_row[i] for i in unseen_all_ids], dtype=np.int64)
            idx_pair_seen = np.asarray([id_to_row[i] for i in pair_seen_ids], dtype=np.int64)
            idx_pair_unseen = np.asarray([id_to_row[i] for i in pair_unseen_ids], dtype=np.int64)

            groups = [
                ("all_seen", idx_seen_all),
                ("all_unseen", idx_unseen_all),
                ("matched_seen", idx_pair_seen),
                ("matched_unseen", idx_pair_unseen),
            ]
            for gname, gidx in groups:
                for mname, cube in model_cubes.items():
                    means = cube[gidx].mean(axis=0)
                    for mi, metric in enumerate(METRICS):
                        for ki, k in enumerate(CUTOFFS):
                            group_metric_rows.append(
                                {
                                    "encoder": encoder,
                                    "api_format": api_format,
                                    "group": gname,
                                    "n_queries": len(gidx),
                                    "model": mname,
                                    "metric": metric,
                                    "k": int(k),
                                    "value": float(means[mi, ki]),
                                }
                            )

            # Paired gains & difference-of-gains (Unseen - Seen) over matched pairs
            for m_hyb, m_sem in HYBRID_COMPARISONS:
                if m_hyb not in model_cubes or m_sem not in model_cubes:
                    continue
                gain_seen_mat = model_cubes[m_hyb][idx_pair_seen] - model_cubes[m_sem][idx_pair_seen]
                gain_unseen_mat = model_cubes[m_hyb][idx_pair_unseen] - model_cubes[m_sem][idx_pair_unseen]
                diff_mat = gain_unseen_mat - gain_seen_mat
                for mi, metric in enumerate(METRICS):
                    for ki, k in enumerate(CUTOFFS):
                        gs, gs_lo, gs_hi = _bootstrap_ci(gain_seen_mat[:, mi, ki], seed=bootstrap_seed)
                        gu, gu_lo, gu_hi = _bootstrap_ci(gain_unseen_mat[:, mi, ki], seed=bootstrap_seed)
                        dd, dd_lo, dd_hi = _bootstrap_ci(diff_mat[:, mi, ki], seed=bootstrap_seed)
                        gain_rows.append(
                            {
                                "encoder": encoder,
                                "api_format": api_format,
                                "hybrid_model": m_hyb,
                                "semantic_model": m_sem,
                                "metric": metric,
                                "k": int(k),
                                "n_pairs": len(test_pairs),
                                "seen_sem": float(model_cubes[m_sem][idx_pair_seen, mi, ki].mean()),
                                "seen_hyb": float(model_cubes[m_hyb][idx_pair_seen, mi, ki].mean()),
                                "gain_seen": gs,
                                "gain_seen_low": gs_lo,
                                "gain_seen_high": gs_hi,
                                "unseen_sem": float(model_cubes[m_sem][idx_pair_unseen, mi, ki].mean()),
                                "unseen_hyb": float(model_cubes[m_hyb][idx_pair_unseen, mi, ki].mean()),
                                "gain_unseen": gu,
                                "gain_unseen_low": gu_lo,
                                "gain_unseen_high": gu_hi,
                                "diff_unseen_minus_seen": dd,
                                "diff_low": dd_lo,
                                "diff_high": dd_hi,
                            }
                        )

    pd.DataFrame(group_metric_rows).to_csv(output_dir / "exp4_group_metrics.csv", index=False)
    gains_df = pd.DataFrame(gain_rows)
    gains_df.to_csv(output_dir / "exp4_paired_gains.csv", index=False)

    summary = {
        "dataset": "ToolBench G3",
        "selected_caliper_linf_log1p": caliper,
        "validation_counts": val_counts,
        "test_counts": test_counts,
        "test_matched_pairs": len(test_pairs),
        "test_unmatched_seen": len(test_seen) - len(test_pairs),
        "test_unmatched_unseen": len(test_unseen) - len(test_pairs),
        "output_dir": str(output_dir),
    }
    (output_dir / "status.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--exp1-root", type=Path, default=Path("output/exp1_unified"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/exp4_seen_unseen"))
    parser.add_argument("--bootstrap-seed", type=int, default=68)
    args = parser.parse_args()
    run_exp4(args.repo_root, args.exp1_root, args.output_dir, bootstrap_seed=args.bootstrap_seed)


if __name__ == "__main__":
    main()

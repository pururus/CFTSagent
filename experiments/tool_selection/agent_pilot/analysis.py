"""Link frozen retrieval quality to official FAC outcomes after the full pilot.

Associations are descriptive, not causal. Oracle is excluded from pooled
correlations. Bootstrap resamples tasks with all eight retrieval conditions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from ..data import _atomic_json, _atomic_jsonl
from ..metrics import METRIC_NAMES, retrieval_metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correlation(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def analyze(pilot: Path, output: Path, bootstrap: int = 1000):
    tasks_file, candidates_file = pilot / "tasks.json", pilot / "candidates.json"
    frozen = json.loads(tasks_file.read_text())
    tasks = {row["id"]: row for row in frozen["tasks"]}
    campaign_path = pilot / "campaign.json"
    expected_tasks = len(frozen["tasks"])
    task_hash, candidate_hash = digest(tasks_file), digest(candidates_file)
    if campaign_path.exists():
        campaign = json.loads(campaign_path.read_text())
        source = campaign["source"]
        expected_tasks = campaign["all_tasks"]
        implementation = source["files"]["cfts/agent_pilot.py"]
    else:
        source = json.loads((pilot / "preparation.json").read_text())
        amendment = pilot / "protocol_amendment.json"
        if amendment.exists():
            amended_source = json.loads(amendment.read_text())
            if amended_source["previous_tasks_sha256"] != source["tasks_sha256"]:
                raise ValueError("Amendment does not match the preparation receipt")
            source = amended_source
        implementation = source["implementation_sha256"]
    if task_hash != source["tasks_sha256"]:
        raise ValueError("Task manifest differs from frozen pilot provenance")
    conditions = {(m, k): {} for m in ("oracle", "semantic", "hybrid") for k in (3, 5, 10, 20)}
    for path in sorted((pilot / "records").glob("*.judged.json")):
        shard = json.loads(path.read_text())
        if (shard["tasks_sha256"] != task_hash or shard["candidates_sha256"] != candidate_hash
                or shard["source_sha256"] != implementation):
            raise ValueError(f"Shard provenance differs: {path}")
        for row in shard["records"]:
            condition = (row["method"], row["k"])
            if condition not in conditions or row["id"] not in tasks or row["id"] in conditions[condition]:
                raise ValueError(f"Unknown or duplicate episode: {path}: {row['id']}")
            if (row["tasks_sha256"] != task_hash or row["candidates_sha256"] != candidate_hash
                    or row["fac_success"] not in (0, 1)):
                raise ValueError(f"Invalid episode provenance/FAC result: {row['id']}")
            conditions[condition][row["id"]] = row
    if (not tasks or len(tasks) != len(frozen["tasks"]) or len(tasks) != expected_tasks
            or any(set(rows) != set(tasks) for rows in conditions.values())):
        raise ValueError("Analysis requires every frozen task in all 12 conditions; no partial denominators")
    identities = sorted({item for q in tasks.values() for item in q["relevant"]} |
                        {item for rows in conditions.values() for r in rows.values() for item in r["candidates"]})
    index = {name: i for i, name in enumerate(identities)}
    episodes, by_condition = [], {}
    for (method, k), records in conditions.items():
        rows = []
        for qid in sorted(tasks):
            record, task = records[qid], tasks[qid]
            ranking = record["candidates"]
            if len(ranking) != len(set(ranking)) or (method != "oracle" and len(ranking) != k):
                raise ValueError(f"Invalid supplied candidate set: {method}@{k}:{qid}")
            gold = {index[value] for value in task["relevant"]}
            quality = dict(zip(METRIC_NAMES, retrieval_metrics(np.array([index[v] for v in ranking]), gold)))
            row = {"id": qid, "method": method, "k": k, "known_solvable": task["known_solvable"],
                   "fac_success": record["fac_success"], "calls": record["calls"],
                   "status": record["status"], "actual_tool_count": len(ranking),
                   "oracle_over_k": method == "oracle" and len(gold) > k,
                   "supplied_recall": len(set(ranking) & set(task["relevant"])) / len(gold),
                   **{name: float(quality[f"{name}@{k}"]) for name in ("Recall", "NDCG", "FullCoverage")}}
            rows.append(row)
        by_condition[f"{method}@{k}"] = rows
        episodes.extend(rows)
    summaries = {}
    for condition, rows in by_condition.items():
        success = np.array([r["fac_success"] for r in rows], dtype=np.float64)
        summaries[condition] = {
            "tasks": len(rows), "fac_success": float(success.mean()),
            "retrieval_means": {m: float(np.mean([r[m] for r in rows])) for m in ("Recall", "NDCG", "FullCoverage")},
            "spearman_with_fac": {m: correlation(np.array([r[m] for r in rows]), success)
                                  for m in ("Recall", "NDCG", "FullCoverage")},
            "context_limit_tasks": sum(r["status"].startswith("context_limit:") for r in rows),
            "oracle_over_k": sum(r["oracle_over_k"] for r in rows),
        }
    retrieval_conditions = [f"{m}@{k}" for m in ("semantic", "hybrid") for k in (3, 5, 10, 20)]
    success = np.array([[r["fac_success"] for r in by_condition[c]] for c in retrieval_conditions]).T
    rng = np.random.default_rng(42)
    resamples = rng.integers(0, len(tasks), size=(bootstrap, len(tasks)))
    pooled = {}
    for metric in ("Recall", "NDCG", "FullCoverage"):
        values = np.array([[r[metric] for r in by_condition[c]] for c in retrieval_conditions]).T
        samples = [correlation(values[selected].ravel(), success[selected].ravel()) for selected in resamples]
        defined = [v for v in samples if v is not None]
        pooled[metric] = {"spearman": correlation(values.ravel(), success.ravel()),
                          "ci95_task_bootstrap": np.quantile(defined, [.025, .975]).tolist() if defined else None,
                          "defined_bootstrap_samples": len(defined)}
    report = {"pilot_complete": True, "tasks": len(tasks), "episodes": len(episodes),
              "tasks_sha256": task_hash, "candidates_sha256": candidate_hash,
              "generation_source_sha256": implementation, "analysis_source_sha256": digest(Path(__file__)),
              "conditions": summaries, "pooled_non_oracle": pooled,
              "bootstrap": {"replicates": bootstrap, "unit": "task",
                            "conditions_per_task": len(retrieval_conditions), "seed": 42}}
    _atomic_jsonl(output / "episodes.jsonl", episodes)
    _atomic_json(output / "analysis.json", report)
    print(json.dumps({"pilot_complete": True, "tasks": len(tasks), "episodes": len(episodes)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("output/tool_selection/reproduction/agent_pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Require positive bootstrap count and empty output directory")
    analyze(args.pilot, args.output, args.bootstrap)


if __name__ == "__main__":
    main()

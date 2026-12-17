"""Aggregate all 12 (encoder x api_format x source) cells of Experiment 1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.exp1_shared import EXP1_ROOT

from experiments.tool_selection.core.data_io import API_FORMATS

ENCODERS = ("bge-small", "bge-base")
SOURCES = ("ToolLens", "ToolBench-G3")
TARGETS = {
    "ToolLens": [
        ("in_domain", "ToolLens", Path("in_domain/test")),
        ("transfer", "ToolBench-G1", Path("transfer/ToolBench/G1")),
        ("transfer", "ToolBench-G2", Path("transfer/ToolBench/G2")),
        ("transfer", "ToolBench-G3", Path("transfer/ToolBench/G3")),
    ],
    "ToolBench-G3": [
        ("in_domain", "ToolBench-G3", Path("in_domain/test")),
        ("transfer", "ToolBench-G1", Path("transfer/ToolBench/G1")),
        ("transfer", "ToolBench-G2", Path("transfer/ToolBench/G2")),
        ("transfer", "ToolLens", Path("transfer/ToolLens/test")),
    ],
}


def aggregate_experiment1(output_root: Path, reference_cf_run: Path | None = None) -> dict:
    val_frames = []
    test_frames = []
    tt_mode_frames = []
    vs_base_frames = []
    missing = []

    for encoder in ENCODERS:
        for api_format in API_FORMATS:
            for source in SOURCES:
                cell = output_root / encoder / api_format / source
                summary_file = cell / "cell_summary.json"
                if not summary_file.is_file():
                    missing.append(f"{encoder}/{api_format}/{source}")
                    continue

                v_df = pd.read_csv(cell / "validation" / "best.csv")
                v_df.insert(0, "source", source)
                v_df.insert(0, "api_format", api_format)
                v_df.insert(0, "encoder", encoder)
                val_frames.append(v_df)

                m_df = pd.read_csv(cell / "two_tower_modes.csv")
                m_df.insert(0, "source", source)
                m_df.insert(0, "api_format", api_format)
                m_df.insert(0, "encoder", encoder)
                tt_mode_frames.append(m_df)

                for eval_kind, target_name, rel_path in TARGETS[source]:
                    t_dir = cell / rel_path
                    t_df = pd.read_csv(t_dir / "best.csv")
                    t_df.insert(0, "target", target_name)
                    t_df.insert(0, "eval_kind", eval_kind)
                    t_df.insert(0, "source", source)
                    t_df.insert(0, "api_format", api_format)
                    t_df.insert(0, "encoder", encoder)
                    test_frames.append(t_df)

                    vb_path = t_dir / "paired_vs_base.csv"
                    if vb_path.is_file():
                        vb_df = pd.read_csv(vb_path)
                        vb_df.insert(0, "target", target_name)
                        vb_df.insert(0, "eval_kind", eval_kind)
                        vb_df.insert(0, "source", source)
                        vb_df.insert(0, "api_format", api_format)
                        vb_df.insert(0, "encoder", encoder)
                        vs_base_frames.append(vb_df)

    agg_dir = output_root / "aggregated"
    agg_dir.mkdir(parents=True, exist_ok=True)
    if val_frames:
        pd.concat(val_frames, ignore_index=True).to_csv(agg_dir / "summary_validation.csv", index=False)
    if tt_mode_frames:
        pd.concat(tt_mode_frames, ignore_index=True).to_csv(agg_dir / "summary_two_tower_modes.csv", index=False)
    if test_frames:
        all_test = pd.concat(test_frames, ignore_index=True)
        all_test.to_csv(agg_dir / "summary_all_test.csv", index=False)
        all_test[all_test["eval_kind"] == "in_domain"].to_csv(agg_dir / "summary_in_domain.csv", index=False)
        all_test[all_test["eval_kind"] == "transfer"].to_csv(agg_dir / "summary_transfer.csv", index=False)

        # Encoder size comparison (bge-base minus bge-small)
        key_cols = ["api_format", "source", "eval_kind", "target", "model"]
        metric_cols = ["Recall@10", "NDCG@10", "FullCoverage@10", "FullCoverage@20"]
        small_df = all_test[all_test["encoder"] == "bge-small"][[*key_cols, *metric_cols]]
        base_df = all_test[all_test["encoder"] == "bge-base"][[*key_cols, *metric_cols]]
        if not small_df.empty and not base_df.empty:
            merged = small_df.merge(base_df, on=key_cols, suffixes=("_small", "_base"))
            for col in metric_cols:
                merged[f"delta_{col}"] = merged[f"{col}_base"] - merged[f"{col}_small"]
            merged.to_csv(agg_dir / "summary_encoder_delta.csv", index=False)

        # Optional parity check of BGE-small against a reference run directory
        if reference_cf_run is not None and reference_cf_run.is_dir():
            parity_rows = []
            for api_format in API_FORMATS:
                for source in SOURCES:
                    ref_path = reference_cf_run / api_format / source / "in_domain" / "test" / "best.csv"
                    if not ref_path.is_file():
                        continue
                    ref_bge = pd.read_csv(ref_path)
                    ref_bge = ref_bge[ref_bge["model"] == "BGE"]
                    cur_bge = all_test[
                        (all_test["encoder"] == "bge-small")
                        & (all_test["api_format"] == api_format)
                        & (all_test["source"] == source)
                        & (all_test["eval_kind"] == "in_domain")
                        & (all_test["model"] == "BGE")
                    ]
                    if not ref_bge.empty and not cur_bge.empty:
                        r0, c0 = ref_bge.iloc[0], cur_bge.iloc[0]
                        parity_rows.append(
                            {
                                "api_format": api_format,
                                "source": source,
                                "ref_FC@10": float(r0["FullCoverage@10"]),
                                "cur_FC@10": float(c0["FullCoverage@10"]),
                                "diff_FC@10": float(c0["FullCoverage@10"] - r0["FullCoverage@10"]),
                                "ref_R@10": float(r0["Recall@10"]),
                                "cur_R@10": float(c0["Recall@10"]),
                                "diff_R@10": float(c0["Recall@10"] - r0["Recall@10"]),
                            }
                        )
            if parity_rows:
                pd.DataFrame(parity_rows).to_csv(agg_dir / "bge_small_parity_check.csv", index=False)

    if vs_base_frames:
        pd.concat(vs_base_frames, ignore_index=True).to_csv(agg_dir / "summary_paired_vs_base.csv", index=False)

    status = {
        "completed_cells": 12 - len(missing),
        "total_cells": 12,
        "missing_cells": missing,
        "output_dir": str(agg_dir),
    }
    (agg_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2), flush=True)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=EXP1_ROOT / "fix")
    parser.add_argument("--reference-cf-run", type=Path, default=None)
    args = parser.parse_args()
    aggregate_experiment1(args.output_root, args.reference_cf_run)


if __name__ == "__main__":
    main()

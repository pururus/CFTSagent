"""Build the report figures from the archived retrieval and pilot results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


METRIC = "FullCoverage@10"
METHODS = (
    ("bge", "BGE", "#555555"),
    ("knn_cf", "Query-KNN CF", "#0072B2"),
    ("hybrid", "BGE + CF", "#D55E00"),
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def result_row(rows, *, run, fraction, method, slice_name="overall", group=None):
    matches = [
        row for row in rows
        if row["run"] == run and row["history_fraction"] == fraction
        and row["method"] == method and row["slice"] == slice_name and row["group"] == group
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one row for {run}/{fraction}/{method}/{slice_name}/{group}, "
            f"found {len(matches)}"
        )
    return matches[0]


def percent_axis(ax, label, limit):
    ax.set(ylabel=label, ylim=(0, limit), axisbelow=True)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", alpha=0.25)


def save(fig, output):
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_history(rows, output):
    fractions = (0.01, 0.05, 0.20, 1.0)
    panels = (("toolbench-calibrated", "A — ToolBench"), ("toollens-calibrated", "B — ToolLens"))
    styles = (
        {"linestyle": "--"},
        {"marker": "o", "markerfacecolor": "none", "markersize": 9},
        {"marker": "D", "markersize": 4},
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    fig.suptitle("Полное покрытие при разном объёме истории")
    for ax, (run, title) in zip(axes, panels):
        ax.set(title=title, xlabel="Доля обучающей истории", xscale="log")
        ax.set_xticks(fractions, [f"{fraction:.0%}" for fraction in fractions])
        ax.tick_params(axis="x", which="minor", bottom=False)
        percent_axis(ax, METRIC if ax is axes[0] else "", 1)
        for (method, label, color), style in zip(METHODS, styles):
            means = [
                result_row(rows, run=run, fraction=fraction, method=method)["metrics"][METRIC]["mean"]
                for fraction in fractions
            ]
            ax.plot(fractions, means, color=color, label=label, **style)
    axes[0].legend(loc="upper left")
    save(fig, output)


def plot_toolret(rows, output):
    groups = (("all_warm", "Все тёплые"), ("all_cold", "Все холодные"), ("mixed", "Смешанные"))
    run = "evaluate-toolret-smoothing"
    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    ax.set_title("D — ToolRet: история размеченных API запроса")
    percent_axis(ax, METRIC, 1)
    positions = range(len(groups))
    width = 0.23
    for index, (method, label, color) in enumerate(METHODS):
        selected = [
            result_row(rows, run=run, fraction=1.0, method=method, slice_name="query_warmth", group=group)
            for group, _ in groups
        ]
        if method == "bge":
            ax.set_xticks(positions, [
                f"{name}\n(n={row['queries']})" for (_, name), row in zip(groups, selected)
            ])
        metrics = [row["metrics"][METRIC] for row in selected]
        means = [metric["mean"] for metric in metrics]
        errors = [
            [metric["mean"] - metric["ci95"][0] for metric in metrics],
            [metric["ci95"][1] - metric["mean"] for metric in metrics],
        ]
        ax.bar([pos + (index - 1) * width for pos in positions], means, width,
               color=color, label=label, yerr=errors, capsize=3)
    ax.set_xlabel("Интервалы: 95%-е бутстреп-ДИ")
    ax.legend(loc="upper right")
    save(fig, output)


def plot_agent(pilot, output):
    conditions = pilot["conditions"]
    sizes = (3, 5, 10, 20)
    tasks = pilot["tasks"]
    methods = (("oracle", "Oracle", "#0072B2"), ("semantic", "Semantic", "#555555"),
               ("hybrid", "Hybrid", "#D55E00"))
    if not pilot["pilot_complete"] or any(
        conditions[f"{method}@{k}"]["episodes"] != tasks for method, _, _ in methods for k in sizes
    ):
        raise ValueError("The final pilot plot requires all tasks in every condition")
    fig, (ax, note) = plt.subplots(2, 1, figsize=(8, 4.6), height_ratios=(9, 1), layout="constrained")
    fig.suptitle(f"Пилот агента: {tasks} задач в каждом условии")
    upper = min(1.0, max(row["ci95"][1] for row in conditions.values()) + 0.08)
    percent_axis(ax, "Успешные эпизоды (FAC)", upper)
    ax.set(xticks=range(len(sizes)), xticklabels=sizes, xlabel="Размер списка инструментов K")
    width = 0.24
    for index, (method, label, color) in enumerate(methods):
        rows = [conditions[f"{method}@{k}"] for k in sizes]
        rates = [row["fac_success_rate"] for row in rows]
        errors = [[max(0, rate - row["ci95"][0]) for rate, row in zip(rates, rows)],
                  [max(0, row["ci95"][1] - rate) for rate, row in zip(rates, rows)]]
        bars = ax.bar([i + (index - 1) * width for i in range(len(sizes))], rates,
                      width, color=color, label=label, yerr=errors, capsize=3)
        ax.bar_label(bars, [f"{rate:.0%}" for rate in rates], padding=3, fontsize=9)
    ax.legend(loc="upper left")
    note.axis("off")
    note.text(0.5, 0.5,
              "Интервалы: 95% по задачам. Oracle получает все размеченные API, даже если их больше K.",
              ha="center", va="center", fontsize=9)
    save(fig, output)


def write_metrics_csv(rows, output):
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "encoder", "seed", "history_fraction",
                         "history_queries", "method", "queries", "metric", "mean",
                         "ci95_low", "ci95_high"))
        for row in rows:
            if row["slice"] != "overall":
                continue
            for name, metric in sorted(row["metrics"].items()):
                lo, hi = metric.get("ci95", (None, None))
                writer.writerow((row["run"], row["encoder"], row["seed"],
                                 row["history_fraction"], row["history_queries"],
                                 row["method"], row["queries"], name, metric["mean"], lo, hi))


def main():
    units = ("combinations", "history_size", "encoder_size", "cooccurrence",
             "two_tower", "transfer", "toolret", "agent_pilot")
    charts = {
        "history_size": (plot_history, "history.png"),
        "toolret": (plot_toolret, "toolret.png"),
        "agent_pilot": (plot_agent, "agent.png"),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("output/tool_selection"),
                        help="root containing each experiment's results.json")
    parser.add_argument("--output", type=Path, help="write comparisons to OUTPUT/EXPERIMENT/comparison")
    parser.add_argument("--experiment", choices=units, action="append",
                        help="rebuild only the selected experiments (repeatable; default: all)")
    args = parser.parse_args()
    for unit in args.experiment or units:
        rows = read_json(args.results / unit / "results.json")
        directory = (args.output or args.results) / unit / "comparison"
        directory.mkdir(parents=True, exist_ok=True)
        if unit in charts:
            plot, filename = charts[unit]
            plot(rows, directory / filename)
        if unit != "agent_pilot":
            write_metrics_csv(rows, directory / "metrics.csv")


if __name__ == "__main__":
    main()

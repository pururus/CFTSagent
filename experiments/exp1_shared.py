"""Общие таблицы и графики завершённых этапов первого эксперимента."""

from pathlib import Path

import pandas as pd

from experiments.evaluation import CUTOFFS, METRICS
from experiments.search_plots import save_best_plot

EXP1_ROOT = Path(__file__).resolve().parents[1] / "output" / "exp1_res"


def publish_best(component, fmt, source, target, split, best):
    """Обновить одну серию и собрать сравнение из опубликованных таблиц."""
    source = source.replace(" ", "-")
    target = target.replace(" ", "-")
    directory = EXP1_ROOT / "plots" / target / split / fmt / source
    series = directory / "series"
    series.mkdir(parents=True, exist_ok=True)
    metrics = [f"{metric}@{k}" for metric in METRICS for k in CUTOFFS]
    columns = ["model", "fit_config", "inference_config", *metrics]
    frame = best[columns].copy()
    if frame.empty or frame[metrics].isna().any().any():
        raise ValueError(f"Неполные метрики {component} для {directory}")
    frame["model"] = component + " · " + frame["model"]
    frame.to_csv(series / f"{component}.csv", index=False)
    combined = pd.concat(
        [pd.read_csv(path, keep_default_na=False) for path in sorted(series.glob("*.csv"))],
        ignore_index=True,
    )
    # Расширенная сетка уже включает исходные варианты Projected BGE.
    # Обе серии QSA используют один и тот же контроль Popularity.
    for original, preferred in (
        ("cf · Projected BGE", "cold_start · Projected BGE"),
        ("qsa-search · Popularity", "qsa-default · Popularity"),
    ):
        if combined["model"].eq(preferred).any():
            combined = combined.loc[combined["model"].ne(original)]
    combined.to_csv(directory / "best.csv", index=False)
    save_best_plot(combined, directory / "best.png", context=f"{target} {split} · {fmt}",
                   validation_source=f"{source} validation")

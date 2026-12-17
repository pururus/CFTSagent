# Tool Selection Experiments (Experiments 1–6)

Self-contained implementation of Experiments 1–6 for Direct Query-kNN CF, Two-Tower (`MSE`, `BPR/random`, `BPR/semantic`), hybrid retrieval, and `+ Cooc` reranking ablations on `ToolLens` and `ToolBench` (`G1`, `G2`, `G3`).

## Package Structure

### Core utilities (`core/`)
- `core/data_io.py`: Loader for prepared datasets, API formats (`full`, `4_fields`, `4_fields_with_schema`), splits, and transfer mappings.
- `core/embed_cache.py`: BGE (`bge-small-en-v1.5`, `bge-base-en-v1.5`) embedding computation and disk caching.
- `core/two_tower.py`: Two-Tower neural retrieval model (`MSE`, `BPR/random`, `BPR/semantic`).
- `core/corpus.py`, `core/splits.py`, `core/toolbench_mirror.py`: Canonical API identities, corpus preparation, and `MirrorAPI-Cache` loading helpers.

### Experiments
- `exp1_retrieval.py`, `exp1_aggregate.py`: **Experiment 1** — in-domain and cross-dataset retrieval (`ToolLens`, `ToolBench-G3`), validation tuning, paired bootstrap CIs, and cross-cell aggregation.
- `exp2_agent_pilot.py`, `exp2_runtime.py`, `exp2_attention.py`: **Experiment 2** — end-to-end LLM-agent pilot (`Qwen3-4B-Instruct-2507` + `MirrorAPI-Cache` + `Evaluator`) over 100 held-out `ToolBench G3 [test]` tasks across 4 methods × 4 budgets (`K = 3, 5, 10, 20`).
- `exp3_history_size.py`: **Experiment 3** — nested history-size learning curve (`1%, 5%, 20%, 100%`).
- `exp4_seen_unseen.py`: **Experiment 4** — seen vs unseen combination analysis with 1-to-1 frequency matching.
- `exp5_relevant_count.py`: **Experiment 5** — stratification by exact number of relevant APIs per query.
- `exp6_cmatch_transfer.py`, `exp6_cmatch_prepare.py`: **Experiment 6** — C-match transfer (`ToolBench G1+G2+G3 → ToolLens test`, 464 matched APIs).

## Output Directories
- `output/exp1_res/fix/`: Experiment 1 tables (`best.csv`, `trials.csv`, `paired_intervals.csv`, `paired_vs_base.csv`, `two_tower_modes.csv`, `coverage.csv`, `split_ids.csv`, `candidate_ids.csv`, `api_mapping.csv`, `aggregated/*.csv`).
- `output/exp2_agent_pilot/`: Experiment 2 agent pilot tables (`summary_table.csv`, `paired_differences.csv`, `summary.json`, `tasks.json`, `candidates.json`, `endpoints.json`, `records/*.judged.json`).
- `output/exp3_history_size/`: Experiment 3 history-size curves and coverage tables.
- `output/exp4_seen_unseen/`: Experiment 4 validation caliper selection, frequency balance, matched pairs, and paired gain CIs.
- `output/exp5_relevant_count/`: Experiment 5 stratified metrics and paired CIs by exact `n_relevant`.
- `output/exp6_cmatch/`: Experiment 6 C-match transfer tables and paired intervals.


# Дополнительные эксперименты из предложения

[Предложение](../../pdf/proposal.pdf) · [Отчёт](../../pdf/experiments.pdf) · [Параметры и контрольные суммы прогонов](../../output/tool_selection/run-configs.json)

| Эксперимент | Вопрос | Результаты |
| --- | --- | --- |
| [Новые комбинации известных API (A-comb)](combinations/README.md) | Обобщается ли история на новые сочетания известных API? | [`combinations/`](../../output/tool_selection/combinations/) |
| [Объём истории (A/B)](history_size/README.md) | Сколько истории нужно CF и сохраняется ли эффект при равном числе запросов? | [`history_size/`](../../output/tool_selection/history_size/) |
| [Размер энкодера (BGE-small / BGE-base)](encoder_size/README.md) | Меняет ли BGE-base добавочную ценность CF? | [`encoder_size/`](../../output/tool_selection/encoder_size/) |
| [Переранжирование по совместной встречаемости API](cooccurrence/README.md) | Помогает ли совместная встречаемость и штраф за похожие API? | [`cooccurrence/`](../../output/tool_selection/cooccurrence/) |
| [Обучаемый контроль Two-Tower](two_tower/README.md) | Остаётся ли польза CF после обучения семантического контрольного метода? | [`two_tower/`](../../output/tool_selection/two_tower/) |
| [Перенос ToolBench → ToolLens (C)](transfer/README.md) | Переносится ли история синтетических запросов ToolBench на ToolLens? | [`transfer/`](../../output/tool_selection/transfer/) |
| [ToolRet: API с историей и без неё (D)](toolret/README.md) | Для каких запросов на разнородном каталоге помогает история? | [`toolret/`](../../output/tool_selection/toolret/) |
| [Пилот агента (H4)](agent_pilot/README.md) | Улучшает ли подбор API успешность фиксированного агента? | [`agent_pilot/`](../../output/tool_selection/agent_pilot/) |

В исходном `main` уже есть [базовые сравнения ToolLens/ToolBench](../toollens_toolbench.ipynb), [подбор гиперпараметров](../hyperparameter_search.ipynb) и [тесты по G1–G3](../toolbench_best_configs.ipynb). Здесь не дублируются Popularity, BM25 или перенос ToolLens → ToolBench. Semantic и Hybrid нужны как контроль; строки хранятся один раз, между экспериментами на них ссылаются по `run`. Формулы метрик общие с `experiments/evaluation.py`.

## Подготовка входов

Команды выполняются из корня репозитория. Установите зависимости в отдельное окружение; для небольших проверок можно установить `DEVICE=cpu`. Пилот и полные прогоны запускайте на машине с достаточными GPU и диском.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/tool_selection/requirements.txt
source experiments/tool_selection/common.sh
```

Подготовьте **только нужные** наборы. Для ToolBench используется полное зеркало Adorg, для ToolLens — каталог и запросы из репозитория плюс размеченные пары фиксированной версии COLT. ToolRet загружается отдельно; подготовленные A/B нужны ему только для аудита пересечений.

```bash
# ToolBench
cfts fetch --root "$D"
cfts data --root "$D" --dataset toolbench --seed 42

# ToolLens
mkdir -p "$D/raw/toollens"
cp data/ToolLens/raw/{corpus,queries}.jsonl "$D/raw/toollens/"
cfts data --root "$D" --dataset toollens --seed 42

# ToolRet (после подготовки обоих наборов выше)
cfts toolret.prepare fetch --root "$D"
cfts toolret.prepare prepare --root "$D" --seed 42
```

Каждый `run.sh` пишет в свой каталог под `output/tool_selection/reproduction/`. Векторы закэшированы общими для всех протоколов. Чтобы не перезаписывать прогон, задайте другой корень, например `R=output/tool_selection/reproduction/repeat bash experiments/tool_selection/transfer/run.sh`. Переранжирование запускается только для `cooccurrence` (или при явном `--cooccurrence` в общем оценщике).

## Опубликованные результаты

`output/tool_selection/<эксперимент>/results.json` содержит исходные числа. CSV под `comparison/` содержит только общие оценки; JSON поиска также включает все срезы. Для пилота JSON содержит сводку, а поэпизодные записи отделены в `episodes.jsonl`. Веса, кэши и ответы агента не публикуются.

```bash
python -m experiments.tool_selection.plot_results
# Или только выбранный эксперимент:
python -m experiments.tool_selection.plot_results --experiment agent_pilot
latexmk -xelatex -cd pdf/experiments.tex
```

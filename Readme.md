# Collaborative filtering for tool selection in LLM agents

Проект сравнивает поиск по тексту и коллаборативную фильтрацию при выборе API для LLM-агента. Для каждого запроса ранжируем полный каталог API. Оцениваем Recall, NDCG и FullCoverage при K = 3, 5, 10 и 20, затем проверяем успешность агента с разными наборами инструментов.

## Состав команды

- Полонский Святослав @pururus
- Звездин Илья @MrZVIL
- Туревич Артем @tiom4eg

## Структура проекта

- [`rankers/`](rankers/) содержит общий интерфейс ранжировщиков, бейзлайны Popularity, BM25 и BGE, а также модели коллаборативной фильтрации и код для их обучения.
- [ToolLens](data/ToolLens/process_data.ipynb) и [ToolBench](data/ToolBench/process_data.ipynb) содержат ноутбуки подготовки данных. При запуске они скачивают исходные файлы в локальную папку `raw/` и создают таблицы в `processed/`. Для ToolBench таблицы соответствия идентификаторов каждой группы сохраняются в `id_maps/`.
- В `processed/` каждого датасета (`processed/G1/`, `processed/G2/` и `processed/G3/` для ToolBench) хранятся `apis.parquet` с каталогом API, `requests.parquet` с запросами и `interactions.parquet` со связями между запросами и API. Схема таблиц описана в [DATA_FORMAT.md](DATA_FORMAT.md).
- [`experiments/`](experiments/) содержит объединённый ноутбук и вспомогательные модули для загрузки данных, обучения, оценки и экспорта результатов.
- [`pdf/`](pdf/) содержит описание проекта и слайды презентации.

## Воспроизведение экспериментов

Команды ниже выполняйте в Bash из корня полной копии `main` с историей Git. Ноутбуки открывайте в JupyterLab с ядром текущего окружения. Для каждого используйте **Restart Kernel and Run All Cells**, если рядом не указано изменение параметров. Для полных запусков рекомендуется Linux с CUDA. Нужен доступ к Hugging Face и GitHub. Загрузка моделей и расчёты могут занять значительное время.

### 1. Окружение

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt accelerate==1.1.1
```

### 2. Подготовка обоих датасетов

1. Установите зависимости по инструкции выше. Из корня репозитория запустите `jupyter lab`.
2. В JupyterLab откройте [ноутбук ToolLens](data/ToolLens/process_data.ipynb) или [ноутбук ToolBench](data/ToolBench/process_data.ipynb). Для подготовки обоих датасетов запустите каждый ноутбук. Рабочая директория ядра должна совпадать с папкой открытого ноутбука.
3. Выберите **Run → Run All Cells**. Первая ячейка с кодом создаёт необходимые каталоги и загружает недостающие файлы в `raw/`. Для загрузки только исходных данных достаточно выполнить эту ячейку. Повторный запуск использует уже скачанные файлы. Если связь оборвалась, запустите ячейку ещё раз.
4. Остальные ячейки строят таблицы `apis.parquet`, `requests.parquet` и `interactions.parquet`. Обычные пути для экспериментов — `data/ToolLens/processed/` и `data/ToolBench/processed/G1/`, `G2/`, `G3/`. Внутри каждого `processed/` также появятся версии `full/`, `4_fields/` и `4_fields_with_schema/`. Например, каталог G2 с четырьмя полями и схемой ответа находится в `data/ToolBench/processed/4_fields_with_schema/G2/`.

Для ToolLens используются три файла из [COLT](https://github.com/quchangle1/COLT/tree/bbec292c38cabe3fbae098f50cc31b2e9f7e8fca/datasets/ToolLens). Для ToolBench скачиваются пять файлов [G1](https://huggingface.co/datasets/Adorg/ToolBench/tree/0c25df5e6937aae854c2cc1bb203297600afce8b/retrieval/G1) и по три файла для [G2](https://huggingface.co/datasets/Tool-COLT/ToolBenchG2/tree/8f5e03f6e345bc5c9372060a92e7490d6cdf6d34) и [G3](https://huggingface.co/datasets/Tool-COLT/ToolBenchG3/tree/c408d83703150aec216903c0c2e83c5ebfcbe4e7). При пустой папке `raw/` загрузка ToolBench занимает около 493 МиБ.

### 3. Оба энкодера BGE

- **BGE.** Ноутбук читает локальные файлы энкодера из `models/bge-small-en-v1.5/`. Если каталог ещё не подготовлен, скачайте файлы фиксированной ревизии. [BAAI/bge-small-en-v1.5 на Hugging Face](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)

```bash
hf download BAAI/bge-small-en-v1.5 \
  --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --include '*.json' 'model.safetensors' 'vocab.txt' \
  --local-dir models/bge-small-en-v1.5
```

Для Two-Tower и сравнения размеров энкодера дополнительно загрузите BGE-base. Проверьте, что в обоих каталогах есть `model.safetensors`, `tokenizer.json` и `1_Pooling/config.json`.

```bash
hf download BAAI/bge-base-en-v1.5 \
  --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a \
  --include '*.json' 'model.safetensors' 'vocab.txt' \
  --local-dir models/bge-base-en-v1.5
```

### 4. Эксперимент 1 — ранжирование и перенос

Запускайте четыре части последовательно в любом порядке. Следующий порядок позволяет один раз построить базовый архив CF.

1. [CF и бейзлайны](experiments/cf_experiments.ipynb) с `RESUME_RUN = None`. Сохраните путь к запуску с `summary.csv` в `output/exp1_res/cf/`.
2. [QSA](experiments/qsa_incremental_six.ipynb) с `INCLUDE_BASE = False` и `DOWNLOAD_BASE = False`. Обе серии используют подготовленные validation и test без исключения запросов по сходству с train.
3. [Cold start](experiments/cf_incremental_six.ipynb) с `ARCHIVE_OVERRIDE = None`. При отсутствии совместимого архива ноутбук сам запускает CF. Для явного выбора задайте `ARCHIVE_OVERRIDE` равным пути из п. 1. В сетке 124 дополнительные конфигурации, включая 24 LightFM. Ноутбук `cf_incremental.ipynb` предназначен для отдельного сравнения на ToolLens и для полного запуска не требуется.
4. Для Direct Query-kNN CF, Two-Tower, гибридов и переранжирования по совместной встречаемости выполните блок ниже. Сначала строятся эмбеддинги каждого энкодера, затем 12 сочетаний энкодера, формата и источника обучения. При отсутствии CUDA задайте `DEVICE=cpu` перед блоком.

```bash
set -e
DEVICE=${DEVICE:-cuda}
OUT=output/exp1_res
for enc in bge-small bge-base; do
  python -m experiments.tool_selection.core.embed_cache \
    --weights "models/$enc-en-v1.5" --encoder-name "$enc" \
    --output-dir "$OUT/embeddings/$enc" --device "$DEVICE"
  for fmt in full 4_fields 4_fields_with_schema; do
    for src in ToolLens ToolBench-G3; do
      python -m experiments.tool_selection.exp1_retrieval \
        --embeddings-dir "$OUT/embeddings/$enc" --encoder-name "$enc" \
        --api-format "$fmt" --source "$src" --device "$DEVICE"
    done
  done
done
python -m experiments.tool_selection.exp1_aggregate
```

Все части используют три формата описаний и два источника обучения. Для каждого источника выбор фиксируется на его validation и проверяется на ToolLens и ToolBench G1–G3. Основные seed равны 67 для обучения и 68 для бутстрапа.

| Путь под `output/exp1_res/` | Содержимое |
| --- | --- |
| `cf/<run>/`, `qsa/<run>/`, `cold_start/<run>/` | Отдельные запуски ноутбуков |
| `fix/<encoder>/<format>/<source>/` | Таблицы, предсказания и состояния четвёртой части. Повторный запуск обновляет то же сочетание |
| `fix/aggregated/` | Сводки четвёртой части после `exp1_aggregate` |
| `plots/<target>/<validation или test>/<format>/<source>/` | Общие `best.csv` и `best.png` с тремя метриками. После каждого завершённого этапа обновляется серия соответствующей части |
| `full/`, `4_fields/`, `4_fields_with_schema/`, `aggregated/`, `_sources/` | [Архив сдачи](output/exp1_res/README.md), отдельно от новых запусков |

Например, для переноса с G3 на ToolLens откройте `plots/ToolLens/test/full/ToolBench-G3/best.png`. После полного запуска будет 30 общих графиков (6 validation и 24 test). Кэш ноутбуков находится в `output/embedding_cache/`. При сравнении разных версий данных используйте отдельные копии проекта, поскольку серии группируются по названиям сплитов и форматов.

### 5. Дополнительные входы для экспериментов 2 и 6

В том же терминале подготовьте полное зеркало ToolBench и ToolLens с исходными парами COLT. Эти файлы нужны для схем инструментов и сопоставления каталогов.

```bash
source experiments/tool_selection/common.sh
cfts fetch --root "$D"
mkdir -p "$D/raw/toollens"
cp data/ToolLens/raw/{corpus,queries}.jsonl "$D/raw/toollens/"
cfts data --root "$D" --dataset toolbench --seed 42
cfts data --root "$D" --dataset toollens --seed 42
```

### 6. Эксперимент 2 — агент на 100 запросах G3

Команда `stage` загружает Qwen3-4B-Instruct-2507, MirrorAPI-Cache, Evaluator и файлы StableToolBench. Требуется GPU для пилота. Используйте новый каталог вывода, чтобы не подхватить старые задания. После обязательной проверки выполняются четыре метода при четырёх K, по одному шарду на сочетание.

```bash
RAW="$D/raw/stabletoolbench"
PILOT=output/reproduction/exp2_agent_pilot
cfts exp2_runtime stage --raw "$RAW" --model-root "$RAW/models"
cfts exp2_agent_pilot prepare_bind --repo-root . --prepared-tb "$P/toolbench" \
  --raw "$RAW" --exp1-pred-dir "$OUT/fix/bge-base/full/ToolBench-G3/in_domain/test" \
  --output "$PILOT" --count 100
pilot_args=(--raw "$RAW" --model-root "$RAW/models" --output "$PILOT" --shards 1)
cfts exp2_agent_pilot run_shard "${pilot_args[@]}" --smoke
for idx in {0..15}; do
  cfts exp2_agent_pilot run_shard "${pilot_args[@]}" --array-idx "$idx"
done
cfts exp2_agent_pilot summarize --output "$PILOT"
```

### 7. Эксперименты 3–6

В том же окружении и терминале выполните команды ниже. Эксперимент 3 использует эмбеддинги из шага 4, эксперименты 4 и 5 читают сохранённые предсказания `fix`. Эксперимент 6 формирует сопоставленный каталог C-match при первом запуске.

```bash
DEST=output/reproduction
for enc in bge-small bge-base; do
  for src in ToolLens ToolBench-G3; do
    cfts exp3_history_size --embeddings-dir "$OUT/embeddings/$enc" \
      --encoder-name "$enc" --source "$src" --api-format full \
      --output-root "$DEST/exp3_history_size" --device "$DEVICE"
  done
done
cfts exp4_seen_unseen --exp1-root "$OUT/fix" --output-dir "$DEST/exp4_seen_unseen"
cfts exp5_relevant_count --exp1-root "$OUT/fix" --output-dir "$DEST/exp5_relevant_count"
for enc in bge-small bge-base; do
  cfts exp6_cmatch_transfer --source-prepared "$P/toolbench" --target-prepared "$P/toollens" \
    --cmatch-data-dir "$DEST/cmatch" --weights "models/$enc-en-v1.5" \
    --encoder-name "$enc" --output-root "$DEST/exp6_cmatch" --device "$DEVICE"
done
```

### 8. Эксперименты 3–5 для остальных моделей

1. Выполните [history_size](experiments/history_size.ipynb), [api_combinations](experiments/api_combinations.ipynb) и [relevant_api_count](experiments/relevant_api_count.ipynb). Для воспроизведения опубликованного выбора оставьте `CF_RUN` на архиве `output/cf_experiments/20261202T214754Z_25d58862`. Чтобы использовать свой выбор, укажите в каждом ноутбуке каталог запуска CF из шага 4. Оставьте `SAVED_OUTPUT = None` там, где есть этот параметр.
2. Для добавления cold start и QSA откройте [combined_v2](experiments/combined_v2.ipynb). В первой ячейке кода установите `RUN = True`, оставьте `REBUILD = False` и выполните все ячейки. По умолчанию ноутбук только показывает сохранённые графики. Для пересчёта отчёта из готовых выдач задайте `RUN = False`, `REBUILD = True` и нужный `run_id`.
3. [combined_v2.py](experiments/combined_v2.py) берёт исходные `HISTORY`, `PAIRS`, `COUNTS` из опубликованных запусков и состояния из коммита `12dfcfcd` через `git show`. Для своих таблиц измените три пути в модуле до старта ядра. Состояния останутся архивными. При несовпадении хэшей подготовленных таблиц проверьте версии зависимостей и входов. Особенность восстановления FM на ToolLens описана в ноутбуке.

Сравнения сохраняются в `output/history_size/`, `output/api_combinations/` и `output/relevant_api_count/` под общим идентификатором запуска combined_v2.

### 9. Дополнительные сравнения и ранние бейзлайны

Для исходных сравнений выполните [toollens_toolbench](experiments/toollens_toolbench.ipynb), [hyperparameter_search](experiments/hyperparameter_search.ipynb) и [toolbench_best_configs](experiments/toolbench_best_configs.ipynb). В последнем задайте `TOOLLENS_RUN` равным каталогу завершённого поиска или оставьте опубликованный архив. У этих ноутбуков отдельные протоколы и каталоги вывода.

Для [дополнительных экспериментов из предложения](experiments/tool_selection/README.md) используйте отдельное окружение с собственными версиями PyTorch и Transformers. Нужны данные из шага 5. Последний скрипт запускает отдельный пилот G2/G3 на 1 200 эпизодах.

```bash
deactivate
python3.12 -m venv .venv-extra
source .venv-extra/bin/activate
python -m pip install -r experiments/tool_selection/requirements.txt
source experiments/tool_selection/common.sh
cfts toolret.prepare fetch --root "$D"
cfts toolret.prepare prepare --root "$D" --seed 42
for name in combinations history_size encoder_size cooccurrence two_tower transfer toolret agent_pilot; do
  bash "experiments/tool_selection/$name/run.sh"
done
```

Новые результаты этой серии находятся в `output/tool_selection/reproduction/`. [Архив результатов](output/tool_selection/) и [отчёт](pdf/experiments.pdf) доступны без запуска моделей.

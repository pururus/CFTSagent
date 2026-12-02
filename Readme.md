# Collaborative filtering for tool selection in LLM agents

## Цель проекта

В этом проекте мы исследуем, как можно использовать коллаборативную фильтрацию для улучшения качества ранжирования тулзов. В ходе работы мы планируем решить следущие задачи:

- Подготовить данные для работы. Построить матрицу request/tool
- Реализовать метрики и бенчмарк для оценивания
- Реализовать бейзлайн модели
- Реализовать CF-based модели
- Проверить корреляцию метриц ранжирования с успешностью

## Постановка задачи

В качестве пользователя в данной задаче выступает запрос пользователя на естественном языке, а в качестве айтемов - каталог инструментов, с их текстовыми описаниями $\mathcal{T}$. На выходе нужно получить отранжированный список из Top-K тулов, которые попробует применить агент. Использование CF в этой задаче может улучшить успешность выполнение задач.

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

### Установка зависимостей

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Как скачать и подготовить данные

1. Установите зависимости по инструкции выше. Из корня репозитория запустите `jupyter lab`.
2. В JupyterLab откройте [ноутбук ToolLens](data/ToolLens/process_data.ipynb) или [ноутбук ToolBench](data/ToolBench/process_data.ipynb). Для подготовки обоих датасетов запустите каждый ноутбук. Рабочая директория ядра должна совпадать с папкой открытого ноутбука.
3. Выберите **Run → Run All Cells**. Первая ячейка с кодом создаёт необходимые каталоги и загружает недостающие файлы в `raw/`. Для загрузки только исходных данных достаточно выполнить эту ячейку. Повторный запуск использует уже скачанные файлы. Если связь оборвалась, запустите ячейку ещё раз.
4. Остальные ячейки строят таблицы `apis.parquet`, `requests.parquet` и `interactions.parquet`. Обычные пути для экспериментов — `data/ToolLens/processed/` и `data/ToolBench/processed/G1/`, `G2/`, `G3/`. Внутри каждого `processed/` также появятся версии `full/`, `4_fields/` и `4_fields_with_schema/`. Например, каталог G2 с четырьмя полями и схемой ответа находится в `data/ToolBench/processed/4_fields_with_schema/G2/`.

Для ToolLens используются три файла из [COLT](https://github.com/quchangle1/COLT/tree/bbec292c38cabe3fbae098f50cc31b2e9f7e8fca/datasets/ToolLens). Для ToolBench скачиваются пять файлов [G1](https://huggingface.co/datasets/Adorg/ToolBench/tree/0c25df5e6937aae854c2cc1bb203297600afce8b/retrieval/G1) и по три файла для [G2](https://huggingface.co/datasets/Tool-COLT/ToolBenchG2/tree/8f5e03f6e345bc5c9372060a92e7490d6cdf6d34) и [G3](https://huggingface.co/datasets/Tool-COLT/ToolBenchG3/tree/c408d83703150aec216903c0c2e83c5ebfcbe4e7). При пустой папке `raw/` загрузка ToolBench занимает около 493 МиБ.

### Энкодер

- **BGE.** Ноутбук читает локальные файлы энкодера из `models/bge-small-en-v1.5/`. Если каталог ещё не подготовлен, скачайте файлы фиксированной ревизии. [BAAI/bge-small-en-v1.5 на Hugging Face](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)

```bash
hf download BAAI/bge-small-en-v1.5 \
  --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --include '*.json' 'model.safetensors' 'vocab.txt' \
  --local-dir models/bge-small-en-v1.5
```

### Запуск эксперимента

Из активированного окружения откройте [ноутбук](experiments/toollens_toolbench.ipynb).

Все эксперименты проводятся запуском всех ячеек сверху вниз. Первая ячейка выводит путь к новой папке запуска в `output/toollens_transfer/`. Результаты ToolLens test и каждой группы ToolBench содержат папку `comparison/` с графиком `metrics.png`, сводной таблицей `metrics.csv` и LaTeX-таблицами для Recall, NDCG и FullCoverage при K = 3, 5, 10 и 20. Результаты поиска по всей сетке Family CF лежат в `ToolLens/validation/`, а результаты её тестирования — в папках `family/` каждого тестового набора.

## План работы

### TODO

- [ ] Подбор гиперпараметров
- [ ] Дообучение энкодеров
- [ ] Промпт инжиниринг

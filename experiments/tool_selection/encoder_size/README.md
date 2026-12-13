# Размер энкодера (BGE-small / BGE-base)

Проверяем, меняется ли вклад CF при более сильной замороженной модели. Каталог, разбиение и полная история одинаковы внутри пары.

[Результаты](../../../output/tool_selection/encoder_size/results.json) · [Сводка и графики](../../../output/tool_selection/encoder_size/comparison/) · [Общая настройка](../README.md)

Нужны подготовленные ToolBench и ToolLens. Эта команда считает BGE-base. Контроль BGE-small - результаты [`history_size`](../history_size/README.md) при `history_fraction=1`. Пары small/base для переноса и ToolRet лежат в [`transfer`](../transfer/README.md) и [`toolret`](../toolret/README.md); для этого сравнения их не нужно дублировать.

Из корня репозитория:

```bash
bash experiments/tool_selection/encoder_size/run.sh
```

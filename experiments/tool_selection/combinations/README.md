# Новые комбинации известных API (A-comb)

Удерживаем целые сочетания API и группы близких запросов. Каждая отложенная комбинация новая, но все её API по отдельности есть в обучении.

[Результаты](../../../output/tool_selection/combinations/results.json) · [Сводка и графики](../../../output/tool_selection/combinations/comparison/) · [Общая настройка](../README.md)

Нужен подготовленный ToolBench. Обычное разбиение для контроля - [`history_size`](../history_size/README.md), `toolbench-calibrated` с полной историей. Переранжирование на этих же задачах лежит в [`cooccurrence`](../cooccurrence/README.md).

Из корня репозитория:

```bash
bash experiments/tool_selection/combinations/run.sh
```

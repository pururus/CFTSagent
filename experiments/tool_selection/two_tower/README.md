# Обучаемый контроль Two-Tower

Обучаем отдельные линейные проекции запросов и API с BPR и проверяем, даёт ли CF дополнительный эффект. На ToolBench и ToolLens три seed (42/43/44), на ToolRet один (42).

[Результаты](../../../output/tool_selection/two_tower/results.json) · [Сводка и графики](../../../output/tool_selection/two_tower/comparison/) · [Общая настройка](../README.md)

Нужны подготовленные ToolBench, ToolLens и ToolRet. Исходный BGE-small для сравнений - в [`history_size`](../history_size/README.md) и [`toolret`](../toolret/README.md). Проекции сохраняются отдельно от оценки и могут переиспользоваться при переранжировании.

Из корня репозитория:

```bash
bash experiments/tool_selection/two_tower/run.sh
```

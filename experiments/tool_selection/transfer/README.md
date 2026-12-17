# Перенос ToolBench → ToolLens (C)

Подбираем параметры на ToolBench и проверяем на официальном ToolLens test. C-match использует каталог ToolLens и сопоставимую часть истории. C-full сохраняет весь исходный каталог и историю.

[Результаты](../../../output/tool_selection/transfer/results.json) · [Сводка и графики](../../../output/tool_selection/transfer/comparison/) · [Общая настройка](../README.md)

Нужны подготовленные ToolBench и ToolLens. Запуск сравнивает оба каталога для BGE-small и BGE-base.

Из корня репозитория:

```bash
bash experiments/tool_selection/transfer/run.sh
```

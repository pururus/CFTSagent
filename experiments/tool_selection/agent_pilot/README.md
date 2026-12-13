# Пилот агента (H4)

Фиксируем 100 задач G2/G3. Qwen3-4B-Instruct-2507 получает наборы Oracle/Semantic/Hybrid при четырёх K. Вызовы обслуживает MirrorAPI-Cache, ответы оценивает FAC. Это 1 200 эпизодов, а не переоценка метрик поиска.

[Результаты](../../../output/tool_selection/agent_pilot/results.json) · [Сводка и графики](../../../output/tool_selection/agent_pilot/comparison/) · [Общая настройка](../README.md)

Нужен только подготовленный ToolBench. Запуск выполняет техническую проверку перед полным пилотом и по умолчанию получает выдачу для одной полной истории. Можно передать `RETRIEVAL_RESULTS` с путём к уже рассчитанному `toolbench-calibrated/results.json` из эксперимента объёма истории, файлы предсказаний должны лежать рядом. Для Stage и пилота нужны модели и GPU. Шарды можно досчитать отдельными вызовами `python -m experiments.tool_selection.agent_pilot.run run --condition N --shard S --shards 10` с теми же входами и каталогом вывода. Oracle получает все размеченные API даже при превышении K.

[Входы пилота](../../../data/ToolBench4Pilot/) · [Записи 1 200 эпизодов](../../../output/tool_selection/agent_pilot/episodes.jsonl).

Из корня репозитория:

```bash
bash experiments/tool_selection/agent_pilot/run.sh
```

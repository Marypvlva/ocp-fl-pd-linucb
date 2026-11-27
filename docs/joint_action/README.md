# Исследование совместной награды OCP-FL

Новые action-level модели реализованы и проверены, но не улучшили управление:
основной ансамбль с DP уступил Legacy LP Mean на 2.222 п.п.,
95% CI [−3.031; −1.413] на 24 отложенных synthetic seed-блоках.
Новая платная серия и выпуск v0.8.0-rc.1 для этих кандидатов не рекомендуются.
Joint по умолчанию и исторические данные сохранены.

| Результат задания | Материал |
|---|---|
| Научный аудит и предыдущие исследования | [AUDIT_RU.md](AUDIT_RU.md) |
| Проверенные научные источники | [LITERATURE_RU.md](LITERATURE_RU.md) |
| Альтернативные архитектуры и сравнение | [ARCHITECTURES_RU.md](ARCHITECTURES_RU.md) |
| Постановка, формулы и ограниченные доказательства | [MATH_RU.md](MATH_RU.md) |
| Реализованные варианты | [action_policy.py](../../experiments/collector_v3/kit/action_policy.py), [action_oful.py](../../experiments/collector_v3/kit/action_oful.py) |
| Модульные и интеграционные тесты | [test_action_policy.py](../../tests/test_action_policy.py), [CHECKS_RU.md](CHECKS_RU.md) |
| Воспроизводимые локальные эксперименты | [Протокол](PROTOCOL_RU.md), [freeze](../../research/joint_v080/configs/frozen-local.json), [запуск](RUNBOOK_RU.md) |
| Абляции и статистика | [RESULTS_RU.md](RESULTS_RU.md), [статистика](../../research/joint_v080/evidence/local/analysis/statistics.json) |
| Таблицы и графики | [Таблицы](../../research/joint_v080/evidence/paper_tables/primary.tex), [графики](../../research/joint_v080/evidence/figures/01_local_contrasts.png) |
| Научный вклад и границы | [NOVELTY_RU.md](NOVELTY_RU.md) |
| Решение о реальной проверке | [RESULTS_RU.md](RESULTS_RU.md) |
| Будущий подтверждающий план и выборка | [CONFIRMATION_RU.md](CONFIRMATION_RU.md) |
| Схема и контрольные суммы | [Архивы](../../research/joint_v080/evidence/archives.json), [схема](../../research/joint_v080/SCHEMA_RU.md), [SHA256SUMS](../../research/joint_v080/SHA256SUMS) |

Подтверждены авторизованный доступ и целостность пяти архивов с 19 920 раундами.
80 заявленных диагностических раундов не входят в эти ZIP.
Сравниваемые версии не объединены. Для всех исторических решений проверено
точное causal action replay; это не off-policy оценка нового алгоритма.
250 тестов прошли, нарушений ограничений в локальной проверке нет.
К Timeweb не подключались, ресурсы не создавались.

Детальный результат отрицательный, но содержательный: удаление неверной
факторизации увеличивает статистическую сложность, а увеличение выразительности
прогноза не гарантирует полезного расходования редких бронирований.
Следующая гипотеза — компактная калибровка структурного prior с сохранением
именных квитанций и проверяемыми pre-action признаками нагрузки.

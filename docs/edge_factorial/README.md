# Независимая проверка бюджета и надёжности сети

Факторное повторение использует новые сетевые трассы и новые подписанные OCP-колоды. Предыдущий эксперимент сохранён в ветке [research/final-verified-edge](https://github.com/Marypvlva/ocp-fl-pd-linucb/tree/research/final-verified-edge). Его данные обосновывают выбор конкурентов и профилей. Для нового статистического вывода используются только трассы из [плана](../../experiments/edge_factorial/plan.json).

- [Методика, модель и ограничения](METHOD_RU.md)
- [Результаты, графики и сравнение профилей](RESULTS_RU.md)
- [Итоговая конфигурация](profile.json)
- [Парные оценки, сценарные наклоны и диагностика](analysis.json)
- [Библиография 2023–2026 и первоисточники](../final_edge/LITERATURE_RU.md)

## Воспроизведение

Требуется Linux, Python 3.13 и память для выбранного числа параллельных TCP-стендов. При ресурсах 2 vCPU и 8 ГиБ были запланированы до трёх TCP-стендов одновременно. Параметр процессов влияет на длительность кампании и конкуренцию на хосте. Для повторного замера времени планировщика на свободном хосте используйте отдельный запуск `scale`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/verified_tasks/requirements-linux-py313.txt
python -m pip install --no-deps -e .
export PYTHONPATH=.
export ADAPTIVE_CLOCK=wall
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export MPLCONFIGDIR="$PWD/work/matplotlib"

TRIAL_STATE=work/factorial
DATA_ROOT=work/usps
mkdir -p "$DATA_ROOT"
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2 -o "$DATA_ROOT/usps.bz2"
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2 -o "$DATA_ROOT/usps.t.bz2"
python -m experiments.edge_factorial.decks --state "$TRIAL_STATE" --processes 2
python -m experiments.edge_factorial.probe --state "$TRIAL_STATE" --usps-dir "$DATA_ROOT" --processes 2
python -m experiments.edge_factorial.run tuning --state "$TRIAL_STATE" --usps-dir "$DATA_ROOT" --processes 2
python -m experiments.edge_factorial.run test --state "$TRIAL_STATE" --usps-dir "$DATA_ROOT" --processes 3
python -m experiments.edge_factorial.run replay_test --state "$TRIAL_STATE" --usps-dir "$DATA_ROOT" --processes 2
python -m experiments.edge_factorial.scale --state "$TRIAL_STATE"
python -m experiments.edge_factorial.analyse --state "$TRIAL_STATE" --out docs/edge_factorial
python -m experiments.edge_factorial.plot --out docs/edge_factorial
python -m experiments.edge_factorial.render --state "$TRIAL_STATE" --out docs/edge_factorial
env -u ADAPTIVE_CLOCK python -m unittest -q tests.test_edge_factorial tests.test_final_edge tests.test_resilient_tasks \
    tests.test_verified_tasks tests.test_experiment_kit
```

Команда `test` возобновляет кампанию в том же каталоге, сверяя идентификатор каждого завершённого эпизода с протоколом, колодой, калибровкой и зафиксированными настройками. Прерванные эпизоды остаются в отдельных каталогах. Публикация содержит сводные данные с округлением до шести десятичных знаков. После воспроизведения журналы TCP и SQLite находятся в `work/factorial/tcp`. Служебные TLS-ключи лежат в `work/factorial/private_tls`.

Для независимой сверки транспортных данных команда `python -m experiments.edge_factorial.evidence --state "$TRIAL_STATE" --archive work/factorial-evidence.zip --include-receipts` собирает подписанные колоды, журналы, SQLite Ledger и квитанции. Служебные ключи хранятся отдельно. В архиве создаётся `SHA256SUMS`.

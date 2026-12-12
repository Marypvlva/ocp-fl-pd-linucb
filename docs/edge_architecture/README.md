# Финальный выбор диспетчера OCP‑FL

- [Модель, безопасность Ledger и аудит эвристик](MODEL_RU.md)
- [Фиксация критериев и объёма](PROTOCOL_RU.md)
- [Сравнительный отчёт](RESULTS_RU.md)
- [Выбранная архитектура](architecture.json)
- [Сводные оценки (округлены до семи знаков)](analysis.json)
- [Первоначальное исследование и обзор работ](../final_edge/LITERATURE_RU.md)

## Повторение

Используется Python 3.13 на Linux. Требования фиксируют версии численных библиотек и OR‑Tools. Для исходных архивов USPS контрольные суммы проверяются при старте. Данные не переупаковываются в исследовательский архив. Работаем из корня репозитория.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/verified_tasks/requirements-linux-py313.txt
python -m pip install --no-deps -e .

STATE=work/architecture
USPS=work/usps
OUT=docs/edge_architecture
PREVIOUS_EVIDENCE=/path/to/ocp-verified-edge-factorial-evidence.zip
mkdir -p "$STATE" "$USPS" work/matplotlib
unzip -p "$PREVIOUS_EVIDENCE" probes.json >"$STATE/probes.json"
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2 \
    -o "$USPS/usps.bz2"
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2 \
    -o "$USPS/usps.t.bz2"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export MPLCONFIGDIR="$PWD/work/matplotlib"
python -m experiments.edge_architecture.decks --state "$STATE" --processes 2
ADAPTIVE_CLOCK=wall python -m experiments.edge_architecture.run \
    --state "$STATE" --usps-dir "$USPS" --processes 3
python -m experiments.edge_architecture.sensitivity --state "$STATE" --usps-dir "$USPS"
python -m experiments.edge_architecture.bench --state "$STATE"
python -m experiments.edge_architecture.analyse --state "$STATE" --out "$OUT"
python -m experiments.edge_architecture.plots --out "$OUT" --bench "$STATE/bench.json"
python -m experiments.edge_architecture.report --state "$STATE" --out "$OUT"
python -m experiments.edge_architecture.archive --state "$STATE" \
    --output work/ocp-verified-architecture-evidence.zip --include-receipts
env -u ADAPTIVE_CLOCK python -m unittest -q tests.test_edge_architecture tests.test_edge_factorial \
    tests.test_final_edge tests.test_resilient_tasks tests.test_verified_tasks \
    tests.test_experiment_kit tests.test_pd_linucb tests.test_crypto_protocol
```

Повтор команды TCP на том же состоянии продолжает незавершённые пары и проверяет отпечаток плана, калибровки и исходных модулей. Для оценки времени отдельно запускается изолированный стенд после TCP. Снимки очереди, сводные CSV и рисунки создаются указанными командами. В архив входят доказательства и SQLite Ledger, а ключи TLS не включены. В исходной работе использовались два выделенных vCPU, параллельность трёх TCP-блоков и Linux cgroup с лимитом 8 ГиБ. На другом хосте абсолютное время и эффекты порогов транспортной задержки могут измениться.

Архив итоговой панели `ocp-verified-architecture-evidence.zip` также содержит исходный `probes.json`. Для пересчёта по записанным эпизодам распакуйте архив в `STATE` и выполните команды `analyse`, `plots` и `report`. Контрольные суммы файлов записаны в `SHA256SUMS`. Флаг `--state` должен указывать на распакованную папку, а проверка отпечатка исходников требует соответствующей версии кода.

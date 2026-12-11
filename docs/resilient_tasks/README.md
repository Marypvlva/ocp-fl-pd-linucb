# Проверяемые задачи при ненадёжной связи

Исследовательская ветка от `f6e48c3` сохраняет прежний запуск `adaptive_planning.verified_tasks` и добавляет причинные прогнозы для общего Ledger. Варианты нового метода остаются доступны по имени для повторения положительных и отрицательных результатов.

- [Модель, формулы и гарантии](METHOD_RU.md)
- [Результаты и решение о конфигурации](RESULTS_RU.md)
- [Зафиксированный первичный протокол](../../experiments/resilient_tasks/plan.json)

## Воспроизведение

Нужны Linux, Python 3.13, `openssl`, версии зависимостей [из исходного стенда](../../experiments/verified_tasks/requirements-linux-py313.txt) и архивы USPS [из источника LibSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps). Digits поставляется с scikit‑learn. Хеши двух архивов USPS проверяются в начале запуска. Команды выполняются из корня репозитория.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/verified_tasks/requirements-linux-py313.txt
python -m pip install --no-deps -e .

mkdir -p work/usps
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2 -o work/usps/usps.bz2
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2 -o work/usps/usps.t.bz2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m experiments.resilient_tasks.study tuning --usps-dir work/usps --state work/resilience
python -m experiments.resilient_tasks.study validation --usps-dir work/usps --state work/resilience \
  --selection work/resilience/selection.json
python -m experiments.resilient_tasks.channel_study --usps-dir work/usps --output work/resilience/channel.json
python -m experiments.resilient_tasks.channel_study --fixed-only --usps-dir work/usps --output work/resilience/fixed_same_prefix.json
python -m experiments.resilient_tasks.confirm --usps-dir work/usps --output work/resilience/confirm.json
python -m experiments.resilient_tasks.pooling --usps-dir work/usps --output work/resilience/pooling.json
python -m experiments.resilient_tasks.scale --output work/resilience/scale.json
ADAPTIVE_CLOCK=wall python -m experiments.resilient_tasks.study tcp \
  --usps-dir work/usps --state work/resilience --methods exact_pd edf rtdeepiot cp_sat full
ADAPTIVE_CLOCK=wall python -m experiments.resilient_tasks.study tcp \
  --usps-dir work/usps --state work/resilience --methods no_bonus
ADAPTIVE_CLOCK=wall python -m experiments.resilient_tasks.study tcp \
  --usps-dir work/usps --state work/resilience --methods pooled_point
python -m experiments.resilient_tasks.analyse --state work/resilience --output work/resilience/report
python -m experiments.resilient_tasks.render work/resilience/report
ADAPTIVE_CLOCK=monotonic python -m unittest discover -s tests -p test_resilient_tasks.py
```

Команда TCP заново строит сертификаты через локальную EVM. Для каждого метода запускаются процессы отправителя, работников и шлюзов, а списания сверяются с SQLite Ledger и измерениями транспорта. Прогон можно разделить через `--seed`. У отдельной трассы и метода есть собственный каталог. Процесс повторного запуска переиспользует завершённые эпизоды и переносит прерванные в каталог с суффиксом `interrupted`. Системные задержки TCP при повторном исполнении измеряются заново. Для быстрого прогона симуляции можно ограничиться одним seed. Симуляция и TCP используют разные независимые трассы.

Планировщик принимает только раскрытые данные. Контрфактические исходы симуляции, последовательность сертификатов, периоды отключения и состояние реплик хранятся на стороне запуска. Метка `shift` не передается контроллеру. EDF, RTDeepIoT и CP‑SAT используют те же заявки, составы и доступный класс связи. Они сохраняют свои внутренние правила допуска и оценки. `legacy16` воспроизводит исходную оценку по 16 календарям на общей очереди. Нагрузка симуляции растёт вместе с числом реплик, поэтому межразмерная разность одновременно отражает изменение нагрузки и инфраструктуры.

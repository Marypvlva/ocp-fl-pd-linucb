# Финальная исследовательская версия

Планировщик распределяет общий лимит прикладных байтов между проверяемыми заявками с дедлайнами. OCP‑FL задаёт допустимый состав. Точный расчёт ожидаемых завершений использует конкуренцию за будущие составы. PD‑LinUCB выбирает дополнительные вычисления из защищённого фонда.

- [Архитектура, формулы и гарантии](ARCHITECTURE_RU.md)
- [Сравнение с EDF, RTDeepIoT и CP‑SAT](RESULTS_RU.md)
- [Рабочая постановка статьи и связанные исследования](PAPER_RU.md)
- [Как выбрана конфигурация](METHOD_SELECTION_RU.md)
- [План сравнения и хеши исходников](../../adaptive_planning/verified_tasks/data/benchmark_plan.json)

## Запуск

Сравнение проведено на Linux x86‑64 и Python 3.13.7. Роли TCP используют `openssl`. При запуске из корня репозитория контракт и исходники протокола доступны по путям рабочего дерева. [Версии зависимостей эксперимента](../../experiments/verified_tasks/requirements-linux-py313.txt)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/verified_tasks/requirements-linux-py313.txt
python -m pip install --no-deps -e .
```

Оригинальные `usps.bz2` и `usps.t.bz2` нужны в указанном каталоге. Код проверяет SHA‑256 обоих архивов. Digits поставляется с scikit‑learn. [Данные USPS](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps)

```bash
mkdir -p work/verified-usps
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2 -o work/verified-usps/usps.bz2
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2 -o work/verified-usps/usps.t.bz2

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m adaptive_planning.verified_tasks replay \
  --usps-dir work/verified-usps --state work/verified-replay \
  --policy exact_pd --policy edf --policy rtdeepiot --policy cp_sat

ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m adaptive_planning.verified_tasks tcp \
  --usps-dir work/verified-usps --state work/verified-tcp --seed 943101 --policy exact_pd
```

Для быстрой проверки повтора добавьте `--limit 1`. Команда `tcp` строит исследовательские сертификаты и проверяет каждый принятый агрегат на реальном TCP. Продолжение команды с теми же параметрами использует завершённые эпизоды. Незавершённый журнал сохраняется отдельно. Трафик измеряется заново, поэтому при повторении TCP возможны различия из‑за системных задержек.

Проверяемая сводка состоит из [результатов по эпизодам](episodes.csv), [парных разностей](effects.json) и [сжатого журнала TCP](tcp-slots.csv.gz). В журнале есть сертификатная трасса составов, принятые попытки, префиксы лимита и хеши квитанций. [Контрольные суммы](sha256.json)

Регрессионные проверки конечного расчёта и байтового допуска выполняются с обычными монотонными часами.

```bash
ADAPTIVE_CLOCK=monotonic python -m unittest discover -s tests -p test_verified_tasks.py
```

Для проверки вклада прогноза можно повторить сравнение с независимыми оценками активных заявок при 6 МБ.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/verified_tasks/attribution.py \
  --usps-dir work/verified-usps --output work/verified-attribution.json
```

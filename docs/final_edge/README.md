# Итоговая проверка ресурсно ограниченного OCP‑планирования

- [Сравнительный отчёт](RESULTS_RU.md)
- [Модель и математическое обоснование](METHOD_RU.md)
- [Литература 2023–2026 годов и перенос алгоритмов](LITERATURE_RU.md)
- [Зафиксированный план проверки](../../experiments/final_edge/plan.json)
- [Выбранный профиль](profile.json)

## Условия

OCP‑FL выдаёт последовательность подписанных составов, планировщик действует после раскрытия текущего состава, а допуск каждого кадра проверяет Ledger. Основной эксперимент использует четыре локальных TCP‑работника. Реплики и повышенная нагрузка для 8 и 12 виртуальных работников проверяются в калиброванной модели. Возрастание числа реплик сопровождается изменением частоты поступления заявок, поэтому межразмерная разность одновременно отражает два фактора. Изолированное масштабирование планировщика оценивается на очередях от 2 до 32 заявок.

Панели имеют непересекающиеся seed. Четыре TCP‑трассы назначены независимым пробам сети. На 12 калиброванных трассах каждый метод получает два варианта раннего выпуска байтов с одинаковыми множителями 1 и 0,68. По первичной метрике выбирается кандидат из исследовательских версий. При разнице в пределах одного процентного пункта предпочтение отдаётся меньшему test log loss на панели настройки, далее меньшему расходу. Результаты независимых трасс открываются после фиксации параметров. Digits и USPS используют один и тот же фиксированный набор оценочных примеров в обеих панелях. Отчёт проверяет устойчивость настройки к выбору validation log loss. FedQueue добавлен отдельным сравнением с теми же данными настройки, параметрами выпуска и тестовыми трассами. [Протокол расширения](../../experiments/final_edge/fedqueue_protocol.json)

Прямой тест состоит из 12 парных TCP‑трасс при трёх бюджетах 1,9, 3 и 4,7 МБ, двух уровнях ненадёжности и двух повторах на ячейку. Каждая трасса содержит 64 слота. Каждую политику сравнивают на одних и тех же заявках, составах OCP и сценариях отказов. Положение политики в очередности физического запуска меняется по seed. Политики не знают будущей части трассы. Окно 1,8 с, проверка и учёт расходов сохранены.

Сравнения Monte Carlo Windows, Exact‑PD и `pooled_point` сохраняют их правила выбора при общем 64‑слотовом эпизоде и общей калибровке. В исходных ветках остались прежние горизонты, параметры и результаты.

## Воспроизведение

Linux, Python 3.13, `openssl`, [зависимости исходного стенда](../../experiments/verified_tasks/requirements-linux-py313.txt) и исходные архивы USPS из [LibSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps). Digits предоставляется scikit‑learn. Хеши архивов USPS проверяются до запуска. Текущий каталог — корень репозитория.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/verified_tasks/requirements-linux-py313.txt
python -m pip install --no-deps -e .
mkdir -p work/usps
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2 -o work/usps/usps.bz2
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2 -o work/usps/usps.t.bz2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
ADAPTIVE_CLOCK=wall python -m experiments.final_edge.probe --state work/final --usps-dir work/usps
python -m experiments.final_edge.run tuning --state work/final --usps-dir work/usps
ADAPTIVE_CLOCK=wall python -m experiments.final_edge.run tcp_validation --state work/final --usps-dir work/usps --processes 2
python -m experiments.final_edge.run virtual_validation --state work/final --usps-dir work/usps
python -m experiments.final_edge.run diagnosis --state work/final --usps-dir work/usps
python -m experiments.final_edge.ablation --state work/final --usps-dir work/usps
python -m experiments.final_edge.scale --state work/final
python -m experiments.final_edge.fedqueue tuning --state work/final --usps-dir work/usps
ADAPTIVE_CLOCK=wall python -m experiments.final_edge.fedqueue tcp_validation --state work/final --usps-dir work/usps
python -m experiments.final_edge.fedqueue virtual_validation --state work/final --usps-dir work/usps
python -m experiments.final_edge.scale --state work/final --fedqueue-only
python -m experiments.final_edge.lean tuning --state work/final --usps-dir work/usps
ADAPTIVE_CLOCK=wall python -m experiments.final_edge.lean tcp_validation --state work/final --usps-dir work/usps
python -m experiments.final_edge.lean virtual_validation --state work/final --usps-dir work/usps
python -m experiments.final_edge.scale --state work/final --lean-only
python -m experiments.final_edge.scale --state work/final --isolated
python -m experiments.final_edge.analyse --state work/final --output work/final/report
python -m experiments.final_edge.render work/final/report
python -m experiments.final_edge.plot work/final/report
ADAPTIVE_CLOCK=monotonic python -m unittest discover -s tests -p test_final_edge.py
```

Команда TCP заново генерирует и проверяет OCP‑деки, если каталог ещё не заполнен. Для повторного запуска используются только полностью завершённые эпизоды с совпадающей идентичностью настроек. Прерванные сохраняются отдельно. Используйте отдельный каталог для новых алгоритмов или версии стенда. Для быстрой проверки одной трассы предусмотрен `--seed`.

Генератор отчёта сверяет каждое опубликованное TCP‑списание с Ledger. Полные журналы содержат хеши квитанций и фактически оплаченные байты. Таблицы содержат контрольные идентификаторы испытаний и сохранённые отрицательные результаты. TCP является повторным физическим измерением и зависит от конкуренции за ресурсы хоста. Аналитическое воспроизведение и калиброванное воспроизведение сравниваются на тех же контекстах и составах по отдельности.

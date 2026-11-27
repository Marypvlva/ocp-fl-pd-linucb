# Локальное воспроизведение исследования

Команды выполняются в отдельном checkout ветки research/v080-joint-action.
Они не обращаются к Timeweb. Исторические draft-релизы не публикуются.
Исходная точка — 5f072347204e2124b90767c5d2c5735741d7e0ce.

## Исходники и окружение

Поддерживаемый Python 3.13; исследование выполнено на Python 3.13.7,
NumPy 2.5.4, macOS arm64. Полное дополнительное окружение фиксируется в
research/joint_v080/requirements-local.txt. Старые dependency lock-файлы
и версия проекта не изменены.

Git bundle в комплекте содержит исследовательский commit относительно
указанной исходной точки. После обычного gh repo clone:

~~~bash
cd ocp-fl-pd-linucb
git fetch /ПУТЬ/ocp-fl-joint-action.bundle \
  refs/heads/research/v080-joint-action:refs/heads/research/v080-joint-action
git switch research/v080-joint-action
python3.13 -m venv .venv
.venv/bin/python -m pip install -r research/joint_v080/requirements-local.txt
export MPLCONFIGDIR="$PWD/work/matplotlib"
~~~

Не заменяйте существующую пользовательскую .venv; используйте новый checkout.
Обычный Joint остаётся в model.py, буквальный Article PD — в article_policy.py
и adaptive_planning/pd_linucb.py.

## Тесты

~~~bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m ruff check adaptive_planning tests project.py
.venv/bin/python -m ruff check experiments/collector_v3/kit/action_*.py
~~~

Для TCP/HTTPS нужны loopback-сокеты и свободные локальные порты.
Два полных TCP-набора одновременно не запускаются.
Новый тест test_action_policy.py содержит независимые математические проверки
и четыре режима локальной интеграции. Общий historical format-check имеет
предшествующие замечания, описанные в CHECKS_RU.md.

## Пересчёт сохранённой статистики

В Git хранится детерминированно сжатый полный episodes.jsonl.gz.
Его SHA-256 и SHA-256 распакованных байтов — в trace_storage.json.
Для анализа нужна локальная распакованная копия:

~~~bash
gzip -dk research/joint_v080/evidence/local/validation/episodes.jsonl.gz
.venv/bin/python experiments/collector_v3/kit/action_local.py analyze \
  research/joint_v080/evidence/local/validation \
  --selection research/joint_v080/evidence/local/tuning/selection.json \
  --out work/recomputed-action-statistics
~~~

Новая папка не должна существовать. Числовые результаты, включая фиксированный
bootstrap/sign-flip RNG, должны совпасть; округление таблиц не меняет
сохранённую полную точность. Planning time берётся из архива измерений,
не переизмеряется этим пересчётом.

## Полное повторение локальной серии

Сохранённый manifest проверяет хеши алгоритмических исходников и протокола.
Повтор на тех же seed — воспроизведение, не новые независимые данные.

~~~bash
.venv/bin/python experiments/collector_v3/kit/action_local.py tune \
  research/joint_v080/configs/frozen-local.json --out work/repeated-tuning
.venv/bin/python experiments/collector_v3/kit/action_local.py validate \
  research/joint_v080/configs/frozen-local.json \
  --selection work/repeated-tuning/selection.json --out work/repeated-validation
.venv/bin/python experiments/collector_v3/kit/action_local.py analyze \
  work/repeated-validation --selection work/repeated-tuning/selection.json \
  --out work/repeated-analysis
~~~

Ожидаются те же действия, исходы и числовые прогнозы при указанном окружении.
Аппаратные времена могут отличаться. История мира проверяется world_sha256
для каждого эпизода. Новый prepare нужен для нового исходника либо
экспериментального протокола, а не для обхода несовпавшего хеша.

Графики и историческая sensitivity создаются action_results.py из дерева
evidence с local/tuning, local/validation и local/analysis. Он создаёт
новую figures-папку; прежнюю следует сохранить и использовать отдельную копию
дерева для повторной генерации. --atlas добавляет описательную историческую
sensitivity, не новый primary test.

## Повторный аудит реальных архивов

~~~bash
gh release download experiments-v0.6.1 \
  --repo Marypvlva/ocp-fl-pd-linucb --dir work/downloads/v061
gh release download experiments-v0.7.0 \
  --repo Marypvlva/ocp-fl-pd-linucb --dir work/downloads/v070
~~~

Внешние хеши сверяются с SHA256SUMS и SHA256SUMS-v070. Функция
analysis_program.unpack проверяет внутренний manifest, все содержимое,
пути, дубликаты и симлинки и распаковывает только в отсутствующую папку.
Создайте work/verified/v061 и v070 с отдельной подпапкой на ZIP:

~~~bash
.venv/bin/python experiments/collector_v3/kit/action_audit.py \
  work/verified --out work/repeated-historical-audit
~~~

Скрипт читает все найденные plan.json, проверяет подписи и счётчики,
воспроизводит собственную политику каждого эпизода и экспортирует только
научные агрегаты. Он не оценивает новую политику по отсутствующим исходам.
Оригинальные ZIP, raw cloud logs и приватное состояние в Git bundle не входят.

## Файлы для диплома

MATH_RU.md содержит LaTeX-формулы; LITERATURE_RU.md — 28 проверенных источников;
RESULTS_RU.md — итог и все отрицательные результаты. Папка figures содержит
PNG для просмотра и PDF/SVG для печати. Компактные таблицы .tex и полные
CSV/JSON сохраняют точные определения показателей.

Этот snapshot не является релизом v0.8.0-rc.1: эмпирический gate не пройден.
Никакие команды развёртывания либо нового облачного опыта здесь не выполняются.

# Обновление и работа трёх существующих Timeweb VM

Coordinator 77.233.212.217; Worker A 194.87.130.82; Worker B 5.129.237.53.
Ubuntu 24.04, 1 vCPU/2 GB, `/opt/research/ocp-fl-pd-linucb`.
При подготовке релиза соединения с этими серверами не выполнялись.
Команды ниже запускает оператор после восстановления доступа и баланса.

## 1. Инкрементальное обновление

Сначала корректно остановите прежний эксперимент его прежней командой stop
и дождитесь выхода процесса. Старый v0.9 план не продолжают новым кодом.
Сохраните результаты и `deploy/ba_pd/state`, `deploy/timeweb/state`.
Не выполняйте reset, clean, новую инициализацию стенда или генерацию ключей.

В браузерной консоли **координатора**:

```bash
cd /opt/research/ocp-fl-pd-linucb
git diff --quiet && git diff --cached --quiet && \
git fetch origin tag v0.10.0-rc.1 && \
git switch --detach v0.10.0-rc.1 && \
bash deploy/finite_service/install_editable.sh && \
.venv/bin/python deploy/finite_service/manage.py update-workers
```

Workers обновляются через уже настроенный межсерверный SSH. Используется
существующий `deploy/timeweb/state/coordinator_key`, если он есть, иначе
настроенный OpenSSH identity. Host key checking остаётся строгим. Каталоги
venv, TLS и старых результатов не удаляются, dependencies не переустанавливаются.
Editable install использует существующий `.bootstrap/bin/uv`, а при его
отсутствии — pip текущего venv. Venv, созданный прежним uv без pip, поддержан.
Вся новая функциональность использует существующие зависимости v0.9.

Если требуется обновить worker отдельно через его браузерную консоль,
выполните ту же последовательность до `install_editable.sh` включительно, без
`update-workers`. Дополнительных серверов или аккаунтов не требуется.

## 2. Готовность всех узлов

На координаторе:

```bash
cd /opt/research/ocp-fl-pd-linucb
export ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python deploy/finite_service/manage.py check
```

Проверяются version, Python 3.13, зависимости, одинаковые source hashes,
chrony≤5ms, место на диске и одинаковый действующий TLS CA. Используется
существующий `deploy/ba_pd/state/placement.json`. Отсутствующий/истёкший TLS
или placement требует восстановления штатной конфигурации; автоматической
подмены доверенного CA нет. Отчёт: `deploy/ba_pd/state/health_v010.json`.

## 3. Короткий распределённый smoke

```bash
.venv/bin/python -m adaptive_planning.experiment_kit smoke \
  --out results/finite_smoke_01 --placement deploy/ba_pd/state/placement.json \
  --methods finite_service --horizon 2 --hidden 32 --byte-budget 20000000
.venv/bin/python -m adaptive_planning.experiment_kit audit --out results/finite_smoke_01
```

Это два технических раунда одного метода, без сравнения эффективности.
Если каталог уже занят, выберите новое имя; при корректной остановке
используйте `run --out ... --resume`, при двусмысленном сбое сохраняйте журнал.

## 4. Физическая калибровка профилей

Оператор вводит число калибровочных раундов для **каждого** профиля, размер
модели, бюджет и seed. Калибровка не меняет алгоритм и ничего не подбирает.
Она сохраняет реальные времена, расходы, отказы и восстановления в raw logs.

```bash
read -r -p 'Раундов на профиль: ' CAL_H
read -r -p 'Hidden width: ' CAL_HIDDEN
read -r -p 'Бюджет байтов на эпизод: ' CAL_B
read -r -p 'Seed: ' CAL_SEED
.venv/bin/python -m adaptive_planning.experiment_kit calibration-plan \
  --out results/profile_calibration_01 --placement deploy/ba_pd/state/placement.json \
  --horizon "$CAL_H" --hidden "$CAL_HIDDEN" --byte-budget "$CAL_B" --seeds "$CAL_SEED"
.venv/bin/python -m adaptive_planning.experiment_kit freeze --out results/profile_calibration_01
.venv/bin/python -m adaptive_planning.experiment_kit run --out results/profile_calibration_01
.venv/bin/python -m adaptive_planning.experiment_kit audit --out results/profile_calibration_01
```

## 5–7. Методы, собственный план, freeze и hash verification

```bash
.venv/bin/python -m adaptive_planning.experiment_kit methods
.venv/bin/python -m adaptive_planning.experiment_kit plan --help
read -r -p 'Каталог новой серии (results/...): ' RUN
read -r -p 'Методы через пробел или all: ' METHOD_TEXT
read -r -p 'Seed через пробел: ' SEED_TEXT
read -r -p 'Независимых блоков: ' BLOCKS
read -r -p 'Горизонт 60/96/120/288/480/1200: ' H
read -r -p 'Бюджет байтов на эпизод: ' B
read -r -p 'Квота rho [0,1]: ' RHO
read -r -p 'Hidden width: ' HIDDEN
read -r -p 'Разбиение iid/non_iid: ' PARTITION
read -r -p 'Сеть natural/controlled: ' NETWORK
read -r -a METHODS <<< "$METHOD_TEXT"
read -r -a SEEDS <<< "$SEED_TEXT"
.venv/bin/python -m adaptive_planning.experiment_kit plan --out "$RUN" \
  --methods "${METHODS[@]}" --seeds "${SEEDS[@]}" --blocks "$BLOCKS" \
  --horizon "$H" --byte-budget "$B" --rho "$RHO" --hidden "$HIDDEN" \
  --partition "$PARTITION" --network-mode "$NETWORK" \
  --placement deploy/ba_pd/state/placement.json \
  --profiles-json configs/finite_service/profiles_frozen.json \
  --controller-params-json configs/finite_service/controller_defaults.json
cat "$RUN/plan.json"
.venv/bin/python -m adaptive_planning.experiment_kit freeze --out "$RUN"
.venv/bin/python -m adaptive_planning.experiment_kit verify --out "$RUN"
sha256sum "$RUN/plan.json"
cat "$RUN/plan.sha256"
```

Этот блок не задаёт окончательную матрицу за оператора. Для controlled сети
добавьте в команду plan выбранные `--delay-ms`, `--bandwidth-MBps`,
`--client-bandwidth-factors`, `--client-compute-delay-s`, transient flags,
`--outages-json` и `--phases-json` либо `--network-config`. Пример структуры
находится в `configs/finite_service/network_controlled_example.json`; это
иллюстрация формата, а не предписанный сценарий. Параметры описаны в
`docs/EXPERIMENT_KIT_RU.md` и `plan --help`.

Для отдельного плана абляций в той же команде задайте `--suite ablations`
и `--methods finite_service no_ucb no_service_credit no_planned_reserve
no_targeted_probes no_dual_prices`. Создайте новый каталог, затем freeze.

## 8–11. tmux, прогресс, остановка, продолжение

Сначала задайте RUN и SESSION в текущей консоли, если открыли новую вкладку.
Все длинные серии идут по одной, со штатным лимитом потоков BLAS.

```bash
read -r -p 'Каталог замороженной серии: ' RUN
read -r -p 'Новое имя tmux session: ' SESSION
printf -v CMD 'cd %q && ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m adaptive_planning.experiment_kit run --out %q > %q 2>&1' \
  /opt/research/ocp-fl-pd-linucb "$RUN" "$RUN/run.log"
tmux new-session -d -s "$SESSION" "$CMD"
.venv/bin/python -m adaptive_planning.experiment_kit progress --out "$RUN"
tail -f "$RUN/run.log"
```

В другой консоли после ввода того же RUN:

```bash
.venv/bin/python -m adaptive_planning.experiment_kit stop --out "$RUN"
```

Дождитесь выхода текущего процесса; `execution.json` должен стать stopped.
Ctrl+C/SIGTERM также завершают текущий раунд. Не применяйте SIGKILL.
Для продолжения создайте новую tmux session; log открывается на дополнение:

```bash
read -r -p 'Новое имя tmux session для resume: ' SESSION
printf -v CMD 'cd %q && ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m adaptive_planning.experiment_kit run --out %q --resume >> %q 2>&1' \
  /opt/research/ocp-fl-pd-linucb "$RUN" "$RUN/run.log"
tmux new-session -d -s "$SESSION" "$CMD"
```

## 12–15. Полнота, технический аудит, raw export, Draft Release

После завершения либо корректной остановки:

```bash
.venv/bin/python -m adaptive_planning.experiment_kit complete --out "$RUN"
.venv/bin/python -m adaptive_planning.experiment_kit audit --out "$RUN"
```

`complete` возвращает exit 2 для неполной серии. Для аудита правильно
остановленной неполной серии: `audit --out "$RUN" --allow-partial`.
Аудит не исключает отрицательные Y и не создаёт сравнительных таблиц.

```bash
read -r -p 'Новый каталог экспорта вне RUN: ' EXPORT
.venv/bin/python -m adaptive_planning.experiment_kit export --out "$RUN" --dest "$EXPORT"
sha256sum "$EXPORT/raw_archive.zip"
gh auth status
read -r -p 'Новый отдельный тег архива данных: ' DATA_TAG
.venv/bin/python -m adaptive_planning.experiment_kit upload \
  --archive "$EXPORT/raw_archive.zip" --tag "$DATA_TAG" \
  --title 'Raw OCP-FL experiment data'
```

Upload создаёт только **новый Draft Release**, связанный с текущим commit;
существующие релизы, assets и тег кода не перезаписываются. Для доступа `gh`
используйте существующую авторизацию; при её отсутствии оператор выполняет
`gh auth login` сам. Переносить токен в файл плана или журнал не нужно.

# Команды оператора: отдельный стенд, только после текущей очереди

Никакая команда ниже не обновляет `/opt/research/ocp-fl-pd-linucb`.
Новый checkout: `/opt/research/ocp-crypto-benchmark`; отдельный venv, результаты,
криптографические состояния и процессы. Существующие SSH identities и
known_hosts используются без замены. Новые публичные порты/TLS не нужны:
удалённые клиенты работают через отдельные SSH stdio-сессии.

**Не выполнять развёртывание/запуск, пока текущая облачная очередь не закончена.**
Флаг `--queue-drained` — явное подтверждение оператора, а не автоматическая
проверка внешнего scheduler. При подготовке комплекта SSH на Timeweb не делался.

## 1. Установить рядом со старым проектом

После завершения очереди выполните на **каждом из трёх серверов** через его
браузерную консоль. Здесь не используются git switch/reset/clean в старом
проекте, переустановка старых зависимостей, генерация новых SSH-ключей или
остановка существующих сервисов.

```bash
read -r -p 'Очередь на всех трёх серверах полностью закончена? Введите DONE: ' ACK
test "$ACK" = DONE || exit 1
test ! -e /opt/research/ocp-crypto-benchmark || { echo 'Каталог уже существует; сохранить его и выбрать новый путь'; exit 1; }
git clone --single-branch --branch research/crypto-protocol-bench-2026-11-30 \
  https://github.com/Marypvlva/ocp-fl-pd-linucb.git /opt/research/ocp-crypto-benchmark
cd /opt/research/ocp-crypto-benchmark
/opt/research/ocp-fl-pd-linucb/.venv/bin/python -m venv .venv
.venv/bin/python -m pip install -r crypto_bench/requirements.txt \
  -c crypto_bench/validation/ubuntu_runtime_constraints.txt
.venv/bin/python -c 'import platform; from crypto_bench.wire import runtime_versions,source_hashes; print(platform.platform(),runtime_versions()); print(source_hashes())'
git status --short
```

Если Python 3.13.7 доступен отдельно, можно использовать `python3.13 -m venv`.
Старый interpreter выше только создаёт новый venv; старое окружение не
модифицируется. Уровни Python/dependencies должны совпадать на трёх узлах;
клиентский init сравнивает их с координатором и прекращает запуск при различии.

Координатор: 77.233.212.217; два worker: 194.87.130.82 и 5.129.237.53.
`placement_timeweb_AFTER_QUEUE.json` размещает по два логических клиента на
worker A/B. При другом пути к имеющемуся SSH identity отредактируйте **копию**
placement до создания плана. Приватные ключи не помещайте в results.

## 2. Сверить версии и выполнить короткие технические тесты

На координаторе, уже после DONE:

```bash
cd /opt/research/ocp-crypto-benchmark
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m crypto_bench sources
.venv/bin/python -m crypto_bench artifact-check
git fetch origin tag v0.10.0-rc.1
.venv/bin/python -m unittest discover -s crypto_bench/tests -v
```

Это локальные TCP-процессы на координаторе, не подключение старого FL runner.
Для минимального распределённого smoke используйте небольшой synthetic
fixture; он не выдаётся за исходные MLP gradients:

```bash
.venv/bin/python -m crypto_bench fixture --kind synthetic --dimension 32 \
  --seed 20261130 --out work/crypto_smoke_updates.npy
.venv/bin/python -m crypto_bench plan --out work/crypto_cloud_smoke_01 \
  --fixture work/crypto_smoke_updates.npy --scenarios honest tamper_aggregate \
  --placement crypto_bench/configs/placement_timeweb_AFTER_QUEUE.json
.venv/bin/python -m crypto_bench verify --out work/crypto_cloud_smoke_01
.venv/bin/python -m crypto_bench run --out work/crypto_cloud_smoke_01 --queue-drained
.venv/bin/python -m crypto_bench audit --out work/crypto_cloud_smoke_01
```

`worker_limited.sh` использует один разрешённый CPU и RLIMIT_AS=700 MiB на
клиента. Два клиента на worker разделяют один CPU и вместе не могут занять
более 1 400 MiB адресного пространства, оставляя запас ОС/SSH. Недостаток
памяти приводит к реальной ошибке/EOF и отрицательной записи, не к имитации
успеха. Для другого лимита создавайте явно названный новый resource profile;
не смешивайте такие записи с исходным профилем.

## 3. Общие 38 410-координатные входы

Готовый immutable fixture находится в `crypto_bench/validation/reference_updates.npy`,
рядом SHA и provenance. Он загружается непосредственно; обучения/PyTorch
во время криптографического раунда нет. Проверка:

```bash
.venv/bin/python -c 'from crypto_bench.fixtures import load; x,m=load("crypto_bench/validation/reference_updates.npy"); print(x.shape,m["sha256"],m["provenance"])'
```

Для другого seed или IID/non-IID создайте файл **один раз**, затем используйте
его для обоих протоколов. Это требует дополнительных зависимостей генератора:

```bash
.venv/bin/python -m pip install -r crypto_bench/fixture-requirements.txt \
  -c crypto_bench/validation/ubuntu_runtime_constraints.txt
.venv/bin/python -m crypto_bench fixture --kind ocp-gradient --dimension 38410 \
  --partition non_iid --seed 20261201 --out work/new_common_updates.npy
```

Генератор использует неизменённые helpers MLP/training из frozen checkout.
После установки generator dependencies синхронизируйте именно новые venv
трёх benchmark-узлов до совпадающих версий, если будете запускать тот же
coordinator interpreter. Для готового fixture эти зависимости не нужны.
Ни fixture, ни генератор не меняют service-credit контроллер.

## 4. Выбрать и заморозить план

Ниже стандартные технические сценарии: обычный aggregate, подмена одной
координаты, потеря одного клиента до upload, после upload, потеря двух клиентов
с недостижением quorum. Все используют одинаковые входы и настройки для
обоих baseline. Оператор может перечислить подмножество и repeats.

```bash
RUN=work/crypto_common_38410_01
.venv/bin/python -m crypto_bench plan --out "$RUN" \
  --fixture crypto_bench/validation/reference_updates.npy \
  --protocols verifl2022 lightverifl_layer --threshold 3 --repeats 1 \
  --scenarios honest tamper_aggregate drop_before_upload drop_after_upload insufficient_quorum \
  --network-json crypto_bench/configs/network_natural.json \
  --placement crypto_bench/configs/placement_timeweb_AFTER_QUEUE.json
.venv/bin/python -m crypto_bench verify --out "$RUN"
sha256sum "$RUN/plan.json"
cat "$RUN/plan.sha256"
```

`plan` сразу замораживает настройки, jobs, входы, source/dependency hashes и
пишет `plan.sha256`; отдельного незафиксированного промежуточного плана нет.
Изменение параметров требует нового каталога. Для controlled режима используйте
свою копию `network_controlled_example.json`: codec none/zlib1, timeout,
четыре bandwidth caps и четыре one-way software delays. Это pacing реальных
записей в транспорт, а не post-hoc добавка к криптографическому времени.
Пример параметров не является рекомендацией условий ради победы протокола.
Для статических границ frozen OCP примера доступны `network_ocp_fixed_low.json`
и `network_ocp_fixed_high.json`; их происхождение и несовпадение с полной
stochastic trace пояснены в REPORT_RU. Оба метода должны получать один и тот
же профиль в одном плане. Timeout при необходимости задаётся до заморозки.

## 5. Запуск tmux, progress, безопасная остановка, продолжение

```bash
SESSION=crypto-bench-01
printf -v CMD 'cd %q && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -m crypto_bench run --out %q --queue-drained > %q 2>&1' \
  /opt/research/ocp-crypto-benchmark "$RUN" "$RUN/run.log"
tmux new-session -d -s "$SESSION" "$CMD"
.venv/bin/python -m crypto_bench progress --out "$RUN"
tail -f "$RUN/run.log"
```

В другой консоли задайте тот же RUN, затем:

```bash
.venv/bin/python -m crypto_bench stop --out "$RUN"
```

Остановка — после текущего complete case, не посреди криптографического
протокола. Перед продолжением дождитесь выхода предыдущего runner:

```bash
.venv/bin/python -m crypto_bench run --out "$RUN" --resume --queue-drained
```

Completed cases не повторяются. Для незавершённого после SIGKILL/OOM case
автоматический retry/перезапись запрещены: сохранить каталог, исследовать
отказ, создать отдельную новую серию. Не применять pkill к старому FL runner.

## 6. Аудит и raw export

```bash
.venv/bin/python -m crypto_bench audit --out "$RUN"
.venv/bin/python -m crypto_bench export --out "$RUN" --dest work/crypto_export_38410_01
sha256sum work/crypto_export_38410_01/raw.zip
```

Экспорт содержит JSON, JSONL, CSV и архив всех входов, сообщений, blob payloads,
ошибок и отрицательных verdict с SHA-256. Каталог экспорта должен быть вне RUN.
Сравнивайте отдельно protocol acceptance, full-roster acceptance и точность
относительно evaluator. Проверочный LightVeriFL без SecAgg и исправленный
VeriFL с маскированием имеют разные guarantees; их нельзя ранжировать как
взаимозаменяемые защищённые FL-системы по одному числу времени/байтов.

## 7. Повторить Ubuntu resource smoke отдельно от действующего стенда

Только на свободном Ubuntu 24.04, в новом checkout, после установки нового
venv и при отсутствии работы в создаваемом каталоге:

```bash
.venv/bin/python -m crypto_bench plan --out work/ubuntu_1cpu_2gib_01 \
  --fixture crypto_bench/validation/reference_updates.npy --scenarios honest
sudo systemd-run --scope --collect -p CPUQuota=100% -p MemoryMax=2G -p MemorySwapMax=0 \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PWD/.venv/bin/python" -u -m crypto_bench run --out work/ubuntu_1cpu_2gib_01
.venv/bin/python -m crypto_bench audit --out work/ubuntu_1cpu_2gib_01
.venv/bin/python -m crypto_bench export --out work/ubuntu_1cpu_2gib_01 \
  --dest work/ubuntu_resource_export_01
```

Это общий CPU/memory cgroup для coordinator и четырёх клиентов. Конкретный
успешный CI и его raw data записаны в `validation/ubuntu_ci.json`.
Обычные локальные unit tests требуют разрешённого loopback socket bind.
Ограниченная песочница может запретить TCP до начала криптографических стадий;
такой отказ среды нужно сохранить отдельно и повторять в новом каталоге.

## 8. PoL-BFL: только опциональный авторский Groth16 micro

Этот маршрут не требуется для основных двух baseline. Отдельная сборочная
машина подготавливает авторский sampled-SGD circuit по его документации,
проверенные CRS, WASM/zkey/vkey. Не используйте заведомо известный toxic waste
для формальных сравнений. Не называйте маленький circuit доказательством
полного MLP или aggregate verification.

```bash
git clone https://github.com/weixiubo/PoL-BFL.git work/PoL-BFL-author
git -C work/PoL-BFL-author checkout --detach b6667a6dc73b942cd420c0afd6caeec941801604
```

Node/snarkjs устанавливаются отдельно в этом авторском checkout по его
toolchain lock. Для собранных артефактов создайте manifest следующей структуры,
заменив PATH и SHA256 на проверенные значения:

```json
{
  "upstream_commit":"b6667a6dc73b942cd420c0afd6caeec941801604",
  "classification":"sampled_sgd_micro",
  "artifacts":{
    "wasm":{"path":"PATH","sha256":"SHA256"},
    "zkey":{"path":"PATH","sha256":"SHA256"},
    "vkey":{"path":"PATH","sha256":"SHA256"}
  }
}
```

```bash
.venv/bin/python -m crypto_bench polbfl-micro \
  --author-root work/PoL-BFL-author --artifacts work/polbfl_artifacts.json \
  --input work/sampled_sgd_input.json --out work/polbfl_micro_01
```

Adapter проверяет pinned source commit, artifact SHA и snarkjs 0.7.5,
затем выполняет настоящее witness/prove/verify и изменение public signal.
Оператору нужно подтвердить воспроизводимую сборку именно авторского circuit:
сам по себе предоставленный SHA не доказывает происхождение WASM.
Для отсутствующих артефактов/ошибки/таймаута нет синтетических timings.
Полный PoL-BFL стек, consensus, обучение и GPU proving этим не воспроизводятся.

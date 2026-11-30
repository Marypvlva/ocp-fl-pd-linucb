# Отдельный криптографический benchmark

Этот каталог не меняет `adaptive_planning/`, контроллер `v0.10.0-rc.1`, его
параметры, исходные теги и действующий стенд. Запускается самостоятельным
`python -m crypto_bench`. В основной серии доступны:

* `verifl2022`: экспериментальная clean-room реализация исправленного
  commit–publish–unmask протокола, Figures 2/3 ePrint 2022/1073, batch=1.
* `lightverifl_layer`: адаптация проверочного слоя LightVeriFL: P-256
  homomorphic hash и one-shot восстановление суммы кодированных масок.
  Это не полная композиция LightVeriFL с SecAgg и не гарантия приватности.

Оба варианта выполняют реальные операции P-256, X25519, Ed25519, AES-GCM,
SHA-256/SHAKE. Стоимость криптографии не заменяется задержками или формулами.
Оригинальная настройка генераторов из авторского LightVeriFL-артефакта
отдельно проверяется `artifact-check`; она не используется основными методами.

Источники/лицензии/доступность всех шести кандидатов — `upstream.lock.json`.
Хеши проверенных авторских файлов — `upstream_audit/source_files.json`.
Подробный отчёт и границы сравнения: `REPORT_RU.md`.
Команды после завершения облачной очереди: `RUNBOOK_RU.md`.

## Минимальный локальный запуск

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r crypto_bench/requirements.txt
.venv/bin/python -m crypto_bench sources
.venv/bin/python -m crypto_bench plan --fixture crypto_bench/validation/reference_updates.npy \
  --out work/crypto_series_01 --scenarios honest tamper_aggregate drop_before_upload drop_after_upload insufficient_quorum
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m crypto_bench run --out work/crypto_series_01
.venv/bin/python -m crypto_bench audit --out work/crypto_series_01
.venv/bin/python -m crypto_bench export --out work/crypto_series_01 --dest work/crypto_export_01
```

Каждый case — четыре отдельных процесса. Локально используется настоящий TCP
loopback, удалённо — отдельные SSH-процессы. Pacing замедляет настоящие записи
кадров в транспорт; криптографические операции и их время остаются реальными.

Выполнение SSH требует `--queue-drained` и отдельного каталога
`/opt/research/ocp-crypto-benchmark*`. Без флага соединения не открываются.
Старый `/opt/research/ocp-fl-pd-linucb` запрещён как remote working directory.

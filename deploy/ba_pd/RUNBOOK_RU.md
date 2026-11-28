# BA-PD-LinUCB: запуск через браузерную консоль Timeweb

Команды выполняет пользователь на существующем координаторе. Автоматического
запуска платной серии при публикации, подготовке плана или импорте нет.
Новые серверы/пополнение не нужны. Старые results, ветки и теги не удаляются.
Используются те же 1 vCPU/2 ГБ и путь `/opt/research/ocp-fl-pd-linucb`.

Локальный результат релиза — **NO-GO для платной серии ради подтверждения
преимущества BA**. Следующие команды подготовлены для явного решения
оператора проверить распределённую среду. Четвёртый контроль — `reactive`.
Подготовка не запускает измерения; команды `smoke` и `run` запускают их.

## 1. Обновить координатор и worker

В браузерной консоли **77.233.212.217**:

```sh
cd /opt/research/ocp-fl-pd-linucb
git status --short
git fetch origin tag v0.9.0-rc.1
git switch --detach v0.9.0-rc.1
export ADAPTIVE_CLOCK=wall
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
.venv/bin/python -V
.venv/bin/python deploy/ba_pd/manage.py prepare
.venv/bin/python deploy/ba_pd/manage.py check
```

`prepare` обновляет два worker до этого же тега через существующий SSH,
создаёт отдельный TLS-state BA и копирует **публичный CA**, не приватный ключ.
При tracked-изменениях Git остановится, а не сотрёт их. Ключ SSH берётся
из прежнего `deploy/timeweb/state/coordinator_key`, если он есть; иначе
используется стандартный настроенный SSH. Host keys не принимаются заново.
Нет переустановки зависимостей: NumPy/SciPy/sklearn/web3 уже входят в проект.

Размещение: w0,w1,e1 на **194.87.130.82**; w2,w3,e3 на **5.129.237.53**;
координатор,e0,e2 на первом сервере. Это восемь логических ролей на трёх
общих CPU/NIC, не независимые маршруты. BLAS ограничен одним потоком.
Нужны прежние TCP 9443 и 23000–23019 между участниками. Старый активный
эксперимент должен закончиться до нового владельца порта 9443.
Chrony должен показывать Normal и расхождение не более 5 мс.
`check` отклоняет несовпадение исходников/версии, свободный диск менее
0,5 GiB и несинхронизированные часы на любой из трёх машин.

## 2. Получить комплект и выполнить два проверочных раунда

```sh
curl -fL https://github.com/Marypvlva/ocp-fl-pd-linucb/releases/download/v0.9.0-rc.1/BA_PD_cloud_kit_v0.9.0-rc.1.zip -o /tmp/BA_PD_cloud_kit.zip
mkdir -p research/ba_pd/cloud_kit/v0.9.0-rc.1
unzip -n /tmp/BA_PD_cloud_kit.zip -d research/ba_pd/cloud_kit/v0.9.0-rc.1
.venv/bin/python deploy/ba_pd/manage.py smoke --out results/ba_cloud_smoke_01
```

Здесь впервые реально запускается распределённое исполнение. Smoke использует
P, hidden=512, два раунда, огромный диагностический лимит, исходные проверки
и общий lossless-кодек. Он проверяет обновление/связь, не эффективность BA.
При ошибке сохранить каталог и прочитать причину; его не следует считать
успешным эпизодом или бездумно перезаписывать. Занятый каталог требует нового
имени либо корректного `run --resume` для того же замороженного плана.

## 3. Cloud Pilot: заморозить и запустить

Базовый объём: **4 политики × 2 новых seed × 60 раундов = 480 раундов**,
8 эпизодов, non-IID, один содержательный режим с активным B. BA_PD, PD,
BA_greedy и сильный четвёртый контроль. По локальным результатам выбирается
`reactive` либо `LP`; оба уже проверены локально. Это выбор более сильного
контроля, не настройка BA на облачные тестовые ответы.

```sh
.venv/bin/python deploy/ba_pd/manage.py pilot-plan --calibration research/ba_pd/cloud_kit/v0.9.0-rc.1/calibration --smoke results/ba_cloud_smoke_01 --control reactive --out results/ba_cloud_pilot_01
cat results/ba_cloud_pilot_01/resource_estimate.json
cat results/ba_cloud_pilot_01/plan.json
tmux new-session -d -s ba-pilot 'cd /opt/research/ocp-fl-pd-linucb && ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m adaptive_planning.ba_study run --out results/ba_cloud_pilot_01 --max-minutes 60 > results/ba_cloud_pilot_01/run.log 2>&1'
```

Если локальная итоговая рекомендация указала LP как более сильный контроль,
в единственной строке создания плана следует использовать `--control LP`.
Точный выбранный вариант продублирован в итоговом отчёте релиза.
`plan.json` включает источники, общий warm-start, семена, бюджет, профили
и хеш плана. После заморозки его не редактируют. Подготовка плана не запускает
серверы. Порог `--max-minutes` проверяется между эпизодами; для быстрой
остановки после текущего раунда есть следующая команда.

В `resource_estimate.json` время получается из реального cloud-smoke,
480 раундов и запаса старта процессов. Два smoke-раунда не оценивают хвосты
точно; указан и дополнительный консервативный запас. Локальную длительность
нельзя выдавать за уже измеренную на 1 vCPU Ubuntu.

## 4. Наблюдать, корректно остановить и продолжить

```sh
tail -f results/ba_cloud_pilot_01/run.log
tmux attach-session -t ba-pilot
```

В tmux отсоединение: Ctrl+B, затем D. Команда остановки в другой консоли:

```sh
.venv/bin/python -m adaptive_planning.ba_study stop --out results/ba_cloud_pilot_01
```

Исполнитель заканчивает текущий раунд, закрывает резервы, сохраняет модель,
журнал, segment цепочки и checkpoint. Возобновление в новой tmux-сессии:

```sh
tmux new-session -d -s ba-resume 'cd /opt/research/ocp-fl-pd-linucb && ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m adaptive_planning.ba_study run --out results/ba_cloud_pilot_01 --resume --max-minutes 60 >> results/ba_cloud_pilot_01/run.log 2>&1'
```

Завершённые эпизоды пропускаются. Незавершённый восстанавливается только
с согласованными journal/checkpoint/model и settled Ledger. OCP-история
локальной EVM воспроизводится с теми же составами/хешами; старые сертификаты
не заменяются, новые строки относятся к новому проверяемому chain segment.
Это восстановление исследовательской PyEVM, не протокол production-reorg.
При жёстком kill/неизвестном резерве или расходе без journal автоматическое
продолжение запрещено, данные остаются для аудита. Kill -9 не является
командой корректной остановки.

## 5. Анализ и аудит

```sh
.venv/bin/python -m adaptive_planning.ba_study summarize --out results/ba_cloud_pilot_01
.venv/bin/python deploy/ba_pd/audit.py --out results/ba_cloud_pilot_01
cat results/ba_cloud_pilot_01/decision.json
```

Получаются episodes/policies/paired/matched_quality.csv и analysis/decision JSON.
Аудит сопоставляет отправленные байты с Ledger, проверяет сертификаты,
составы, действия и очереди. Метрики строятся по seed-блокам. Неполная серия
имеет `complete=false`; summarize возвращает код 2. Граница B — round>0
FL-кадры; HTTPS и wire overhead не замаскированы под ту же квоту.

## 6. Cloud Confirmation — только после перспективного пилота

```sh
.venv/bin/python deploy/ba_pd/manage.py confirmation-plan --pilot results/ba_cloud_pilot_01 --out results/ba_cloud_confirmation_01
cat results/ba_cloud_confirmation_01/plan.json
```

При NO-GO команда не создаёт расширенную серию. При GO выбирается сильнейший
пилотный контроль, используются новые seed 934101+, 80 раундов и число блоков
из парного SD для δ=5 п.п.: ceil[((1,96+0,84)sd/0,05)²], минимум четыре.
При потребности более 24 блоков серия не обрезается до удобного объёма:
сначала требуется оценка доступного ресурса. Два пилотных блока дают
нестабильный SD, нормальная формула — планировочное приближение, не гарантия
80%-мощности. Запуск выполняется той же `ba_study run` в отдельной tmux-сессии
лишь после просмотра объёма и времени. Автоматического запуска нет.

## 7. Архив и GitHub Draft Release

```sh
.venv/bin/python deploy/ba_pd/manage.py export --out results/ba_cloud_pilot_01 --zip ba_cloud_pilot_01.results.zip
```

При доступном gh и авторизованном аккаунте владельца можно добавить
`--draft-tag ba-cloud-pilot-2026-11-28-01` к этой команде. Она создаёт
**новый Draft Release**, не заменяет основной prerelease/старые теги.
В экспорт попадают измерения, план, checkpoint-модель и Ledger; TLS-ключи,
сертификаты/настройки с приватным state и WAL/SHM исключены. Байтовые записи
Ledger не содержат ключей HTTPS: их существование ограничено launcher/процессами.
Перед созданием архива повторно выполняется аудит; неполная серия не
выдаётся за финальный экспорт. Незавершённый каталог остаётся на диске.

Для диагностики без загрузки: `sha256sum ba_cloud_pilot_01.results.zip`.
Логи и исходные каталоги на серверах после экспорта сохраняются.

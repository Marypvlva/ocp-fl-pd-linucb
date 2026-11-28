# BA-PD-LinUCB — воспроизведение нового этапа

Математика и ограничения: `docs/ba_pd/MATH_RU.md`.
Протокол: `docs/ba_pd/LOCAL_PROTOCOL_RU.md`.
Численные результаты и решение NO-GO: `docs/ba_pd/RESULTS_RU.md`.
Команды оператора трёх серверов: `deploy/ba_pd/RUNBOOK_RU.md`.

`local_results/` содержит замороженный план, агрегаты, парные разности,
диагностические сравнения качества и аудит 480 сравнительных раундов.
Полные JSONL, модели, SQLite Ledger и точные исходники каждой серии —
в release-архиве `BA_PD_local_results_v0.9.0-rc.1.zip`.
Калибровка для облачного warm-start — в `BA_PD_cloud_kit_v0.9.0-rc.1.zip`.
Ни один архив не объявляется облачными измерениями.

Воспроизведение графиков из распакованного полного архива:

```sh
python research/ba_pd/figures.py --data PATH/data/comparison_01 --out PATH/figures
python deploy/ba_pd/audit.py --out PATH/data/comparison_01
```

Для нового локального исполнения сначала заморозить собственный каталог:

```sh
python -m adaptive_planning.ba_study calibration-plan --refined --out results/ba_calibration_new
ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m adaptive_planning.ba_study run --out results/ba_calibration_new
python -m adaptive_planning.ba_study plan --calibration results/ba_calibration_new --out results/ba_comparison_new
ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m adaptive_planning.ba_study run --out results/ba_comparison_new
```

Это новые измерения с новой точной длительностью и байтами заголовков,
а не побайтовое повторение старых физических TCP-запусков. Старый `plan.json`
не редактируют и не переисполняют изменённым кодом; его исторические исходники
сохранены в `source_snapshot.zip` соответствующей серии.

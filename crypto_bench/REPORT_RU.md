# Технический отчёт: криптографические baseline

Дата проверки источников: 30 ноября 2026. База репозитория:
`v0.10.0-rc.1`, `c12d3cc9447b5d0ee72363cefb769e97d822c8df`.
Отдельная ветка: `research/crypto-protocol-bench-2026-11-30`.

## Результат и точная классификация

Подготовлены **два самостоятельно запускаемых научно мотивированных
криптографических baseline**. Оба используют настоящую криптографию в четырёх
раздельных клиентских процессах. Полных авторских реплик опубликованных
end-to-end FL-систем в комплекте **нет**. Этот статус не скрывается:

| ID | Реализованный объём | Категория |
|---|---|---|
| `verifl2022` | Исправленный commit–publish–unmask поток, секретное разделение, согласование транскрипта, проверка masked aggregate и снятие масок; batch=1 | Clean-room экспериментальная реализация ядра исправленного протокола с явно выбранными примитивами и транспортом. Не авторский JNI-код и не независимо доказанная malicious-security реализация |
| `lightverifl_layer` | Homomorphic hash, кодирование групповых масок, аутентифицированные суммы долей и их one-shot восстановление, проверка агрегата | Адаптация проверочного слоя LightVeriFL. **Не** полная композиция с SecAgg, **не** гарантия конфиденциальности индивидуальных обновлений и **не** защита от произвольных злонамеренных клиентов |
| `polbfl-micro` | Реальные witness/prove/verify Groth16 для предоставленного авторского sampled-SGD circuit, проверка изменения public signal | Опциональный микробенчмарк; требует настоящих собранных артефактов. Он не доказывает агрегацию 38 410 координат, не входит в два основных baseline и без артефактов не выдаёт чисел |

Поэтому результаты проверочного слоя LightVeriFL нельзя объявлять
результатами полноценного privacy-preserving FL-протокола. В частности,
немаскированные значения лучше сжимаются, чем равномерно маскированные:
различие байтов в этих двух режимах не доказывает преимущество схемы при
одинаковых гарантиях приватности. Победитель не выбирался.

## Проверенные первоисточники, код и лицензии

| Кандидат | Оригинальная публикация | Авторский код / доступность | Лицензия и практическое ограничение |
|---|---|---|---|
| VerifyNet | [Xu et al., TIFS 15:911–926](https://doi.org/10.1109/TIFS.2019.2929409), [университетская запись](https://digitalcommons.memphis.edu/facpubs/3329/) | Авторский репозиторий не найден в проверенных первичных записях и поиске GitHub. Одноимённые несвязанные проекты не подставлялись | Код/лицензия/сборка не подтверждены. Это результат ограниченного поиска, а не доказательство отсутствия исходников в мире |
| VeriFL | [Guo et al., TIFS 16:1736–1751](https://doi.org/10.1109/TIFS.2020.3043139), [авторская копия](https://changyudong.site/assets/pdf/TIFS_20.pdf) | [ErwinSCat/VeriFL](https://github.com/ErwinSCat/VeriFL), commit `8235a873ae37512ecfe9e770d7d8c97e49cbb4f0` | Общего LICENSE не найдено. Старый Java/JNI/C++ benchmark: Java 8, GCC 7.4, CMake 3.15.3; README показывает 8 GiB heap. Это пример запуска, не доказанная минимальная потребность для N=4. Его код не перенесён в комплект |
| LightVeriFL | [Buyukates et al., JSAIT 2024](https://doi.org/10.1109/JSAIT.2024.3391849), [авторская страница с workshop-версией](https://bbuyukates.github.io/publication.html), [erratum](https://doi.org/10.1109/JSAIT.2024.3413928) | [bbuyukates/LightVeriFL-fast](https://github.com/bbuyukates/LightVeriFL-fast), commit `b4e2ca61a38adf94479afb07268290bfd17b6e0a` | Unlicense. Авторский артефакт 2022: mpi4py/OpenMPI, NumPy, модифицированный fastecdsa/GMP. Наш вариант использует PyCryptodome P-256, не требует MPI/GMP. Не заявляется дословное воспроизведение журнальной версии/erratum 2024 |
| VerifBFL | [Bellachia et al., arXiv:2501.04319 / NOMS 2025](https://arxiv.org/abs/2501.04319) | [Ссылка на код из университетского объявления автора](https://www.greyc.fr/event/amine-bouchiha-vers-un-apprentissage-federe-decentralise-fiable-et-evolutif/): `Ayoub-46/VerifBFL`. GitHub/API вернули HTTP 404 | Исходники и лицензия не проверяемы; 404 может означать приватный или удалённый репозиторий. Nova IVC, blockchain/oracle/IPFS из статьи не подменяются обычным sum circuit |
| zkFL | [Wang et al., arXiv:2310.02554](https://arxiv.org/abs/2310.02554), проверены [v3](https://arxiv.org/html/2310.02554v3) и последняя [v5, 21 июля 2025](https://arxiv.org/html/2310.02554v5) | Ссылки статьи ведут к arkworks, curve25519-dalek, Halo2, но авторский prototype не найден | Rust/Halo2/Pedersen/PyTorch; опубликованные опыты используют Tesla T4/16 GB. Это не доказательство невозможности CPU-версии, однако без авторского circuit нечего квалифицировать. Не смешивается с другой статьёй TNSE 2025 с названием zkFL |
| PoL-BFL | [Wei et al., KDD 2026](https://doi.org/10.1145/3770855.3817739), [запись издателя](https://crossmark.crossref.org/dialog/?doi=10.1145/3770855.3817739) | [weixiubo/PoL-BFL](https://github.com/weixiubo/PoL-BFL), commit `b6667a6dc73b942cd420c0afd6caeec941801604` | MIT, отдельные лицензии зависимостей. Python 3.13/PyTorch, Node 24, Circom 2.2.2, snarkjs 0.7.5, Ganache. snarkjs — GPL-3.0. Полный стек и sampled-SGD proof отличаются от aggregate-verification задачи |

Машинная фиксация: `upstream.lock.json`; хеши проверенных файлов трёх
репозиториев: `upstream_audit/source_files.json`; дополнительная проверка zkFL v5 —
`upstream_audit/availability_supplement.json`. Эти авторские checkout
использовались для чтения, не объявляются выполненными FL-экспериментами.

## VeriFL: исправление 2022 года

[Авторское исправление, ePrint 2022/1073](https://eprint.iacr.org/2022/1073)
устраняет раскрытие детерминированных хешей исходных низкоэнтропийных
обновлений: хешируется **masked input**, aggregate публикуется до открытия
seed commitments, затем выполняется unmasking. Открытую
[копию текста](https://opencryptology.org/2022/1073/versions/20240114T061334Z.pdf)
сверили с потоками Figures 2/3.

Последний commit авторского GitHub меняет только README; он ссылается на
исправление, но сам по себе не подтверждает обновление JNI-реализации.
Поэтому старый артефакт не называется исправленным baseline.

Наша реализация использует две независимые X25519-пары на участника,
Ed25519-подписи этапов, AES-GCM для клиентских долей, SHA-256 commitments
и Shamir 3-of-4. LHH работает в группе P-256; поле обновлений — её prime order q.
Маски расширяются SHAKE256 с 384-битным reduction на координату.
Shamir использует отдельное поле 2^521−1 для точного хранения 32-байтовых seeds.
Политика N=4 требует t≥3; t=2 отклоняется. Сообщения дополнительно привязаны
к protocol/session/fixture/dimension. Sync-подпись связывает также digest
опубликованного вектора. Batch=1 не воспроизводит межраундовую амортизацию.

Схема стадий в `client.py`: signed keys → commitments/encrypted shares →
masked vector + signed LHH → подписанный общий transcript → открытия или
восстановление seeds → локальный unmask → LHH-проверка. Открытие до публикации
запрещено state machine. Корректность местного обучения, range proofs,
защита от poisoning и production PKI не заявляются. Автоматические тесты
не заменяют независимый криптографический аудит реализации/доказательства.

## LightVeriFL: допустимый объём адаптации

Сохранён механизм one-shot восстановления суммы кодированных групповых
масок: каждый клиент раздаёт AEAD-защищённые оценки полинома степени t−1
в P-256, загрузившие обновления определяют общий набор, surviving holders
подписывают суммы своих оценок. Из t согласованных подписанных сумм
восстанавливается aggregate mask, далее проверяется групповой хеш агрегата.

Отличия от полной статьи существенны: нет SecAgg-потока сокрытия обновлений;
вместо притязания на полный homomorphic commitment используется аутентификация
транскриптов и recovery shares; произвольные злонамеренные клиенты не покрыты.
Кодирование представлено полиномом, а не авторским Lagrange matrix API.
Обработка upload dropout и транспортные подписи явно относятся к адаптации.

В изученном авторском `EC.py` генераторы задаются как `alpha[j]*G`, а alpha
передаётся участникам. Для такого setup известны линейные отношения.
`artifact-check` выполняет настоящий P-256 тест: для alpha=(1,2) разные векторы
(3,4) и (5,3) имеют один хеш. Это проверка конкретной настройки артефакта,
**не** запуск его MPI-протокола и **не** объявление всей статьи взломанной.
Основные baseline используют независимо выводимые hash-to-P-256 точки без
публикации их дискретных логарифмов. Использован try-and-increment в группе
cofactor one; соответствие RFC 9380 не заявляется.

## Сопоставимость и границы измерения

Общий fixture: четыре signed-int64 обновления по **38 410** координат.
Сгенерирован из неизменённой MLP hidden=512, learning_rate=.0625 и функции
gradient из `v0.10.0-rc.1`; Q_SCALE=1 000 000. Файл и каждая строка имеют SHA-256.
Один и тот же файл используется во всех протоколах/сценариях, без повторного
подбора данных. В базовом fixture четыре data contributors.

**Это не тот же раунд, что OCP N=4,k=2:** здесь комитет и входной набор имеют
четыре участника; исправленному VeriFL нужен quorum≥3. Полноценное сравнение
с k=2 требует заранее согласованной общей задачи/роли дополнительных
помощников, а не уменьшения threshold ради успешного baseline. Нет OCP
ceremony, blockchain, обучения между раундами, edge recovery или PD-controller
в измеряемом цикле. Авторский алгоритм не запускался и не менялся.

Один case — один криптографический aggregation round. Измеряются:

* setup, генерация LHH/verification evidence, проверка, маскирование/unmask,
  aggregation, recovery, этапы RPC и полный round wall time;
* CPU/wall и peak RSS каждого процесса, фактические байты application frames;
* included/verifier sets, изменённый aggregate, реальный disconnect и его EOF,
  protocol verdict, отдельный full-roster verdict и evaluator truth digest.

`application_bytes` включает реально отправленные framed RPC и измерительные
обёртки, с выбранным lossless codec. Это **не** оценка SSH/TCP/IP wire overhead
и **не** тот же счётчик, что FL-only Ledger OCP. Setup с передачей fixture
показывается отдельно. В недошедших до final случаях остаются реальные
phase CPU/wall; невычисленные отдельные метрики не заменяются нулями.

Crypto randomness берётся из CSPRNG, не из опубликованного seed данных.
Воспроизводимы входы, версии, структура и проверки, но не идентичные ключи,
байты случайных proofs, WAN jitter или время исполнения. PKI-распределение
в benchmark доверенное; evaluator знает диагностический fixture, но его
эталонная сумма используется только после криптографических решений клиентов.

При dropout протокол может принять сумму survivors. `ocp_full_roster_accepted`
становится true только при включении всех четырёх исходных contributors.
Подмена проверяется реальным изменением координаты aggregate, без изменения
подписанных входных LHH. Отключение — завершение только benchmark-owned
процесса и наблюдение EOF; это не опыт с молчащим WAN partition.

## Ubuntu 24.04, 1 CPU, 2 GB

Два основных baseline требуют только CPU, Python 3.13, NumPy, cryptography
и PyCryptodome; GPU, MPI, PyTorch, JVM и отдельная blockchain не нужны.
Три VM используют прежние SSH identities, но новый checkout/venv.
По два логических клиента запускаются на worker A/B, coordinator — отдельно.
Linux wrapper ограничивает каждый клиент 700 MiB virtual address space и
одним разрешённым CPU; два клиента разделяют этот CPU. Это не меняет старые
процессы или настройки сервера. Правила запуска — в RUNBOOK.

Добавлена независимая GitHub CI на Ubuntu 24.04: 18 тестов и два настоящих
38 410-coordinate honest case в **одном scope для всех процессов** с
CPUQuota=100%, MemoryMax=2G, MemorySwapMax=0. [Запуск 46479009805](https://github.com/Marypvlva/ocp-fl-pd-linucb/actions/runs/46479009805)
на commit `2c55a00ec31eac168ebd1d748fd64e8bc7b601d1` завершился **success**:
18/18 тестов и 2/2 полных honest rounds прошли; оба агрегата точны.
Логи, значения и provenance сохранены в `validation/ubuntu_*`. Политика
700 MiB RLIMIT_AS на будущих workers пока проверена синтаксически, но не
выполнялась на целевых VM; измеренный общий cgroup-лимит — отдельная проверка.
Местный Docker daemon недоступен, поэтому локальные результаты macOS не
переименовываются в Ubuntu/cloud measurements. К Timeweb в ходе подготовки
не подключались; действующая очередь не останавливалась.

Для PoL-BFL в авторском source указаны 1 090 382 constraints reference circuit,
CRS-файл 2 416 002 200 bytes и default Node heap 8192 MiB. Размер файла сам по
себе не доказывает нижнюю границу RAM, но весь стек не квалифицирован здесь
для 2 GB. Опциональный adapter требует pinned авторские WASM/zkey/vkey,
проверяет SHA-256 и вызывает настоящий snarkjs 0.7.5, single-thread prover.
Фактический Groth16 proof в этой работе **не запускался**, WASM/zkey/vkey
не предоставлены. Проверен только fail-closed путь adapter при отсутствии
артефактов. Без этих артефактов нет измерений. Малый sampled-SGD proof не масштабируется
арифметически до полного MLP и не подменяет PoL-BFL aggregation proof.

## Проверки и сырые результаты

Логи технических тестов, локальных полных cases, raw JSON/JSONL/CSV, их
входные/исходные SHA и текущий CI status сохраняются в `validation/` и
выдаваемом архиве. Ошибки и отрицательные verdict не фильтруются.
`audit` проверяет фактические byte counters и blob SHA, одинаковые входы,
правильную реакцию контрольных сценариев и отсутствие принятого неверного
агрегата. Это технический аудит транскриптов, не доказательство безопасности.
Продолжение разрешено между завершёнными cases. Незавершённый после hard kill
case не перезаписывается и не получает вымышленные метрики.

## Локальные фактические измерения
macOS, local TCP; один запуск на case, без усреднения. Setup отделён от round.
Все десять cases и четыре клиента находятся в `validation/local_results.json`
и `validation/local_results.csv`.

| Вариант | Setup, s | Round, s | LHH gen client 0, s | LHH verify client 0, s | Application bytes |
|---|---:|---:|---:|---:|---:|
| lightverifl_layer | 12.636 | 54.047 | 26.884 | 26.983 | 977093 |
| verifl2022 | 12.242 | 54.203 | 27.044 | 26.680 | 9942834 |

Оба обычных case дали проверенный точный агрегат; обе подмены отвергнуты.
Один upload dropout дал native survivor acceptance и full-roster=false;
после upload сохранены все четыре входа. При двух upload dropout оба варианта
отказались принимать aggregate. Все 10 cases прошли byte/blob/fixture audit.
Эти числа не сравнивают равные privacy guarantees и не являются измерениями Timeweb.

## Фактические Ubuntu smoke measurements

Один CPU quota и 2 GiB для **всех пяти процессов вместе**, N=4, D=38 410,
тот же fixture. Один запуск на метод, без усреднения. Это ресурсная
квалификация, а не прогноз wall time распределённого стенда.

| Вариант | Setup, s | Round, s | LHH gen client 0, s | LHH verify client 0, s | Aggregation, s | Application bytes |
|---|---:|---:|---:|---:|---:|---:|
| lightverifl_layer | 48.561 | 282.574 | 139.991 | 141.119 | 0.048511 | 977070 |
| verifl2022 | 48.694 | 283.394 | 140.705 | 140.205 | 0.044802 | 9942849 |

Данные обо всех клиентах, CPU, стадиях и peak RSS — в JSON/CSV и raw export.
Число LHH gen/verify означает время группового хеша, а не SNARK proof.
Полные операции стадии включают подписи/AEAD/маскирование и отдельно
измеряются в messages.jsonl. Восстановление групповой маски Light входит в
стадию finalize, а не в одно число proof_verification_s. Эти времена нельзя
сопоставлять с PoL-BFL sampled-SGD или Halo2 proof как одинаковые statements.

## Сетевые профили для сопоставления

Новый runner позволяет фиксировать те же скорости и per-message delay,
с которыми был создан план OCP. Полная временная трасса текущих облачных
опытов не считывалась. Для примера из frozen
`configs/finite_service/network_controlled_example.json` добавлены два
**статических граничных профиля** до его phase shift:

| Профиль | rate_MBps клиентов 0..3 | One-way delay каждого |
|---|---|---:|
| network_ocp_fixed_low.json | 1, 2, 2, 1.6 | 5 ms |
| network_ocp_fixed_high.json | 2, 4, 4, 3.2 | 25 ms |

Они получены как base bandwidth 2 либо 4 MB/s × factors (0.5,1,1,0.8).
Исходный OCP выбирает base/delay случайно внутри диапазонов на каждом
раунде, поэтому это не точное воспроизведение его stochastic trace. Compute
delays, transient silence, edge-роль и service-credit задача здесь не
переносятся. Dropout контролируется одинаковыми stage scenarios для двух
baseline. Измеряются реальные отправки: криптография выполняется при
любой настройке сети. Файл network_controlled_example.json сохранён как
отдельный иллюстративный preset; он не равен frozen OCP config.

## Отказы среды

Два дополнительных controlled cases из `qualification_controlled_38410_01`
остановились до crypto setup: default sandbox запретила bind локального
TCP-сокета (PermissionError в client stderr; coordinator получил EOF и
JSONDecodeError). round_wall_s остаётся null. Это не криптографическое
отклонение aggregate. Исходные settings, stderr и отрицательные result
сохранены в отдельном raw export; они не смешаны с прошедшими resource cases.
Повтор выполнялся в новом плане `qualification_controlled_38410_02` с
разрешённым local loopback и теми же inputs/network.

## Controlled profile: завершённая дополнительная проверка

Оба полных honest case повторного плана `qualification_controlled_38410_02`
прошли: N=4, D=38 410, те же входы, rate=(1,2,2,1.6) MB/s, delay=5 ms.
macOS/local TCP, один запуск на метод; source SHA runtime совпадает с
основной серией и Ubuntu CI. Файлы — `validation/controlled_*`.

| Вариант | Setup, s | Round, s | Aggregation, s | Application bytes |
|---|---:|---:|---:|---:|
| lightverifl_layer | 12.175 | 54.793 | 0.052405 | 977101 |
| verifl2022 | 12.257 | 57.079 | 0.053919 | 9942893 |

Итого квалификация: **18 unit tests на macOS и 18 на Ubuntu**, 10 полных
контрольных cases macOS, 2 полных controlled honest cases macOS и 2 полных
resource-limited honest cases Ubuntu. Отдельно сохранены 2 отказа sandbox
до crypto execution. Наблюдения не усреднялись и не отбирались по скорости.

Ядро runtime и прямые зависимости сверяются по SHA/versions при init.
Транзитивные версии cffi/pycparser различались между macOS и Ubuntu; они
записаны отдельно вместе с точными constraints для replay. Будущий Ubuntu
запуск должен устанавливать requirements с `-c validation/ubuntu_runtime_constraints.txt`
относительно каталога crypto_bench; команды RUNBOOK используют полный путь.
Текущий CI фиксирует эти версии своим install log; workflow автоматически
не закрепляет транзитивные версии для каждого будущего запуска.

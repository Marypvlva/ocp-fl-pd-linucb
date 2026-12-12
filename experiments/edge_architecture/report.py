"""Render the final Russian report without retuning the registered profiles."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import median

from adaptive_planning.ba_experiment import dump
from experiments.edge_architecture.analyse import LABELS, read
from experiments.edge_architecture.design import plan
from experiments.edge_factorial.analyse import gz_csv


DOMAINS = {'natural': 'Основная панель', 'scarce': 'Дефицит ресурса', 'stress': 'Длительные отключения'}
METRIC_RU = ('Покрытие, %', 'Test log loss', 'МБ на трассу', 'CPU планировщика, мс', 'p95 выбора, мс')
TERMS = {'coverage': 'покрытие', 'loss': 'log loss', 'traffic': 'трафик', 'scarce': 'покрытие при дефиците'}
FACTORS = {'samples': 'траектории или пакет', 'reserve': 'множитель резерва',
           'dual': 'шаг цены', 'no-reserve': 'защита резерва выключена',
           'fixed_24_and_span_4_with_rolling_pace': 'фиксированное окно при остаточном темпе',
           'switching_with_fixed_pace': 'переключение при фиксированном темпе'}


def num(value, digits=2):
    if value is None:
        return '—'
    return f'{round(float(value), digits) or 0.:.{digits}f}'.replace('.', ',')


def ci(triple, *, scale=1, digits=2):
    value, low, high = (num(v*scale, digits) for v in triple)
    return f'{value} [{low} … {high}]'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
                     *['| '+' | '.join(str(v) for v in row)+' |' for row in rows]])


def profile_table(group):
    return table(['Метод', 'Трассы', 'Готово', *METRIC_RU],
                 [[LABELS[m], row['n'], f'{row["done"]}/{row["requests"]}',
                   num(row['estimates']['coverage'][0]*100),
                   num(row['estimates']['loss'][0], 3), num(row['estimates']['mb'][0], 3),
                   num(row['estimates']['cpu_ms'][0]), num(row['median_p95_ms'], 3)]
                  for m, row in group.items()])


def pair_table(series):
    rows = []
    for key, domains in series.items():
        a, b = key.split('-')
        for domain, result in domains.items():
            c = result['ci95']
            rows.append([f'{LABELS[a]} − {LABELS[b]}', DOMAINS[domain], ci(c['coverage'], scale=100),
                         ci(c['loss'], digits=3), ci(c['mb'], digits=3), ci(c['cpu_ms'])])
    return table(['Пара', 'Подпанель', 'Δ покрытия, п. п.', 'Δ log loss', 'Δ МБ', 'Δ CPU, мс'], rows)


def gate_table(result, protocol):
    order = protocol['selection']['simpler_first']
    rows = []
    for a, b in combinations(order, 2):
        key = f'{a}-{b}'
        r = result['architecture_tests'][key]
        bnd = r['natural']['bounds']
        status = result['decision']['all_directed'][key]
        failures = [TERMS[k] for k, passed in status.items() if not passed]
        rows.append([f'{LABELS[a]} → {LABELS[b]}', num(100*bnd['coverage'][1], 3),
                     num(bnd['loss'][2], 4), num(bnd['mb'][2], 4), num(100*r['scarce']['bounds']['coverage'][1], 3),
                     'Подтверждена' if not failures else ', '.join(failures)])
    return table(['Претендент → ориентир', 'Нижняя Δ покрытия, п. п.', 'Верхняя Δ loss', 'Верхняя Δ МБ',
                  'Нижняя Δ дефицита, п. п.', 'Результат / границы вне допуска'], rows)


def external_table(result):
    rows = []
    for key, values in result['external_tests'].items():
        a, b = key.split('-')
        r, stress = values['natural'], values['stress']
        rows.append([LABELS[a], LABELS[b], ci(r['ci95']['coverage'], scale=100), ci(r['ci95']['loss'], digits=3),
                     ci(r['ci95']['mb'], digits=3), num(r['p_holm'], 4), ci(stress['ci95']['coverage'], scale=100)])
    return table(['Профиль', 'Внешний', 'Δ покрытия, п. п.', 'Δ log loss', 'Δ МБ', 'p Холма',
                  'Δ покрытия в стрессе, п. п.'], rows)


def memory_table(bench):
    rows = []
    for n in sorted({r['active'] for r in bench}):
        for m in LABELS:
            group = [r for r in bench if (r['active'], r['policy']) == (n, m)]
            plain = [r for r in group if r['complete']]
            traced = [r for r in group if r['memory_complete']]
            def measure(records, metric, scale=1):
                return num(median(r[metric]/scale for r in records), 3) if records else '—'
            rows.append([str(n), LABELS[m], f'{len(plain)}/{len(group)}', measure(plain, 'wall_ms'),
                         measure(plain, 'cpu_ms'), f'{len(traced)}/{len(group)}',
                         measure(traced, 'python_peak_bytes', 1024), measure(plain, 'rss_peak_kib', 1024)])
    return table(['Заявки', 'Метод', 'Завершено', 'Wall, мс', 'CPU, мс', 'Замеры Python',
                  'Python, КиБ', 'RSS, МиБ'], rows)


def sensitivity_table(result):
    rows = []
    for r in result['sensitivity']:
        if r['group'] != 'scarce':
            continue
        a, f, *v = r['arm'].split('/')
        d = r['delta']
        rows.append([LABELS[a], FACTORS[f]+((' = '+v[0]) if v else ''), ci(d['coverage'], scale=100),
                     ci(d['loss'], digits=3), ci(d['mb'], digits=3), ci(d['p95_ms'], digits=3)])
    return table(['Профиль', 'Возмущение', 'Δ покрытия, п. п.', 'Δ loss', 'Δ МБ', 'Δ p95, мс'], rows)


def mechanism_evidence(result):
    winner = result['decision']['selected']
    at_budget = result['panel']['scarce'][winner]
    alternatives = result['panel']['natural']['switch']['numerical_modes']
    extra = at_budget['total_attempts']-at_budget['base_attempts']
    interventions = {r['arm']: r['delta']['coverage'] for r in result['sensitivity'] if r['group'] == 'scarce'}
    if winner == 'switch':
        mc_label = 'samples/24'
    else:
        mc_label = 'samples/48'
    cost = interventions[f'{winner}/dual/0.0']
    rest = interventions[f'{winner}/no-reserve']
    mc = interventions[f'{winner}/{mc_label}']
    main_rest = next(r['delta']['coverage'] for r in result['sensitivity']
                     if (r['arm'], r['group']) == (f'{winner}/no-reserve', 'natural'))
    delegate = interventions['switch/fixed_24_and_span_4_with_rolling_pace']
    pace = interventions['switch/switching_with_fixed_pace']
    k = sum(alternatives.values())
    return [
        f'В TCP-подпанели дефицита у {LABELS[winner]} было {extra} попыток уточнения из '
        f'{at_budget["total_attempts"]} попыток. Это ограничивает выводы о резерве, который защищает '
        'базовые заявки при конкуренции с уточнениями.',
        f'У {LABELS[winner]} на тех же бюджетах воспроизведения изменение покрытия при нулевой цене '
        f'{ci(cost, scale=100)} п. п., при снятии защиты резерва {ci(rest, scale=100)} п. п., '
        f'при удвоении числа траекторий или пакета {ci(mc, scale=100)} п. п. '
        'Интервалы здесь характеризуют чувствительность воспроизведения. '
        f'В общей панели без длительных отключений снятие защиты резерва изменило покрытие '
        f'на {ci(main_rest, scale=100)} п. п.',
        f'В основной TCP-панели Switch‑PD запустил вычисление окна {k} раз. Число вызовов точного режима '
        f'составило {alternatives.get("exact", 0)}, короткого Monte Carlo — {alternatives.get("short_mc", 0)}, '
        f'уточнённого — {alternatives.get("refined_mc", 0)}. При сохранении остаточного темпа замена окна '
        f'Switch‑PD на фиксированное дала {ci(delegate, scale=100)} п. п. в воспроизведении дефицита. '
        f'При сохранении переключения замена остаточного темпа на фиксированный дала {ci(pace, scale=100)} п. п.'
    ]


def explain(result, protocol, bench):
    decision = result['decision']
    winner, leader = decision['selected'], decision['point_leader']
    primary = result['panel']['natural'][winner]
    core = primary['estimates']
    if winner != leader:
        choice = (f'Профиль {LABELS[leader]} лидировал по наблюдаемому покрытию. '
                  f'{LABELS[winner]} прошёл все границы упрощения относительно него.')
    elif decision['noninferiority_vs_leader']:
        choice = (f'{LABELS[winner]} лидировал по наблюдаемому покрытию. '
                  'Более простые профили не прошли все границы упрощения. '
                  'Это основание для выбора по протоколу. Оно не означает доказанного попарного превосходства.')
    else:
        choice = f'{LABELS[winner]} одновременно лидировал по наблюдаемому покрытию и имел наименьшую структурную сложность.'
    ni = decision['all_directed']
    pool = result['architecture_tests']['lean-pooled_point']
    switch = result['architecture_tests']['pooled_point-switch']
    experiment = protocol['sample_size']
    group = result['panel']['natural_external']
    external = max(protocol['controls'], key=lambda m: group[m]['estimates']['coverage'][0])
    rival = result['external_tests'][f'{winner}-{external}']['natural']
    stress = result['external_tests'][f'{winner}-{external}']['stress']
    scope = ('На основных трассах прирост определён относительно этого контроля.'
             if rival['p_holm'] < .05 and rival['ci95']['coverage'][0] > 0 else
             'Сравнение с этим контролем не подтвердило преимущество покрытия после поправки Холма.')
    largest = max(r['active'] for r in bench)
    cpu = {m: [r['cpu_ms'] for r in bench if r['active'] == largest and r['policy'] == m and r['complete']]
           for m in protocol['candidates']}
    cp_note = ('В очереди размера 32 медианы CPU сравниваются только по завершённым снимкам. '
               'Число завершений указано в таблице.')
    if all(cpu.values()):
        cp_note = f'Для {largest} заявок медианы CPU на выбор равны '+', '.join(
            f'{LABELS[m]} {num(median(v), 1)} мс' for m, v in cpu.items())+'.'
    return [
        f'Для статьи выбран **{LABELS[winner]}**. {choice}',
        f'В TCP-панели {experiment["natural_traces"]} основных и {experiment["stress_traces"]} стрессовых '
        f'трасс выполнено {experiment["total_tcp_episodes"]} эпизодов. На основной панели у выбранного '
        f'профиля покрытие {ci(core["coverage"], scale=100)}%, test log loss {ci(core["loss"], digits=3)} '
        f'и {num(core["mb"][0], 3)} МБ на эпизод. В квадратных скобках 95% интервалы.',
        f'По одинаковому стартовому допуску сравнение Lean и pooled_point изолирует обновление канала. '
        f'Разность покрытия Lean относительно pooled_point {ci(pool["natural"]["ci95"]["coverage"], scale=100)} п. п. '
        f'Проверка всех границ упрощения относительно pooled_point '
        f'{"пройдена" if all(ni["lean-pooled_point"].values()) else "не пройдена"}. '
        f'Наблюдаемое различие pooled_point относительно Switch‑PD '
        f'{ci(switch["natural"]["ci95"]["coverage"], scale=100)} п. п. включает также разные окна и двойственный темп.',
        f'Внешний лидер по покрытию на общей подпанели — {LABELS[external]}. '
        f'Разность выбранного профиля {ci(rival["ci95"]["coverage"], scale=100)} п. п., '
        f'p Холма {num(rival["p_holm"], 4)}. {scope} При длительных отключениях на четырёх '
        f'общих трассах разность {ci(stress["ci95"]["coverage"], scale=100)} п. п. имеет описательную интерпретацию.',
        cp_note
    ]


def markdown(protocol, result, bench):
    selection = result['decision']
    out = [
        '# Выбор архитектуры для проверяемых вычислений на периферии',
        *explain(result, protocol, bench),
        '## Три неизменённых профиля',
        'Покрытие, test log loss, трафик и CPU усреднены по трассам. Столбец wall p95 — медиана посерийных '
        '95-х процентилей времени принятия решения. В test log loss включены незавершённые заявки с потерей log 10.',
        *[f'### {DOMAINS[name]}\n\n'+profile_table(result['panel'][name]) for name in DOMAINS],
        '![Кривые бюджета, покрытия, качества и трафика](budget-curves.svg)',
        '## Обоснование выбора',
        'Каждый парный интервал строится на идентичных трассах. Длительные отключения служат стресс-тестом. '
        'Четыре порога упрощения соблюдаются одновременно. В таблице приведены соответствующие односторонние '
        'границы уровня 98,333%.',
        gate_table(result, protocol),
        pair_table(result['architecture_tests']),
        '## Внешние методы',
        'Внешняя оценка рассчитана по общей заранее заданной подпанели. Её средние нельзя смешивать со '
        'средними всех основных трасс. Сравнение включает прежние адаптации EDF, CP‑SAT, AUPD, '
        'Adaptive Re‑Solving, FedCompass и FedQueue. Для основных внешних сравнений тест оценён по '
        '20 000 знаковых перестановок. Совпадающие минимальные p-значения Холма отражают разрешение этой оценки.',
        profile_table(result['panel']['natural_external']),
        external_table(result),
        '![Парные разности покрытия](paired-coverage.svg)',
        '## Вычислительная стоимость',
        'CPU в TCP измерен у планировщика без ожидания передачи и времени обучения модели. '
        'Снимки очереди дают отдельные CPU, wall и память выбора. RSS включает нативную память и общий фон. '
        'Пик Python отражает аллокации во время решения. Тайм-ауты учтены в столбцах завершения. '
        'На графике памяти Python выведены точки с полным набором измерений. Значения для остальных '
        'снимков в таблице относятся только к завершённым вызовам.',
        '![Изолированные измерения CPU и памяти](planner-scale.svg)',
        memory_table(bench),
        '## Чувствительность и необходимость механизмов',
        'Отклонения от собственных неизменённых профилей рассчитаны на отдельных симулированных трассах '
        'дефицита ресурса. Разность p95 описывает прогоны воспроизведения под общей нагрузкой. '
        'Границы описательные. Полные оценки для всех режимов доступны в машинных таблицах.',
        '![Парный анализ чувствительности](sensitivity.svg)',
        sensitivity_table(result),
        *mechanism_evidence(result),
        'Оценка резерва выводит ожидаемые расходы из усечённых геометрических сумм под допущениями модели. '
        'Множитель 0,55 масштабирует приблизительный хвост. Шаг 0,68 реализует обратную связь по расходу, '
        'а размер Monte Carlo ограничивает вычислительное время. Ни один из этих коэффициентов не используется '
        'в доказательстве твёрдой границы Ledger. Порог остановки Switch‑PD сравнивает два пакета '
        'траекторий и имеет эвристическую интерпретацию. В отчёте сохраняются исходные версии коэффициентов.',
        '## Область вывода',
        'Стенд использовал один хост, настоящий TCP и причинно заданные задержки, неоднородность и отказы. '
        'Результаты относятся к фиксированному криптографическому интерфейсу, двум семействам датасетов '
        'и диапазону бюджетов панели. Экстраполяция на большой распределённый кластер требует новых наблюдений. '
        'Гарантия байтового ограничения следует из Ledger, а риск дедлайна и сравнительная эффективность '
        'оценены эмпирически.',
        'Настройки и сводные данные позволяют пересчитать решение. '
        '[Модель и обоснование](MODEL_RU.md) · [Протокол и объём](PROTOCOL_RU.md) · '
        '[Воспроизведение](README.md) · [Итоговый профиль](architecture.json) · [Оценки](analysis.json)',
    ]
    text = '\n\n'.join(out)+'\n'
    assert selection['selected'] in protocol['candidates']
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    protocol = plan()
    result = read(args.out/'analysis.json')
    bench = read(args.state/'bench.json')['rows']
    frozen = read(args.state/'freeze.json')
    name = result['decision']['selected']
    dump(args.out/'architecture.json', dict(policy=name, variant=protocol['candidates'][name],
         fit_selection=result['decision'], run_signature=frozen['signature'],
         source_fingerprint=frozen['factory'], protocol=frozen['protocol']))
    gz_csv(args.out/'bench.csv.gz', bench)
    (args.out/'RESULTS_RU.md').write_text(markdown(protocol, result, bench), encoding='utf-8')


if __name__ == '__main__':
    main()

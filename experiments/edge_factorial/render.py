"""Write the Russian comparison from the audited, complete trial."""

import argparse
from pathlib import Path
from statistics import mean, median

from experiments.edge_factorial.analyse import NAMES, read
from experiments.edge_factorial.run import PLAN


MODES = dict(stable='Стабильная', sporadic='Спорадические отказы', correlated='Длительные отказы')


def number(x, places=2):
    if x is None:
        return '—'
    rounded = round(x, places)
    return f'{rounded or 0.:.{places}f}'.replace('.', ',')


def interval(metric, scale=1, places=2):
    point, low, high = (number(v*scale, places) for v in metric)
    return f'{point} [{low} … {high}]'


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |',
            *['| '+' | '.join(str(v) for v in row)+' |' for row in rows]]


def conclusion(panel, chosen, primary, controls, modes):
    rivals = sorted(controls, key=lambda m: panel['panel'][m]['metrics']['coverage'][0], reverse=True)
    strongest = rivals[0]
    pair = panel['paired'][primary][strongest]
    significance = pair['p_holm']
    overall = pair['overall']['coverage']
    if overall[0] > 0 and significance < .05:
        inference = 'Прирост покрытия относительно этого соперника подтверждён в основном парном тесте.'
    elif overall[0] < 0 and significance < .05:
        inference = 'Этот соперник подтвердил более высокое покрытие в основном парном тесте.'
    else:
        inference = 'Основной парный тест оставляет различие с этим соперником неопределённым.'
    leader = max(panel['panel'], key=lambda m: panel['panel'][m]['metrics']['coverage'][0])
    severe = pair['by_mode'][modes[-1]]['coverage']
    pair_chosen = panel['paired'][chosen][strongest]['by_mode'][modes[-1]]['coverage']
    claim = 'В длительных отказах описательный интервал разности целиком положителен.' if pair_chosen[1] > 0 else (
        'Покрытие в длительных отказах остаётся недостаточным основанием для утверждения об отказоустойчивости.')
    lean_switch = panel['paired']['lean']['switch']['overall']
    if chosen == primary == 'lean' and not panel['simplification']['switch']:
        choice = ('Lean остаётся рекомендуемым профилем по независимому этапу настройки. '
                  'Условия подтверждения не меньшей эффективности относительно Switch‑PD не выполнены. '
                  f'Разность покрытия Lean составляет {interval(lean_switch["coverage"], 100)} п. п., '
                  f'а разность test log loss — {interval(lean_switch["loss"], places=3)}.')
    else:
        choice = f'Итоговый профиль по заранее заданному критерию — **{NAMES[chosen]}**.'
    cost = panel['paired'][chosen][strongest]['overall']
    target = {}
    for r in panel['targets']:
        if (r['criterion'], r['mode'], r['coverage'], r['loss']) == ('joint', modes[0], .60, 1.10):
            target[r['policy']] = r
    valid = chosen in target and strongest in target and all(target[m]['paid'] is not None for m in (chosen, strongest))
    if valid:
        first, second = target[chosen], target[strongest]
        joint = (f'В стабильной сети цель «покрытие ≥ 60%, test log loss ≤ 1,10» достигнута при '
                 f'{number(first["paid"], 3)} МБ оплаченного трафика у {NAMES[chosen]} '
                 f'и {number(second["paid"], 3)} МБ у {NAMES[strongest]}. '
                 f'Соответствующие измеренные потолки бюджета — {number(first["offered"])} '
                 f'и {number(second["offered"])} МБ.')
    else:
        joint = 'Сравнение одинаковых целей опирается на точки измеренной сетки бюджета.'
    return [
        f'До TCP был выбран профиль **{NAMES[primary]}**. '
        f'Наибольшее среднее покрытие на этой панели у {NAMES[leader]}. {choice}',
        f'Сильнейший внешний ориентир по среднему покрытию — **{NAMES[strongest]}**. '
        f'Разность покрытия основного кандидата составляет {interval(overall, 100)} п. п., '
        f'p Холма = {number(significance, 4)}. {inference} '
        f'У итогового профиля разность трафика составляет {interval(cost["mb"], places=3)} МБ, '
        f'разность test log loss — {interval(cost["loss"], places=3)}.',
        f'{joint} В длительных отказах разность покрытия основного кандидата с {NAMES[strongest]} '
        f'составляет {interval(severe, 100)} п. п. {claim}',
    ]


def scale_rows(scale):
    for method in dict.fromkeys(r['policy'] for r in scale):
        for count in sorted({r['active'] for r in scale}):
            group = [r for r in scale if (r['policy'], r['active']) == (method, count)]
            cpu = [r['cpu_ms'] for r in group if r['complete']]
            memory = [r['peak']/1024 for r in group if r['memory_complete']]
            yield [NAMES[method], count, f'{len(cpu)}/{len(group)}',
                   number(median(cpu), 3) if cpu else '—',
                   f'{len(memory)}/{len(group)}', number(median(memory), 1) if memory else '—']


def markdown(plan, frozen, panel, scale):
    primary, chosen = panel['primary'], panel['profile']
    modes, budgets = plan['modes'], plan['budgets']
    strengths = panel['panel']
    names = sorted(strengths, key=lambda m: strengths[m]['metrics']['coverage'][0], reverse=True)
    count = plan['test']['traces_per_cell']*len(modes)*len(budgets)
    memory = frozen['memory']
    decisions = f'{count*len(names)*plan["horizon"]:,}'.replace(',', '\u202f')
    cell_by_method = {(r['budget'], r['mode'], r['policy']): r for r in panel['cells']}
    cell_leaders = []
    for mode in modes:
        for budget in budgets:
            best = max(plan['controls'], key=lambda m: cell_by_method[budget, mode, m]['metrics']['coverage'][0])
            pair = panel['paired'][chosen][best]['by_cell'][str(budget)][mode]
            row = cell_by_method[budget, mode, chosen]
            cell_leaders.append([MODES[mode], number(budget/1e6), NAMES[best],
                                 f'{row["done"]}/{row["requests"]}', interval(pair['coverage'], 100),
                                 interval(pair['loss']), interval(pair['mb'])])
    sections = ['# Результаты независимой проверки OCP‑FL',
                f'На {count} независимых подписанных трассах проведены {count*len(names)} TCP-эпизода '
                f'с {decisions} решениями, включая пропуски. '
                'Кампанию провели на одном Linux-хосте с отдельными процессами рабочих ролей и шлюзов, TLS, '
                'физическими TCP-сокетами и управляемыми сетевыми задержками и отключениями. Все суммы сверены '
                'с SQLite Ledger, а все действия воспроизведены причинным аудитом.',
                *conclusion(panel, chosen, primary, plan['controls'], modes),
                '## Результаты по всем трассам',
                'Значения покрытия и ошибки усреднены по трассам с равными весами комбинаций. '
                'В столбце «Готово» суммируются отдельные заявки. Ошибка на завершённых заявках описывает '
                'другую совокупность для каждого метода. Отказы показаны для фактически выбранных попыток, '
                'поэтому зависят и от политики. p95 — медиана посерийных 95-х перцентилей выбора.',
                '\n'.join(table(['Профиль', 'Готово', 'Покрытие, %', 'Test log loss', 'Loss завершённых',
                                 'МБ/эпизод', 'МБ/готовую', 'Сетевые отказы', 'Цензура', 'p95, мс'],
                                [[NAMES[m], f'{s["done"]}/{s["requests"]}',
                                  number(s['metrics']['coverage'][0]*100), number(s['metrics']['loss'][0], 3),
                                  number(s['completed_loss'], 3) if s['done'] else '—', number(s['metrics']['mb'][0], 3),
                                  number(s['total_bytes']/1e6/s['done'], 3) if s['done'] else '—',
                                  f'{s["network_rejections"]}/{s["attempts"]}', s['censored'],
                                  number(s['median_p95_ms'], 3)] for m in names for s in [strengths[m]]])),
                '### Основной кандидат и внешние методы',
                'Интервалы 95% рассчитаны по парным трассам. Основной статистический критерий — покрытие с '
                'поправкой Холма по четырём контролям. Интервалы дополнительных метрик описательные.',
                '\n'.join(table(['Контроль', 'Δ покрытия, п. п.', 'Δ test log loss', 'Δ трафика, МБ', 'p Холма'],
                                [[NAMES[m], interval(p['overall']['coverage'], 100), interval(p['overall']['loss']),
                                  interval(p['overall']['mb']), number(p['p_holm'], 4)]
                                 for m in plan['controls'] for p in [panel['paired'][primary][m]]])),
                '![Парные различия по режимам](paired-coverage.png)',
                '## Бюджет, длительность отказов и ресурсная цена',
                '![Три метрики при четырёх бюджетах и трёх режимах сети](budget-reliability.png)',
                'Область вокруг итогового профиля показывает 95% интервалы внутри каждой комбинации. '
                'В ячейках по три независимых трассы. Наклон между соседними точками — конечная разность '
                'при наблюдавшемся шаге бюджета. Режимы дополнительно различаются полосой и задержками. '
                'По разным бюджетам использованы независимые трассы, поэтому соседние точки могут идти вниз '
                'из-за разброса нагрузки, состава и отказов.',
                '### Сценарии и ближайший внешний соперник',
                'В каждой строке соперник выбран по наблюдаемому покрытию. Это описательная разбивка, '
                'поскольку соперник меняется вместе с условиями. Знаки разностей относятся к итоговому профилю.',
                '\n'.join(table(['Связь', 'Бюджет, МБ', 'Лучший внешний', 'Готово', 'Δ покрытия, п. п.',
                                 'Δ test log loss', 'Δ МБ'], cell_leaders)),
                '### Потеря покрытия при снижении бюджета',
                'Разности ниже сравнивают 0,75 МБ с 3,00 МБ при одинаковом режиме. Последний столбец '
                'показывает, как эффект дефицита меняется от стабильной сети к длительным отказам.',
                '\n'.join(table(['Профиль', *[MODES[mode]+' · п. п.' for mode in modes], 'Взаимодействие · п. п.'],
                                [[NAMES[m], *[interval(d['at_mode'][mode]['coverage'], 100) for mode in modes],
                                  interval(d['interaction']['coverage'], 100)]
                                 for m in names for d in [panel['deterioration'][m]]])),
                '### Потеря покрытия при ухудшении сети',
                'Разности ниже сравнивают длительные отказы со стабильной связью при том же бюджете. '
                'Полные оценки соседних шагов, изменения качества и расхода сохранены в машинных таблицах.',
                '\n'.join(table(['Профиль', *[number(b/1e6)+' МБ · п. п.' for b in budgets]],
                                [[NAMES[m], *[interval(panel['deterioration'][m]['at_budget'][str(b)]['coverage'], 100)
                                              for b in budgets]] for m in names])),
                '### Трафик для достижения одинаковой цели',
                'В каждой ячейке указан минимальный наблюдавшийся доступный бюджет и фактически оплаченный '
                'трафик в МБ. Прочерк означает, что средняя комбинация на измеренной сетке не достигла цели. '
                'Матрица всех отдельных и совместных целей с частотой достижения при бутстрепе сохранена '
                'в отдельной таблице. [Цели по покрытию, ошибке и ресурсу](targets.csv.gz)']
    for mode in modes:
        targets = {m: [r for r in panel['targets'] if r['policy'] == m and r['mode'] == mode
                       and r['criterion'] == 'joint'] for m in names}
        headers = [f'{t["coverage"]:.0%} и {number(t["loss"])}' for t in targets[chosen]]
        sections.extend([
            f'#### {MODES[mode]}',
            '\n'.join(table(['Профиль', *headers],
                            [[NAMES[m], *[f'{number(t["offered"])} / {number(t["paid"], 3)}'
                                          if t['offered'] is not None else '—' for t in targets[m]]]
                             for m in names])),
        ])
    sections.extend([
        '## Переносимость преимущества',
        'Сравниваем парную разность покрытия относительно соперника в длительных отказах с разностью '
        'в стабильной сети. Последний столбец измеряет изменение относительного преимущества.',
        '\n'.join(table(['Соперник', 'Стабильная · п. п.', 'Длительные отказы · п. п.', 'Изменение · п. п.'],
                        [[NAMES[m], interval(row['by_mode']['stable']['coverage'], 100),
                          interval(row['by_mode']['correlated']['coverage'], 100),
                          interval(row['robustness']['coverage'], 100)] for m in plan['controls']
                         for row in [panel['paired'][chosen][m]]])),
        '## Проверка Lean против Switch‑PD',
        f'Допустимые границы упрощения были зафиксированы заранее. Выполнение всех условий для Lean '
        f'относительно Switch‑PD — {"да" if panel["simplification"]["switch"] else "нет"}.',
        '\n'.join(table(['Группа', 'Δ покрытия, п. п.', 'Δ test log loss', 'Δ МБ'],
                        [[label, interval(stats['coverage'], 100), interval(stats['loss']), interval(stats['mb'])]
                         for label, stats in [('Вся панель', panel['paired']['lean']['switch']['overall']),
                                              *[(MODES[mode], panel['paired']['lean']['switch']['by_mode'][mode])
                                                for mode in modes]]])),
        ('У Lean и pooled_point совпал стартовый допуск. Сравнение оценивает эффект обновления модели канала '
         'внутри эпизода при том же окне, резерве и формуле двойственной цены. '
         if frozen['chosen']['lean'] == frozen['chosen']['pooled_point']
         else 'Lean и pooled_point получили разный стартовый допуск. Сравниваются настроенные профили целиком. ')
        + 'Интервалы описательные.',
        '\n'.join(table(['Lean − pooled_point', 'Δ покрытия, п. п.', 'Δ test log loss', 'Δ МБ'],
                        [[label, interval(stats['coverage'], 100), interval(stats['loss']), interval(stats['mb'])]
                         for label, stats in [('Вся панель', panel['paired']['lean']['pooled_point']['overall']),
                                              ('Длительные отказы',
                                               panel['paired']['lean']['pooled_point']['by_mode']['correlated'])]])),
        'При настройке точечный прогноз с памятью отказов дал '
        f'Brier {number(memory["correlated_brier"]["corrected"], 4)} против '
        f'{number(memory["correlated_brier"]["prior"], 4)} в длительных отказах. '
        f'Разработка показала разность сводного покрытия {number(memory["development_score_gain"]*100)} п. п. '
        + ('Профиль допущен к TCP по заранее заданному критерию. ' if memory['included']
           else 'Профиль исключён из TCP по заранее заданному критерию. ')
        + 'Качество предсказания успешной попытки и качество управления очередью оцениваются отдельно.',
        '## Сетевые причины расхождения TCP и воспроизведения',
        'Пробный TCP выбирает ширину заранее. Выбранные попытки алгоритмов для этой проверки не используются.',
        '\n'.join(table(['Режим', 'Успехи TCP', 'Успехи аналитической модели', 'Расхождения поштучно',
                         'Трафик TCP, МБ', 'Трафик модели, МБ'],
                        [[MODES[r['mode']], f'{r["accepted"]}/{r["probes"]}', f'{r["analytic_accepted"]}/{r["probes"]}',
                          r['discordant'], number(r['paid_mb']), number(r['analytic_mb'])]
                         for r in panel['diagnostics']['probes']])),
        'В таблице ниже сравниваются расходы на одних и тех же попытках, которые завершились отказом в TCP '
        'и в аналитической модели. Разница показывает ошибку прогноза стоимости даже при совпадении исхода.',
        '\n'.join(table(['Режим', 'Совместные отказы', 'TCP медиана, байт', 'Модель медиана, байт',
                         'TCP максимум, байт'],
                        [[MODES[r['mode']], r['common_failures'], number(r['failure_tcp_median'], 0),
                          number(r['failure_analytic_median'], 0), number(r['failure_tcp_max'], 0)]
                         for r in panel['diagnostics']['probes']])),
        'Протокольные окна, повторный обмен с доступными шлюзами и последовательность оплаченных кадров '
        'дают иной результат, чем оценка по одной суммарной скорости. Аналитическое согласие по средней '
        'частоте успеха совместимо с расхождением по конкретным слотам и трафику. Молчание участника на этапе '
        'вычисления часто прекращает отправку до передачи большого агрегата. Поздний разрыв способен сохранить '
        'почти весь счёт. Эти случаи мотивируют прогноз разных расходов по фазам протокола. Диагностика '
        'дополнения ниже показывает вклад доступности сертификата, сетевой среды и конкуренции.',
        '\n'.join(table(['Режим', 'Открытые квитанции', 'Без дополнения', 'Нет сертификата',
                         'Все дополнения под отказом узла', 'Не назначена попытка', 'Попытка не завершила', 'МБ без пары'],
                        [[MODES[r['mode']], r.get('open', 0), r.get('unmatched', 0), r.get('no_certificate', 0),
                          r.get('all_exposed_worker', 0), r.get('certificate_without_matching_attempt', 0),
                          r.get('matching_attempt_without_completion', 0), number(r.get('unmatched_mb_sum', 0.))]
                         for r in panel['diagnostics']['unresolved_receipts'] if r['policy'] == chosen])),
        'Воздействие отказа на участника — признак среды. Оно не является измеренной гарантией, что '
        'гипотетическая попытка в этом слоте окончилась бы отказом.',
    ])
    if panel['diagnostics']['shuffle']:
        sections.extend([
            'Симуляционный контраст ниже показывает изменение покрытия при перемешивании скрытых состояний '
            'внутри публичного класса. Во время воспроизведения длительность и стоимость попыток '
            'пересэмплированы из измеренной панели.',
            '\n'.join(table(['Профиль', 'Эффект перестановки · п. п.'],
                            [[NAMES[m], interval(panel['diagnostics']['shuffle'][m]['coverage'], 100)]
                             for m in names])),
        ])
    if panel['diagnostics'].get('tcp_replay'):
        comparisons = panel['diagnostics']['tcp_replay']
        sections.extend([
            'Для сравнения поверхностей ниже из TCP-покрытия вычитается replay-покрытие. '
            'В каждой группе усредняются четыре бюджета. Это разности на независимых панелях, '
            'поэтому они отражают и ошибку воспроизведения, и различия реализаций трасс.',
            '\n'.join(table(['Профиль', *[MODES[mode]+' · п. п.' for mode in modes]],
                            [[NAMES[m], *[number(100*mean(r['tcp_minus_replay']['coverage'] for r in comparisons
                                                          if (r['policy'], r['mode']) == (m, mode)))
                                          for mode in modes]] for m in names])),
        ])
    if scale:
        cp = strengths['cp_sat']
        largest = max(r['active'] for r in scale)
        cpu = {m: [r['cpu_ms'] for r in scale if (r['policy'], r['active']) == (m, largest) and r['complete']]
               for m in ('lean', 'switch', 'cp_sat')}
        scale_note = (f'Для очереди из {largest} заявок медиана CPU составила '
                      f'{number(median(cpu["lean"]))} мс у Lean, {number(median(cpu["switch"]))} мс у Switch‑PD '
                      f'и {number(median(cpu["cp_sat"]))} мс у CP‑SAT.'
                      if all(cpu.values()) else 'Значения CPU для больших очередей приведены вместе с числом завершений.')
        sections.extend([
            '## Вычислительная сложность',
            'На каждом размере синтетической очереди проверено шесть независимых состояний. '
            'Приведена медиана CPU только завершённых вызовов. Лимиты измерения — 0,4 с без трассировки '
            'и 0,7 с с трассировкой памяти. Пик относится к Python-аллокациям одного вызова. '
            'Нативная память CP‑SAT и величина дискового Ledger в него не входят.',
            f'В TCP-панели CP‑SAT вернул статус OPTIMAL для {cp["cp_optimal"]} из {cp["cp_calls"]} вызовов.',
            scale_note,
            '\n'.join(table(['Профиль', 'Заявок', 'Вызовы', 'CPU, мс', 'Измерения памяти', 'Пик, КиБ'], scale_rows(scale))),
        ])
    sections.extend([
        '## Границы вывода',
        'Три трассы в отдельной ячейке дают ограниченную точность для выбора алгоритма при конкретной '
        'смете. Множественная коррекция применена к основной проверке покрытия, поэтому отдельные ячейки '
        'служат сценарным описанием. Условия отказа относятся к одному хосту и слотовой модели '
        'неоднородной сети. Межхостовые TCP, сетевые топологии с естественными разрывами и более крупные '
        'OCP-кластеры требуют отдельных данных.',
        'Публикационный вклад относится к решению о расходовании ресурса в очереди составных проверяемых '
        'заявок. Двойственная цена, Monte Carlo, прогноз стоимости и CP-SAT известны отдельно. '
        'Экспериментальная область утверждения определяется парными интервалами и ресурсными кривыми. '
        '[Математическая модель](METHOD_RU.md) · [Научная литература](../final_edge/LITERATURE_RU.md)',
        'Данные и настройки доступны для повторного расчёта. '
        '[TCP по эпизодам](tcp.csv.gz) · [Раунды TCP](tcp-slots.csv.gz) · [Калибровка](probes.csv.gz) · '
        '[Настройка](tuning.csv.gz) · [Фиксация конфигураций](selection.json) · [Итоговый профиль](profile.json)',
    ])
    return '\n\n'.join(sections)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    args = parser.parse_args()
    plan, frozen = read(PLAN), read(args.out/'selection.json')
    panel = read(args.out/'analysis.json')
    scale_path = args.state/'scale.json'
    scale = read(scale_path)['rows'] if scale_path.exists() else []
    (args.out/'RESULTS_RU.md').write_text(markdown(plan, frozen, panel, scale), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Render the final Russian report from audited effects."""

import argparse
import gzip
import json
from pathlib import Path


NAMES = dict(legacy16='Monte Carlo Windows (16)', exact_pd='Exact‑PD (f6e48c3)',
             pooled_point='pooled_point (28469043)', switch='Switch‑PD', edf='EDF',
             aup_d='AUPD, ICLR 2025', resolving='Adaptive Re‑Solving, OR 2024',
             fedcompass='FedCompass, ICLR 2024', exponential='Exponential Pricing, STOC 2025',
             fedqueue='FedQueue admission, ICML 2026', static_windows='Статические окна',
             lean='Постоянный точечный оракул',
             fixed_pace='Фиксированный темп цены', fixed_reserve='Фиксированные фонды',
             zero_price='Нулевая цена', frozen='Замороженный оракул', ucb='Бонус LinUCB')


def f(value, decimals=2):
    return f'{value:.{decimals}f}'.replace('.', ',')


def number(r):
    return f"{r['done']}/{r['requested']}"


def delta(r):
    return f"{f(r['diff'])} [{f(r['ci'][0])}, {f(r['ci'][1])}]"


def result_table(rows, chosen):
    lines = ['| Метод | Готово | Покрытие по трассам, % | Test log loss | МБ на эпизод | Отказы / попытки | p95 выбора, мс¹ |',
             '|---|---:|---:|---:|---:|---:|---:|']
    methods = sorted(rows, key=lambda a: (a != chosen, -rows[a]['coverage'], rows[a]['loss']))
    for method in methods:
        r = rows[method]
        lines.append(f"| {NAMES[method]} | {number(r)} | {f(r['coverage'])} | {f(r['loss'], 3)} | "
                     f"{f(r['bytes']/1e6, 3)} | {r['rejected']}/{r['attempts']} | {f(r['decision_p95_median'],3)} |")
    return lines


def paired(rows, holm=False):
    heading = '| Соперник | Δ покрытия, п. п. и 95% ДИ | Δ test log loss и 95% ДИ | Δ МБ и 95% ДИ |'
    divider = '|---|---:|---:|---:|'
    if holm:
        heading += ' p Холма |'
        divider += '---:|'
    lines = [heading, divider]
    for m, r in sorted(rows.items(), key=lambda a: a[1]['pp']['diff']):
        line = f"| {NAMES[m]} | {delta(r['pp'])} | {delta(r['loss'])} | {delta(r['mb'])} |"
        if holm:
            line += f" {f(r['pp']['holm'], 4)} |"
        lines.append(line)
    return lines


def external(rows):
    family = ('edf','aup_d','resolving','fedcompass','exponential','fedqueue')
    return min(family, key=lambda k: (-rows[k]['coverage'], rows[k]['loss'], rows[k]['bytes']))


def main_report(d):
    chosen = d['selection']['selected']
    variant = d['selection']['picked'][chosen]
    main = d['tcp']
    raised = [k for k, r in main['differences'].items() if r['pp']['ci'][0] > 0 and r['pp']['holm'] < .05]
    tradeoff = [k for k in raised if main['differences'][k]['loss']['ci'][1] < 0 and
                main['differences'][k]['mb']['ci'][1] < 0]
    alt = external(main['summary'])
    simplified = d['simplification']['recommended']
    audit = d['selection_validation']
    kept = audit['same_method'] and audit['same_settings'] and all(audit['supplementary'].values())
    lines = ['# Итоговая проверка ресурсно ограниченного планировщика', '',
             f'До независимой проверки выбран **{NAMES[chosen]}** (`{chosen}`, вариант {variant}). '
             'Метод выбран по покрытию, в пределах одного процентного пункта — по test log loss и расходу. '
             'Выбор основан на 12 отдельных трассах. Каждый участник получал два варианта раннего выпуска байтов, '
             'калибровочные наблюдения были общими. [Протокол](../../experiments/final_edge/plan.json)', '',
             ('Замена test log loss на validation log loss при настройке воспроизвела выбор профиля и все варианты выпуска байтов.'
              if kept else 'Часть настроек чувствительна к выбору между test и validation log loss. '
              'Выбор по test log loss на отдельной панели сохранён согласно протоколу. '
              'Сравнение обоих вариантов настройки доступно в выгрузке оценок.'), '',
             f"Завершено {d['episodes']['tcp']} прямых TCP‑эпизодов на 12 независимых парных трассах. "
             f"В прикладном протоколе выполнено {d['episodes']['attempts']} попыток. "
             'Контрольные методы реализованы в интерфейсе OCP. '
             'Сопоставляемся с правилами исходных работ в этой постановке. [Обзор и адаптации](LITERATURE_RU.md)', '',
             '## Прямой TCP', '',
             '![Парные разности покрытия и расхода с 95% интервалами](tcp-effects.png)', '',
             'Синим отмечены сравнения с подтверждённым приростом покрытия. Отрицательная разность трафика означает меньший расход.', '',
             *result_table(main['summary'],chosen), '',
             '¹ Медиана посерийных 95‑х перцентилей времени выбора. Время передачи в неё не входит.', '',
             f"Сильнейший внешний ориентир по среднему покрытию — {NAMES[alt]}. "
             'Ранжирование в отдельных режимах показывается отдельно. Единица статистического вывода — трасса. '
             'Интервалы получены парным стратифицированным бутстрепом. p Холма относится к двустороннему '
             'знаковому переставочному тесту покрытия по семейству соперников при симметрии парных разностей. '
             'Группировки ниже описательные.', '',
             *paired(main['differences'],holm=True), '',
             ('Положительный эффект покрытия после поправки Холма получен для следующих сравнений — '
              + ', '.join(NAMES[m] for m in raised)+'.' if raised else
              'После поправки Холма общий TCP‑эксперимент не подтвердил превосходство по покрытию ни в одном сравнении.'), '',
             ('Для ' + ', '.join(NAMES[m] for m in tradeoff) +
              ' также получены раздельные 95% интервалы с меньшим test log loss и меньшим расходом. '
              'Интервалы вторичных метрик описательные.' if tradeoff else
              'Трафик и test log loss оцениваются отдельно по каждому сопернику.'), '',
             '### Где проявляется преимущество', '',
             '| Условия | Готово у кандидата | Лучший внешний по покрытию | Δ покрытия, п. п. и 95% ДИ | Δ log loss | Δ МБ |',
             '|---|---:|---|---:|---:|---:|']
    for label, panel in [*(('Бюджет '+f(int(b)/1e6,1)+' МБ',p) for b,p in d['tcp_budgets'].items()),
                         ('Умеренные отказы',d['tcp_modes']['moderate']),
                         ('Связанные отказы и смена режима',d['tcp_modes']['bursty'])]:
        b=external(panel['summary'])
        alternative=panel['summary'][b]
        row=panel['differences'][b]
        a=panel['summary'][chosen]
        lines.append(f"| {label} | {number(a)} | {NAMES[b]} · {number(alternative)} | {delta(row['pp'])} | "
                     f"{f(row['loss']['diff'],3)} | {f(row['mb']['diff'],3)} |")
    lines += ['', 'Уровень бюджета содержит четыре независимые трассы, уровень ненадёжности — шесть. '
              'Отбор лучшего конкурента внутри группы служит описанием и не является независимым тестом превосходства. '
              'Основная таблица отделяет две взаимосвязанные цели качества и покрытия, '
              'а также учитывает возможную плату за дополнительное покрытие в байтах.', '',
              '## Почему расходятся симуляция и TCP', '',
              '| Пробы | n | Принято TCP, % | Принято аналитикой, % | Brier аналитики | Brier по измерениям |  Средние байты TCP / аналитика |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for k,r in d['diagnostics'].items():
        label = dict(all='Все', moderate='Умеренный режим', bursty='Связанные отказы').get(k,f'Ширина {k}')
        lines.append(f"| {label} | {r['n']} | {f(100*r['acceptance_actual'],1)} | "
                     f"{f(100*r['acceptance_analytic'],1)} | {f(r['analytic_brier'],3)} | "
                     f"{f(r['calibrated_brier'],3)} | {round(r['real_bytes'])} / {round(r['analytic_bytes'])} |")
    p=d['diagnostics']['all']
    lines += ['', f"На независимых пробах аналитика пропустила {p['missed_accepts']} принятых в TCP квитанций "
              f"и дала {p['false_accepts']} ложных прогнозов успеха. Реальный отказ уже потреблял "
              f"в среднем {round(p['failure_bill']/1000)} кБ. "
              'Аналитическая модель жёстко порогует задержку и моделирует частичный расход единым множителем. '
              'В TCP расход складывается из отдельных реально переданных стадий и повторов. '
              'Это согласуется с измеренным сдвигом вероятностей и цен. Пробы не идентифицируют эффект каждого механизма транспорта отдельно.', '',
              'Для Brier использована проверка с исключением целой калибровочной трассы. Эмпирическая модель '
              'на стороне экспериментатора условна на класс связи, ширину и подверженность отключению. '
              'Планировщик не получает последнее значение.', '',
              '| Воспроизведение на тех же OCP‑составах | MAE покрытия к TCP, п. п. | MAE трафика, МБ | Совпадение знаков пар | Противоположные знаки |',
              '|---|---:|---:|---:|---:|']
    for mode,r in d['agreement'].items():
        lines.append(f"| {'Старые аналитические исходы' if mode=='analytic' else 'Измеренные исходы'} | "
                     f"{f(r['absolute_coverage_error_pp'])} | {f(r['absolute_traffic_error_mb'],3)} | "
                     f"{f(100*r['sign_agreement'],1)}% | {r['opposite']}/{r['pair_count']} |")
    lines += ['', 'Прямой TCP служит основой для сравнительных выводов. Эмпирическая лента сохраняет совместное распределение '
              'исходов и оплаты в наблюдавшихся классах нагрузки. Долгая скрытая история процесса '
              'и зависимость от прежних передач остаются за пределами модели.', '',
              '## Абляции', '',
              'Разности даны для Switch‑PD относительно каждого отключённого механизма на новой панели '
              'из 24 калиброванных трасс. Положительные и отрицательные исходы сохранены.', '',
              *paired(d['ablation']['differences']), '',
              'Сравнения отделяют арифметику окна, байтовое резервирование, целевой темп цены и её действие '
              'в базовой очереди. Бонус LinUCB сравнивается при общем оракуле. '
              'Компонент с интервалом, включающим ноль, остаётся инженерным выбором или гипотезой, '
              'если есть самостоятельное обоснование. Условия безопасного допуска доказываются через Ledger.', '',
              '## Проверка упрощённого профиля', '',
              'Упрощённый профиль зафиксирован после отдельной абляционной панели. Он использует '
              'замороженные после калибровки оценки, постоянный расчёт по 24 путям, динамический резерв '
              'и двойственную цену. Сопоставление проводилось по тем же независимым TCP‑трассам. '
              'Заранее заданные границы для упрощения — потеря до 2 п. п. покрытия, '
              'рост log loss до 0,05 и трафика до 0,10 МБ. Разности здесь направлены от упрощённого профиля к выбранному.', '',
              *paired(d['simplification']['comparisons']), '',
              f"Профиль с постоянным оракулом завершил {number(main['summary']['lean'])} заявок и потратил "
              f"{f(main['summary']['lean']['bytes']/1e6,3)} МБ за эпизод. У Switch‑PD — "
              f"{number(main['summary'][chosen])} и {f(main['summary'][chosen]['bytes']/1e6,3)} МБ. "
              f"Нижняя 95% граница разности покрытия для упрощения составила "
              f"{f(d['simplification']['comparisons']['lean']['pp']['ci'][0])} п. п.", '',
              f'По зафиксированному правилу итоговый профиль — **{NAMES[simplified]}** (`{simplified}`). '
              + ('Упрощённые профили не прошли одновременно все границы. Изолированная польза каждого '
                 'элемента Switch‑PD остаётся отдельным вопросом.' if simplified == chosen else
                 'Более простой профиль уложился в границы допустимого ухудшения. '
                 'Дополнительная детализация остаётся в коде для воспроизведения абляций.')+' [Параметры профиля](profile.json)', '',
              '## Масштаб и вычислительный расход', '',
              '| Работников в модели | Кандидат, готово | Exact‑PD, готово | Лучший внешний, готово | Δ покрытия к нему, п. п. и 95% ДИ |',
              '|---:|---:|---:|---|---:|']
    for n, panel in d['virtual'].items():
        b=external(panel['summary'])
        cells=panel['summary']
        lines.append(f"| {n} | {number(cells[chosen])} | {number(cells['exact_pd'])} | "
                     f"{NAMES[b]} · {number(cells[b])} | {delta(panel['differences'][b]['pp'])} |")
    lines += ['', 'Микробенчмарк меняет очередь и измеряет одну операцию выбора. В таблице приведён отдельный '
              'прогон после завершения TCP‑серий с перемешанным порядком методов внутри одного входа. '
              'Исходные измерения на нагруженном хосте сохранены. Таймаут времени — 400 мс, '
              'измерения памяти — 700 мс. Пиковая память учитывает Python‑выделения в фазе выбора. '
              'Медианы включают остановленные проверки. Полная выборка по всем методам в CSV.', '',
              '| Активных | Метод | Выборов без отсечения из 6 | Медиана, мс | Пиковая память, медиана КиБ |',
              '|---:|---|---:|---:|---:|']
    for r in d['scale']:
        if r['policy'] in {chosen,'pooled_point','exact_pd','legacy16','aup_d','fedqueue','lean'}:
            lines.append(f"| {r['active']} | {NAMES[r['policy']]} | {r['done']} | {f(r['med_ms'],3)} | {f(r['med_KiB'],1)} |")
    m=d['tcp_switch_modes']
    lines += ['', f"В TCP Switch‑PD использовал точный режим {m['exact']} раз, 24 пути — {m['short_mc']} раз, "
              f"48 путей — {m['refined_mc']} раз.", '',
              '## Область применения и доказательства', '',
              'Физический стенд — локальные процессы одного хоста с реальными TCP‑передачами, '
              'управляемой полосой и сериями отказов. При 8 и 12 работниках проверена модель реплик четырёх осколков. '
              'Пиковая нагрузка на хост различалась между фазами параллельного запуска. Повторялись технически '
              'незавершённые эпизоды, а полные прошли проверку и сохранены. '
              'Независимые физические площадки и другие данные требуют отдельного подтверждения. '
              'Полнота результата проверяется исходной криптографической цепочкой и согласованием суммы. '
              'Теорема о бюджете опирается на покадровый Ledger, независимо от эмпирического превосходства. [Модель](METHOD_RU.md)', '',
              '[Оценки и интервалы](effects.json.gz) · [Прямые эпизоды](tcp.csv.gz) · [Журнал по слотам](tcp-slots.csv.gz) · '
              '[Пробы](probes.csv.gz) · [Настройка](tuning.csv.gz) · [Калиброванный тест](replay.csv.gz) · '
              '[Абляции](ablation.csv.gz) · [Масштабирование](scale.csv.gz) · '
              '[Измерения при нагрузке хоста](scale-host-load.csv.gz) · [Диагностика](diagnosis.csv.gz)', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    with gzip.open(args.directory/'effects.json.gz','rt',encoding='utf-8') as f_in:
        content=json.load(f_in)
    (args.directory/'RESULTS_RU.md').write_text(main_report(content),encoding='utf-8')


if __name__ == '__main__':
    main()

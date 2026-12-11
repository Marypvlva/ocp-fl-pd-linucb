"""Render the Russian evaluation report from the archived metrics."""

import argparse
import json
from pathlib import Path


PRIMARY = ('full', 'exact_pd', 'legacy16', 'edf', 'rtdeepiot', 'cp_sat')
LABELS = {'full': 'Полная версия', 'exact_pd': 'f6e48c3', 'legacy16': 'Окна с 16 календарями',
          'edf': 'EDF', 'rtdeepiot': 'RTDeepIoT', 'cp_sat': 'CP‑SAT',
          'fixed': 'Фиксированные фонды и прежние префиксы', 'certain': 'Гарантированный успех в прогнозе',
          'frozen': 'Замороженная оценка связи', 'no_bonus': 'Точечный прогноз (β = 0)',
          'no_dual': 'Без двойственной цены', 'no_arrivals': 'Без прогнозных поступлений',
          'no_skip': 'Без добровольного пропуска базы', 'independent': 'Независимый прогноз заявок',
          'mean_gate': 'Средний расход вместо порога', 'no_delay': 'Без задержки в признаках',
          'no_heterogeneity': 'Без признаков состава и задержки', 'single_bill': 'Одна цена двух исходов'}


def f(x, places=2):
    return f'{x:.{places}f}'.replace('.', ',')


def delta(row):
    return f"{f(row['diff'])} [{f(row['ci'][0])}, {f(row['ci'][1])}]"


def result_table(summary, methods):
    lines = ['| Политика | Готово | Покрытие по трассам, % | МБ на эпизод | Test log loss | Отказы, % |',
             '|---|---:|---:|---:|---:|---:|']
    for method in methods:
        r = summary[method]
        lines.append(f"| {LABELS.get(method, method)} | {r['done']}/{r['requests']} | {f(r['coverage']*100)} | "
                     f"{f(r['wire_MB'])} | {f(r['test_loss'], 3)} | {f(r['failure_rate']*100)} |")
    return lines


def paired_table(rows, methods):
    lines = ['| Контроль | Δ покрытия, п. п. и 95% ДИ | Δ трафика, МБ и 95% ДИ | Δ test log loss и 95% ДИ |',
             '|---|---:|---:|---:|']
    for name in methods:
        r = rows[name]
        lines.append(f"| {LABELS.get(name, name)} | {delta(r['coverage_pp'])} | "
                     f"{delta(r['wire_MB'])} | {delta(r['loss'])} |")
    return lines


def render(results):
    selected = results['selection']['candidate']
    main = results['validation']['all']
    confirm = results['confirmation']
    point = confirm['comparison']['full']['coverage_pp']
    prefer_point = point['ci'][0] > confirm['margin_pp']
    chosen = 'no_bonus' if prefer_point else selected
    tcp = results['tcp']
    budgets = sorted({r['budget'] for r in tcp})
    tcp_n = len(tcp)
    if {r['seed'] for r in tcp} != {983101, 983102, 983103} or any(
        not set(PRIMARY).difference({'legacy16'}) <= {r['policy'] for r in tcp if r['budget'] == b}
        for b in budgets
    ):
        raise ValueError('All three direct TCP comparisons must be complete')
    lines = ['# Результаты экспериментов с ненадёжной связью', '',
             f'Проверенные варианты и сценарии зафиксированы в [плане](../../experiments/resilient_tasks/plan.json). '
             f'На восьми настроечных трассах выбран вариант **{LABELS[selected]}**. '
             'Первичная проверка состоит из 72 новых парных трасс. В каждой из девяти клеток '
             'бюджета и нагрузки четыре трассы с длительными отказами и четыре со сменой режима. '
             'Ещё 18 трасс отведены компонентам сетевой модели, 36 — проверке точечного прогноза.', '',
             'Единица анализа — трасса. Покрытие сравнивается по среднему долей завершённых задач на трассу. '
             'Готовность в таблицах также показана суммарным числом заявок. Доверительный интервал '
             'получен стратифицированной парной передискретизацией по бюджету, числу работников и режиму. '
             'Обычные интервалы описательные. В JSON также есть интервалы 99,5% для девяти первичных абляций. '
             'Отказ означает непринятую попытку без отсечения Ledger.', '',
             '## Независимое сравнение политик', '',
             *result_table(main['summary'], PRIMARY), '',
             f'Парные разности даны для варианта «{LABELS[selected]}» относительно каждой строки.', '',
             *paired_table(main['comparison'], PRIMARY[1:]), '',
             '### Покрытие по уровням бюджета', '',
             '| Бюджет, МБ | Полная версия | f6e48c3 | EDF | RTDeepIoT | CP‑SAT |',
             '|---:|---:|---:|---:|---:|---:|']
    for b in (4_000_000, 6_500_000, 10_000_000):
        val = results['validation'][str(b)]['summary']
        cells = [f"{val[m]['done']}/{val[m]['requests']}" for m in PRIMARY if m != 'legacy16']
        lines.append(f'| {f(b/1e6, 1)} | '+ ' | '.join(cells)+' |')
    lines += ['', '## Абляции', '',
              *paired_table(main['comparison'], [m for m in main['comparison'] if m not in PRIMARY]), '',
              'Контроль с фиксированными фондами выше сохраняет исторические префиксы. '
              'На отдельном наборе фиксированные фонды также сравнивались с динамическим резервом при одинаковом '
              'общем префиксе выпуска байтов. В этой паре различие относится к разделению общего остатка.', '',
              '| Бюджет, МБ | Δ покрытия, п. п. и 95% ДИ | Δ трафика, МБ и 95% ДИ |',
              '|---:|---:|---:|']
    for b, r in results['channel']['fixed_common_prefix'].items():
        label = 'Все' if b == 'all' else f(int(b)/1e6, 1)
        lines.append(f"| {label} | {delta(r['coverage_pp'])} | {delta(r['wire_MB'])} |")
    lines += ['', 'Варианты сетевой модели на 18 новых трассах. В последней строке удаляются '
              'признаки самого состава после отключения признака задержки.', '',
              *paired_table(dict(results['channel']['comparison'], **{
                  'Эффект состава без задержки': results['channel']['cohort_without_delay']}),
                  [*results['channel']['comparison'], 'Эффект состава без задержки']), '',
              '## Точечный прогноз на дополнительном наборе', '',
              f"Парная разность покрытия β = 0 относительно полной версии составила {delta(point)} п. п. "
              f"Заранее заданная граница допустимого ухудшения {f(confirm['margin_pp'], 1)} п. п.", '',
              *paired_table(confirm['comparison'], ('full', 'exact_pd', 'edf', 'cp_sat')), '',
              f"**Исследовательский профиль для отчёта — {LABELS[chosen]}.** "
              + ('Проверка поддерживает упрощение индекса. Двойственная цена и причинный линейный прогноз остаются в планировании.'
                 if prefer_point else 'Серия с точечной оценкой не достигла установленного критерия эквивалентности по покрытию.'), '',
              '## Exact и Monte Carlo', '',
              'Использованы по восемь независимых состояний на пару «длина очереди, глубина». '
              'Ожидание, функция продолжения и набор корневых действий общие. '
              'Regret — потеря модельной ценности выбранного действия. Точный расчёт останавливается после '
              '14 000 состояний. Память измерена через tracemalloc для вычисления оценок с уже созданными '
              'сценариями. Время включает генерацию сценариев, но исключает измерение памяти.', '',
              '| Заявок | Глубина | Вычисление | Успех из 8 | Медиана, мс | Медиана памяти, КиБ | Средняя потеря |',
              '|---:|---:|---|---:|---:|---:|---:|']
    shown = {(2, 4), (8, 4), (16, 4), (8, 6), (16, 8)}
    for r in results['scale']:
        if (r['active'], r['span']) in shown:
            regret = '—' if r['regret'] is None else f(r['regret'], 4)
            mode = 'Exact' if r['mode'] == 'exact' else f"MC {r['mode']}"
            lines.append(f"| {r['active']} | {r['span']} | {mode} | {r['finished']} | "
                         f"{f(r['p50_ms'])} | {f(r['median_KiB'], 1)} | {regret} |")
    lines += ['', '## Прямой TCP', '',
              f'{tcp_n} эпизодов на трёх новых трассах с подписанными OCP-составами. '
              'На физическом уровне работники и шлюзы запущены отдельными процессами одного хоста. '
              'Скорость, задержки и вычислительный лаг отличаются между работниками. Периоды недоступности '
              'работников длятся от 9 до 17 слотов. Несколько последовательных слотов может быть недоступен шлюз. '
              'При смене режима меняются скорость, лаг и затронутый шлюз. Дедлайн каждой попытки — 1,8 с. '
              'Все состоявшиеся оплаты, подписи и завершения подтверждены журналом протокола и Ledger. '
              'На каждый бюджет приходится одна парная трасса. Эти результаты носят описательный характер.', '',
              '| МБ | Политика | Готово | Трафик, МБ | Test log loss | Отказы / попытки | Отсечено по Ledger |',
              '|---:|---|---:|---:|---:|---:|---:|']
    for r in sorted(tcp, key=lambda a: (a['budget'], a['policy'])):
        lines.append(f"| {f(r['budget']/1e6, 1)} | {LABELS[r['policy']]} | {r['done']}/{r['requests']} | "
                     f"{f(r['bytes']/1e6, 3)} | {f(r['test_loss'], 3)} | {r['network_rejections']}/{r['attempts']} | {r['censored']} |")
    lines += ['', '## Данные и область выводов', '',
              'На 8 и 12 работниках моделировались реплики четырёх осколков. '
              'Физический стенд проверял четыре узла-работника. Доступный исполнитель представлял один хост. '
              'В отчёте отделены модельные и измеренные исходы. Вероятности в расчёте окон условны на '
              'наблюдаемых признаках. Независимость ветвления внутри прогноза упрощает реальные зависимые отказы. '
              'Абляции, в которых интервал включает ноль, допускают эффект любого знака. Для самостоятельного '
              'вывода о таких компонентах нужны более узкие интервалы или отдельное обоснование модели.', '',
              '[Интервалы и сводки](effects.json) · [Настройка](tuning.csv.gz) · [Проверка](validation.csv.gz) · '
              '[Сетевые абляции](channel.csv.gz) · [Подтверждение профиля](confirm.csv.gz) · '
              '[Состояния Exact и MC](scale.csv.gz) · [TCP по слотам](tcp-slots.csv.gz)', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory
    (root/'RESULTS_RU.md').write_text(render(json.loads((root/'effects.json').read_text())), encoding='utf-8')


if __name__ == '__main__':
    main()

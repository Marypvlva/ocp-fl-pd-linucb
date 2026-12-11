"""Verify paired evidence and export the paper tables and compact TCP journal."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np


LABELS = {'exact_pd': 'OCP‑FL + PD‑LinUCB, точные окна', 'edf': 'EDF',
          'rtdeepiot': 'RTDeepIoT, адаптация', 'cp_sat': 'CP‑SAT (OR‑Tools)',
          'independent': 'Независимый прогноз заявок'}
CANDIDATE = 'exact_pd'
METHODS = ('exact_pd', 'edf', 'rtdeepiot', 'cp_sat')
COLUMNS = ('series', 'seed', 'scenario', 'budget', 'policy', 'done', 'requests', 'test_loss', 'val_loss',
           'bytes', 'decisions', 'attempts', 'accepted', 'rejected', 'censored', 'trace_sha256', 'deck_sha256')
ROUND_COLUMNS = ('seed', 'policy', 'slot', 'context', 'roster', 'job', 'width', 'partner', 'fund', 'prefix_cap',
                 'bytes', 'accepted', 'censored', 'receipt_sha256')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def group(rows):
    by_method = {}
    for key in LABELS:
        entries = [r for r in rows if r['policy'] == key]
        if entries:
            by_method[key] = dict(done=sum(r['done'] for r in entries), requests=sum(r['requests'] for r in entries),
                                  bytes=mean(r['bytes'] for r in entries), loss=mean(r['test_loss'] for r in entries),
                                  attempts=sum(r['attempts'] for r in entries), episodes=len(entries))
    return by_method


def pairwise(rows, reference, *, stratified):
    ours = {r['seed']: r for r in rows if r['policy'] == CANDIDATE}
    other = {r['seed']: r for r in rows if r['policy'] == reference}
    assert ours.keys() == other.keys()
    differences = []
    for seed, a in sorted(ours.items()):
        b = other[seed]
        assert all(a[k] == b[k] for k in ('budget', 'scenario', 'requests'))
        differences.append(dict(seed=seed, scenario=a['scenario'], budget=a['budget'],
                                done=a['done']-b['done'], coverage=(a['done']-b['done'])/a['requests'],
                                bytes=a['bytes']-b['bytes'], loss=a['test_loss']-b['test_loss']))
    cells = {(r['scenario'], r['budget']) for r in differences}
    ordered = [[r for r in differences if (r['scenario'], r['budget']) == c] for c in sorted(cells)] if stratified else [differences]
    rng = np.random.default_rng(108041)
    intervals = {}
    for metric in ('coverage', 'bytes', 'loss'):
        averages = np.zeros(20_000)
        for cell in ordered:
            values = [r[metric] for r in cell]
            averages += rng.choice(values, (len(averages), len(cell)), replace=True).sum(axis=1)/len(differences)
        intervals[metric] = np.quantile(averages, [.025, .975]).tolist()
    return dict(pairs=len(differences), done=sum(x['done'] for x in differences),
                bytes=mean(r['bytes'] for r in differences), loss=mean(r['loss'] for r in differences),
                coverage=mean(r['coverage'] for r in differences), ci=intervals, per_seed=differences)


def verify_matched(study, blocks, methods):
    index = {(r['seed'], r['policy']): r for r in study}
    assert len(index) == len(study) == len(blocks)*len(methods)
    for block in blocks:
        expected = None
        for key in methods:
            row = index[block['seed'], key]
            assert row['budget'] == block['budget'] and row['scenario'] == block['scenario']
            assert 0 <= row['bytes'] <= row['budget'] and row['decisions'] == 144
            requests = [(r['job'], r['deadline'], r['domain']) for r in row['rows']]
            assert row['done'] == sum(r['width'] is not None for r in row['rows'])
            assert abs(row['test_loss']-mean(r['test_loss'] for r in row['rows'])) < 1e-12
            if expected is None:
                expected = requests
            else:
                assert requests == expected


def verify_packaged(records, reproduced):
    match = {(r['seed'], r['policy']): r for r in reproduced}
    assert len(match) == len(records)
    for r in records:
        other = match[r['seed'], r['policy']]
        assert all(other[k] == r[k] for k in ('trace_sha256', 'bytes', 'done', 'requests', 'test_loss', 'val_loss'))


def tcp_journal(state, direct):
    matches = {}
    evidence = []
    for row in direct['results']:
        seed, name = row['seed'], row['policy']
        episode = state/'tcp'/f'{seed}_{name}'
        records = [json.loads(line) for line in (episode/'rounds.jsonl').read_text().splitlines()]
        hardware = [(r['slot'], r['context'], r['roster']) for r in records]
        assert hardware == matches.setdefault(seed, hardware)
        spent = 0
        assert row['ledger']['limit'] == row['budget'] and row['ledger']['reserved'] == 0
        assert row['deck_sha256'] == direct['certificates'][str(seed)]
        for slot, r in enumerate(records, 1):
            spent += r['bytes']
            assert r['slot'] == slot and spent <= r['prefix_cap'] <= row['budget']
            choice = r['choice'] or {}
            line = dict(seed=seed, policy=name, slot=slot, context=r['context'],
                        roster='-'.join(map(str, r['roster'])), prefix_cap=r['prefix_cap'], bytes=r['bytes'],
                        accepted=int(r['accepted']), censored=int(r['censored']), receipt_sha256=r.get('digest') or '')
            line.update(job=choice.get('job'), width=choice.get('width'), fund=choice.get('fund'),
                        partner='-'.join(map(str, choice.get('partner') or ())))
            evidence.append(line)
        assert len(records) == row['decisions'] and spent == row['bytes'] == row['ledger']['spent']
    return evidence


def fmt(value, digits=4):
    return f'{value:.{digits}f}'.replace('.', ',').replace('-', '−')


def table(rows, methods=METHODS):
    values = group(rows)
    lines = ['| Планировщик | Готово к сроку | Трафик на эпизод, МБ | Test log loss ↓ |', '|---|---:|---:|---:|']
    for key in methods:
        g = values[key]
        lines.append(f'| {LABELS[key]} | {g["done"]}/{g["requests"]} | {fmt(g["bytes"]/1e6, 3)} | {fmt(g["loss"])} |')
    return lines


def report(replays, direct, attribution, packaged, destination):
    original = replays['plan']
    assert direct['plan'] == original and attribution['plan_sha256'] == original['plan_sha256']
    verify_matched(replays['results'], original['replay'], METHODS)
    verify_matched(direct['results'], original['live'], METHODS)
    verify_matched(attribution['results'], [b for b in original['replay'] if b['budget'] == 6_000_000],
                   (CANDIDATE, 'independent'))
    verify_packaged(replays['results'], packaged['results'])
    tcp_tight = group([r for r in direct['results'] if r['budget'] == 6_000_000])
    replay_tight = group([r for r in replays['results'] if r['budget'] == 6_000_000])
    a, b = tcp_tight[CANDIDATE], tcp_tight['edf']
    c, d = replay_tight[CANDIDATE], replay_tight['edf']
    lines = ['# Результаты финальной архитектуры', '',
             f'При лимите 6 МБ прямой TCP‑тест дал {a["done"]}/{a["requests"]} завершённых заявок '
             f'при {fmt(a["bytes"]/1e6, 3)} МБ за эпизод у нашего метода. EDF завершил '
             f'{b["done"]}/{b["requests"]} при {fmt(b["bytes"]/1e6, 3)} МБ. '
             f'В повторе того же режима покрытие составило {c["done"]}/{c["requests"]} '
             f'против {d["done"]}/{d["requests"]}.', '',
             '![Покрытие и расход при 6 МБ](coverage_6mb.png)', '',
             f'Зафиксированный план `{original["plan_sha256"]}`. '
             f'На {len(original["live"])} новых парных TCP‑трассах выполнено {len(direct["results"])} эпизода и '
             f'{sum(r["attempts"] for r in direct["results"])} фактических попыток. '
             f'Повтор выполнен на {len(original["replay"])} независимых парных трассах. '
             f'Всего проверено {sum(r["decisions"] for r in replays["results"])} слотов планирования. '
             f'Код из этой ветки воспроизвёл хеши решений и все итоговые показатели '
             f'{len(replays["results"])} пар «трасса–метод».', '',
             'Сравнения используют Digits и USPS, одинаковые задачи, сроки, сертификаты и лимиты. '
             'Физические процессы TCP выполнялись на одном хосте с задаваемыми скоростями и паузами. '
             'В повторе стоимость и допуск выбираются из ранее измеренного распределения TCP. '
             'Единица статистического сравнения — парная трасса. Интервалы в JSON получены бутстрепом по трассам.', '',
             'Адаптация EDF сохраняет приоритет ближайшего срока. Адаптация RTDeepIoT использует динамическую '
             'программу выбора глубины в порядке сроков. CP‑SAT использует стандартный решатель в пересчитываемой '
             'модели слотов, байтов и прогнозируемых составов. Все внешние политики могут оплатить запасной базовый '
             'расчёт при тех же лимитах. [EDF](https://docs.kernel.org/scheduler/sched-deadline.html) · '
             '[RTDeepIoT](https://arxiv.org/abs/2011.01112) · [OR‑Tools](https://developers.google.com/optimization/scheduling/job_shop)', '']
    output = dict(plan_sha256=original['plan_sha256'], verified_packaged_replays=len(replays['results']), groups={})
    for label, study in (('tcp', direct['results']), ('replay', replays['results'])):
        title = 'Прямой TCP' if label == 'tcp' else 'Повтор TCP‑исходов'
        lines += [f'## {title}', '']
        for amount in sorted({r['budget'] for r in study}):
            rows = [r for r in study if r['budget'] == amount]
            aggregate = group(rows)
            lines += [f'### Лимит {amount//1_000_000} МБ', '',
                      f'Число парных трасс — {aggregate[CANDIDATE]["episodes"]}.', '',
                      *table(rows), '']
            effects = {k: pairwise(rows, k, stratified=label == 'replay') for k in METHODS if k != CANDIDATE}
            output['groups'][f'{label}_{amount}'] = dict(summary=aggregate, paired=effects)
    tape = attribution['results']
    effects = pairwise(tape, 'independent', stratified=True)
    output['attribution'] = dict(summary=group(tape), paired=effects)
    lines += ['## Вклад совместного прогноза при лимите 6 МБ', '',
              'В контрольном повторе каждому действию назначили прирост вероятности завершения одной заявки. '
              'Расчёт использовал те же доступные действия и лимиты. PD‑LinUCB для дополнительных попыток совпадал. '
              'Точный совместный прогноз учитывает конкурирующие заявки на один будущий состав.', '',
              *table(tape, (CANDIDATE, 'independent')), '',
              f'Парная разность test log loss {fmt(effects["loss"])}, '
              f'95% бутстреп‑интервал от {fmt(effects["ci"]["loss"][0])} до {fmt(effects["ci"]["loss"][1])}. '
              f'Разность готовых заявок {effects["done"]:+d}, разность среднего трафика {fmt(effects["bytes"]/1e6, 3)} МБ.', '',
              'При 6 МБ фонд улучшений меньше расчётной квоты одной базовой передачи. Этот режим измеряет эффект '
              'размещения базовых задач по сертифицированным составам. Для оценки отдельного вклада PD‑LinUCB '
              'нужен режим, в котором фонд улучшений используется. Перенос результатов на большее число устройств и независимые физические '
              'узлы требует отдельной проверки.', '']
    (destination/'RESULTS_RU.md').write_text('\n'.join(lines), encoding='utf-8')
    (destination/'effects.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    with (destination/'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for label, rows in (('tcp', direct['results']), ('replay', replays['results']), ('attribution', tape)):
            writer.writerows(dict(r, series=label) for r in rows)


def main(args):
    replay = load(args.state/'replay_results.json')
    tcp = load(args.state/'tcp_results.json')
    attribution = load(args.state/'attribution_results.json')
    packaged = load(args.state/'packaged-replay'/'replay_results.json')
    journal = tcp_journal(args.state, tcp)
    args.output.mkdir(parents=True, exist_ok=True)
    report(replay, tcp, attribution, packaged, args.output)
    with (args.output/'tcp-slots.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=ROUND_COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(journal)
    path = args.output/'tcp-slots.csv'
    path.with_suffix('.csv.gz').write_bytes(gzip.compress(path.read_bytes(), mtime=0))
    path.unlink()
    checksums = {p.name: sha256(p.read_bytes()).hexdigest()
                 for p in (args.output/'episodes.csv', args.output/'effects.json', args.output/'tcp-slots.csv.gz')}
    (args.output/'sha256.json').write_text(json.dumps(checksums, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())

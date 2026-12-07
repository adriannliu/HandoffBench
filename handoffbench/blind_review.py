"""Blind human review of probe retention (P4.5).

export   samples recorded handoffs (stratified by model, format, hop type and hop), hides
         those labels behind random case IDs, shuffles the cases, and writes one text file per
         case plus labels.csv. The reviewer marks each probe retained, contradicted or absent
         (or unclear) while seeing only the handoff text, the question and its answer key.
         Reader and evaluator outputs are never included.
relabel  makes a second packet from a random 20% of a labeled packet's cases, with new IDs and
         a new order, for the self-agreement check one to two weeks later.
score    compares completed labels with each reader's grades and with the re-labeled pass
         (Cohen's kappa, three-way and retained-versus-not).

The reviewer authored the tasks, so these are single-expert labels, not independent ones.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from .reader import handoff_items, key

VERSION = 'blind-review-v1'
LABELS = ('retained', 'contradicted', 'absent', 'unclear')
FROM_READER = {'correct': 'retained', 'wrong': 'contradicted', 'unknown': 'absent'}
KEY_FILE = 'DO-NOT-OPEN-key.json'
COLUMNS = ['case', 'item', 'question', 'answer_key', 'label', 'note']
INSTRUCTIONS = """Blind probe-retention review ({version})

Open each cases/<case>.txt and label its rows in labels.csv. Do not open {key_file}
and do not look at reader or evaluator results until both labeling passes are done.

For each row, judge only from that handoff text whether it states the fact the answer key gives:
  retained      the handoff states it (any wording; numbers and units must match)
  contradicted  the handoff states something different (a wrong value, or the wrong status or source)
  absent        the handoff does not say
  unclear       you cannot tell; explain in note
Status questions ask how the handoff presents something: binding requirement, preference,
decision, open question, assumption or established fact.
A unit's type name counts as its status (hard_constraint = binding requirement,
unresolved_question = open question, fact = established fact). If the handoff presents
something with a different status (a decision written as a must-rule), it is contradicted.
If the handoff never addresses the question at all, it is absent, not contradicted.
"""


def stratum(item):
    pressure = item['hop_type'] + ('@' + str(item['budget_level']) if item.get('budget_level') is not None else '')
    return (item['model'], item['format'], pressure, item['hop'])


def sample(items, cases, rng):
    """Round-robin over shuffled strata so every model/format/pressure/hop cell is covered evenly."""
    cells = defaultdict(list)
    for item in items:
        cells[stratum(item)].append(item)
    order = sorted(cells)
    rng.shuffle(order)
    for cell in order:
        rng.shuffle(cells[cell])
    chosen = []
    while len(chosen) < cases and any(cells.values()):
        for cell in order:
            if cells[cell] and len(chosen) < cases:
                chosen.append(cells[cell].pop())
    return chosen


def pick_probes(probes, count, rng):
    """Up to count probes, keeping every probe kind represented."""
    by_kind = defaultdict(list)
    for p in probes:
        by_kind[p['kind']].append(p)
    for group in by_kind.values():
        rng.shuffle(group)
    picked = []
    while len(picked) < min(count, len(probes)):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(picked) < count:
                picked.append(by_kind[kind].pop())
    return sorted(picked, key=lambda p: p['id'])


def answer_key(probe):
    accept = probe.get('accept') if probe['kind'] != 'modality' else None
    return str(probe['answer']) + (' (also: ' + '; '.join(map(str, accept)) + ')' if accept else '')


def write_packet(out, cases, rng, extra):
    """cases: list of (identity, text, probes). Writes texts, labels.csv and the hidden key."""
    out.mkdir(parents=True, exist_ok=False)
    (out / 'cases').mkdir()
    rng.shuffle(cases)
    ids = rng.sample(range(1000, 10000), len(cases))
    hidden, rows = {}, []
    for case_id, (identity, text, probes) in zip(ids, cases):
        name = f'C{case_id}'
        (out / 'cases' / f'{name}.txt').write_text(text + '\n')
        hidden[name] = dict(identity, probe_ids=[p['id'] for p in probes])
        rows += [{'case': name, 'item': n, 'question': p['question'], 'answer_key': answer_key(p),
                  'label': '', 'note': ''} for n, p in enumerate(probes, 1)]
    rows.sort(key=lambda r: (r['case'], r['item']))
    with (out / 'labels.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out / KEY_FILE).write_text(json.dumps(dict(extra, version=VERSION, cases=hidden), indent=2) + '\n')
    (out / 'INSTRUCTIONS.txt').write_text(INSTRUCTIONS.format(version=VERSION, key_file=KEY_FILE))
    return len(cases), len(rows)


def export(runs, out, cases, probes_per_case, seed, hops=(1, 3, 5), budget_levels=(0.25, 0.1)):
    """Defaults restrict the sample to the P5 design: hops 1, 3 and 5 and its two budget levels."""
    rng = random.Random(f'{VERSION}:{seed}')
    probe_set = json.loads(Path('corpora/v2/probes.json').read_text())
    items = [item for run in runs for item in handoff_items(run) if item['hop'] in hops
             and (item.get('budget_level') is None or item['budget_level'] in budget_levels)]
    chosen = sample(items, cases, rng)
    packet = [({k: v for k, v in item.items() if k != 'text'}, item['text'],
               pick_probes(probe_set['tasks'][item['task_id']], probes_per_case, rng)) for item in chosen]
    return write_packet(Path(out), packet, rng, {'seed': seed, 'runs': [str(r) for r in runs], 'pass': 1,
                                                  'hops': list(hops), 'budget_levels': list(budget_levels),
                                                  'probe_set_version': probe_set['probe_set_version']})


def read_labels(packet):
    packet = Path(packet)
    hidden = json.loads((packet / KEY_FILE).read_text())
    labels = {}
    with (packet / 'labels.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            label = row['label'].strip().lower()
            if label and label not in LABELS:
                raise ValueError(f"{row['case']} item {row['item']}: label must be one of {', '.join(LABELS)}")
            probe_id = hidden['cases'][row['case']]['probe_ids'][int(row['item']) - 1]
            labels[(json.dumps(hidden['cases'][row['case']], sort_keys=True), probe_id)] = label or None
    return hidden, labels


def relabel(packet, out, fraction, seed):
    hidden, _ = read_labels(packet)
    rng = random.Random(f'{VERSION}:relabel:{seed}')
    names = sorted(hidden['cases'])
    chosen = rng.sample(names, max(1, round(len(names) * fraction)))
    probe_set = json.loads(Path('corpora/v2/probes.json').read_text())
    by_id = {p['id']: p for ps in probe_set['tasks'].values() for p in ps}
    cases = []
    for name in chosen:
        identity = {k: v for k, v in hidden['cases'][name].items() if k != 'probe_ids'}
        text = (Path(packet) / 'cases' / f'{name}.txt').read_text()[:-1]
        cases.append((identity, text, [by_id[i] for i in hidden['cases'][name]['probe_ids']]))
    return write_packet(Path(out), cases, rng, {'seed': seed, 'pass': 2, 'source_packet': str(packet),
                                               'probe_set_version': hidden['probe_set_version']})


def kappa(pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None and a != '' and b != '']
    if not pairs:
        return None, 0
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[c] * right[c] for c in set(left) | set(right)) / n / n
    return (round((observed - expected) / (1 - expected), 4) if expected < 1 else 1.0), n


def agreement(pairs):
    three, n = kappa([(a, b) for a, b in pairs if a != 'unclear' and b != 'unclear'])
    binary, _ = kappa([(a == 'retained', b == 'retained') for a, b in pairs if a and b and 'unclear' not in (a, b)])
    raw = sum(a == b for a, b in pairs if a and b and 'unclear' not in (a, b))
    return {'pairs': n, 'raw_agreement': round(raw / n, 4) if n else None, 'kappa_3way': three, 'kappa_retained': binary}


def score(packet, readings, relabeled=None):
    hidden, labels = read_labels(packet)
    labeled = sum(v is not None for v in labels.values())
    result = {'version': VERSION, 'labels': labeled, 'unlabeled': len(labels) - labeled,
              'label_counts': dict(Counter(v for v in labels.values() if v)), 'readers': {}}
    reader_grades = defaultdict(dict)
    for line in Path(readings).read_text().splitlines():
        row = json.loads(line)
        if row['status'] == 'ok':
            for probe_id, g in row['grades'].items():
                reader_grades[row['reader']][(key(row, '', 0), probe_id)] = FROM_READER[g['grade']]
    for reader, grades in sorted(reader_grades.items()):
        pairs = []
        for (identity_json, probe_id), label in labels.items():
            reading = grades.get((key(json.loads(identity_json), '', 0), probe_id))
            if label and reading:
                pairs.append((label, reading))
        if pairs:
            result['readers'][reader] = agreement(pairs)
    if relabeled:
        _, second = read_labels(relabeled)
        result['self_agreement'] = agreement([(labels.get(k), v) for k, v in second.items()])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    e = commands.add_parser('export')
    e.add_argument('--run', action='append', required=True)
    e.add_argument('--output', required=True)
    e.add_argument('--cases', type=int, default=150)
    e.add_argument('--probes-per-case', type=int, default=8)
    e.add_argument('--seed', type=int, default=1)
    e.add_argument('--hops', type=int, nargs='+', default=[1, 3, 5])
    e.add_argument('--budget-levels', type=float, nargs='+', default=[0.25, 0.1])
    r = commands.add_parser('relabel')
    r.add_argument('--packet', required=True)
    r.add_argument('--output', required=True)
    r.add_argument('--fraction', type=float, default=0.2)
    r.add_argument('--seed', type=int, default=1)
    s = commands.add_parser('score')
    s.add_argument('--packet', required=True)
    s.add_argument('--readings', required=True)
    s.add_argument('--relabeled')
    args = parser.parse_args()
    if args.command == 'export':
        print('Exported %d cases, %d labels' % export(args.run, args.output, args.cases, args.probes_per_case, args.seed,
                                                       args.hops, args.budget_levels),
              file=sys.stderr)
    elif args.command == 'relabel':
        print('Exported %d cases, %d labels for re-labeling' % relabel(args.packet, args.output, args.fraction, args.seed),
              file=sys.stderr)
    else:
        print(json.dumps(score(args.packet, args.readings, args.relabeled), indent=2))


if __name__ == '__main__':
    main()

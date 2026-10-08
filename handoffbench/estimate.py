"""Cost dry-run: estimate tokens and cost for a config from token usage measured in pilot runs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from .budget import hop_type, pressures
from .conditions import condition_state
from .formats import PROSE_FORMATS, initial_payload, protocol


def family(fmt):
    return 'prose' if fmt in PROSE_FORMATS else 'structured'


def chain_tokens(row):
    """Input and output tokens of every call in a chain, including budget measurement calls."""
    tokens = [0, 0]
    for event in row['transfers'] + [row.get('execution', {})]:
        usage = (event.get('response') or {}).get('usage') or {}
        tokens[0] += usage.get('prompt_tokens') or 0
        tokens[1] += usage.get('completion_tokens') or 0
        tokens[0] += event.get('handoff_tokens') or 0  # one measurement call per budgeted handoff
    tokens[0] += row.get('source_tokens') or 0
    return tokens


def source_size(tasks, config):
    selected = protocol(config)
    sizes = [len(initial_payload(condition_state(t, 'full'), 'json', selected)) for t in tasks]
    return sum(sizes) / len(sizes)


def measure(run_dirs):
    """Mean tokens per chain keyed by (model, hop_type, level, family, hops), plus pilot task size."""
    totals = defaultdict(lambda: [0, 0, 0])
    sizes = []
    for run in run_dirs:
        run = Path(run)
        config = json.loads((run / 'manifest.json').read_text())['config']
        tasks = json.loads((run / 'tasks.json').read_text())
        if any(t.get('corpus_version', '1.0') != '2.0' for t in tasks):
            raise ValueError(f'{run} is not a v2 run; estimates must come from the v2 corpus')
        sizes.append(source_size(tasks, config))
        for line in (run / 'results.jsonl').read_text().splitlines():
            row = json.loads(line)
            if 'provider_error' in row or row.get('context_condition', 'full') != 'full':
                continue
            key = (row['model'], hop_type(row), row.get('budget_level'), family(row['format']), row['hops'])
            tokens = chain_tokens(row)
            totals[key][0] += tokens[0]
            totals[key][1] += tokens[1]
            totals[key][2] += 1
    means = {k: (i / n, o / n) for k, (i, o, n) in totals.items()}
    return means, sum(sizes) / len(sizes)


def lookup(means, key):
    """Exact measurement, else the nearest measured hop count scaled by calls per chain."""
    if key in means:
        return means[key], 'measured'
    model, kind, level, fam, hops = key
    if hops == 0:
        # Hop 0 executes the shared source directly, so format family does not matter.
        other = (model, kind, level, 'structured' if fam == 'prose' else 'prose', hops)
        if other in means:
            return means[other], 'measured'
    near = [k for k in means if k[:4] == (model, kind, level, fam)]
    if not near:
        return None, 'missing'
    nearest = min(near, key=lambda k: abs(k[4] - hops))
    scale = (hops + 1) / (nearest[4] + 1)
    i, o = means[nearest]
    return (i * scale, o * scale), f'scaled from hop {nearest[4]}'


def estimate(config, tasks, means, pilot_size, prices):
    scale = source_size(tasks, config) / pilot_size
    cells = len(tasks) * len(config.get('context_conditions', ['full'])) * config['repeats']
    report, missing = {}, set()
    for model in config['models']:
        price = prices[model]
        entry = {'chains': 0, 'input_tokens': 0.0, 'output_tokens': 0.0, 'scaled_cells': 0}
        for fmt in config['formats']:
            for hops in config['hops']:
                for kind, level in ([('none', None)] if hops == 0 else pressures(config)):
                    value, how = lookup(means, (model, kind, level, family(fmt), hops))
                    if value is None:
                        missing.add((model, kind, level, family(fmt), hops))
                        continue
                    entry['chains'] += cells
                    entry['input_tokens'] += value[0] * scale * cells
                    entry['output_tokens'] += value[1] * scale * cells
                    entry['scaled_cells'] += how != 'measured'
        entry['cost_usd'] = (entry['input_tokens'] * price['input_per_million']
                             + entry['output_tokens'] * price['output_per_million']) / 1e6
        report[model] = entry
    return {'models': report, 'total_cost_usd': sum(e['cost_usd'] for e in report.values()),
            'task_size_scale': scale, 'missing': sorted(map(list, missing), key=str)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--pilot', nargs='+', required=True, help='v2 pilot run directories')
    parser.add_argument('--prices', default='experiments/prices.json')
    parser.add_argument('--tasks', help='Task directory (default: the config\'s tasks key)')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    prices = json.loads(Path(args.prices).read_text())['models']
    tasks = [json.loads(p.read_text()) for p in sorted(Path(args.tasks or config.get('tasks', 'tasks')).glob('*.json'))]
    if 'task_ids' in config:
        tasks = [t for t in tasks if t['state']['task_id'] in config['task_ids']]
    means, pilot_size = measure(args.pilot)
    result = estimate(config, tasks, means, pilot_size, prices)
    for model, e in result['models'].items():
        print(f"{model:34} {e['chains']:6d} chains  {e['input_tokens']/1e6:8.1f}M in  "
              f"{e['output_tokens']/1e6:7.1f}M out  ${e['cost_usd']:9.2f}  ({e['scaled_cells']} cells interpolated)")
    print(f"total ${result['total_cost_usd']:.2f}; task-size scale {result['task_size_scale']:.2f}")
    if result['missing']:
        print('No pilot data (excluded from the total):', result['missing'])


if __name__ == '__main__':
    main()

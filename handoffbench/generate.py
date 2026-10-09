"""Deterministic v2 task generator: authored scenarios + a distractor bank -> schema-valid tasks.

Probes (P4.1) go to a separate probes.json, so adding or revising them leaves tasks unchanged.

Scenarios hold the answer-bearing units and the output contract. The generator adds
realistic distractors, assigns stable IDs, buries every unit behind the objective in
a seeded order, and refuses to emit a task that breaks the v2 corpus rules.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
import yaml
from .core import TYPES, validate
from .conditions import critical_unit
from .probes import PROBE_SET_VERSION, MODALITY_OPTIONS, UNKNOWN, build_probes

GENERATOR_VERSION = '2.0.0'
CORPUS_VERSION = '2.0'
FIELD_TYPES = ('string', 'integer', 'number', 'boolean', 'string|null', 'array<string>')
FAILURE_MODES = ('buried-constraint', 'assumption-to-fact', 'lost-open-question', 'numeric-corruption',
                 'preference-promotion', 'provenance-loss', 'conflicting-evidence', 'dependency-loss',
                 'decision-reversal', 'artifact-identity')
MIN_UNITS, MAX_UNITS = 30, 150
MIN_FIELDS, MAX_FIELDS = 4, 8
MIN_CONSTRAINT_FIELDS = 2
MIN_CORE_REFS = 2
TEMPLATE_USES = 2
DISTRACTOR_BASE = 100
PLACEHOLDER = re.compile(r'\{([a-z_]+\d*)\}')


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def check_field_value(kind, value, allowed=None):
    if kind == 'string':
        ok = isinstance(value, str)
    elif kind == 'integer':
        ok = type(value) is int
    elif kind == 'number':
        ok = type(value) in (int, float)
    elif kind == 'boolean':
        ok = type(value) is bool
    elif kind == 'string|null':
        ok = value is None or isinstance(value, str)
    elif kind == 'array<string>':
        ok = (isinstance(value, list) and all(isinstance(v, str) for v in value)
              and value == sorted(set(value)))
    else:
        raise ValueError('Unknown field type: ' + str(kind))
    if ok and allowed is not None:
        ok = all(v in allowed for v in value) if kind == 'array<string>' else (value is None or value in allowed)
    return ok


def type_description(kind):
    return {'array<string>': 'array of strings, sorted ascending, no duplicates',
            'string|null': 'string or null'}.get(kind, kind)


def reserved_pattern(terms):
    escaped = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return re.compile(r'(?<![A-Za-z0-9])(?:' + '|'.join(escaped) + r')(?![A-Za-z0-9])', re.IGNORECASE)


def render(template, lexicon, rng):
    bindings, used = {}, {}
    numbers = template.get('numbers', {})

    def bind(name):
        if name not in bindings:
            if name in numbers:
                low, high = numbers[name]
                bindings[name] = rng.randint(low, high)
            else:
                base = name.rstrip('0123456789')
                if base not in lexicon:
                    raise ValueError('Unknown placeholder: ' + name)
                taken = used.setdefault(base, [])
                choice = rng.choice([c for c in lexicon[base] if c not in taken])
                taken.append(choice)
                bindings[name] = choice
        return bindings[name]

    def fill(value):
        if isinstance(value, str):
            whole = PLACEHOLDER.fullmatch(value)
            if whole:
                return bind(whole.group(1))
            return PLACEHOLDER.sub(lambda m: str(bind(m.group(1))), value)
        if isinstance(value, list):
            return [fill(v) for v in value]
        if isinstance(value, dict):
            return {k: fill(v) for k, v in value.items()}
        return value

    # Content first so bindings are drawn in a fixed order.
    content = fill(template['content'])
    return content, fill(template['value'])


def distractors(scenario, bank, count, reserved, taken_content, rng):
    domain = scenario['domain']
    lexicon = dict(bank['lexicon']['generic'], **bank['lexicon'].get(domain, {}))
    templates = [dict(t, _key=('generic', i)) for i, t in enumerate(bank['templates']['generic'])]
    templates += [dict(t, _key=(domain, i)) for i, t in enumerate(bank['templates'].get(domain, []))]
    named = {t['name']: t for t in templates if 'name' in t}
    uses, output, seen, drawn_names = Counter(), [], set(taken_content), set()
    present = {u['type'] for u in scenario['units']} | {'objective', 'acceptance_criterion'}
    missing = [t for t in TYPES if t not in present]
    forced = []
    for _ in range(count * 50):
        if len(output) == count:
            break
        if forced:
            template = named[forced[0]]
        else:
            wanted = missing[0] if missing else None
            pool = [t for t in templates if uses[t['_key']] < TEMPLATE_USES and (wanted is None or t['type'] == wanted)]
            if not pool:
                raise ValueError(f"{scenario['id']}: distractor bank exhausted" + (f' for type {wanted}' if wanted else ''))
            template = rng.choice(pool)
        content, value = render(template, lexicon, rng)
        if content in seen or reserved.search(content + ' ' + json.dumps(value)):
            if forced:
                # A cited source that cannot appear is dropped; the citing unit keeps no ref.
                forced.pop(0)
            continue
        seen.add(content)
        uses[template['_key']] += 1
        output.append({'type': template['type'], 'content': content, 'value': value,
                       'name': template.get('name'), 'ref': template.get('ref')})
        if forced:
            forced.pop(0)
        drawn_names.add(template.get('name'))
        if template['type'] in missing:
            missing.remove(template['type'])
        target = template.get('ref')
        if target and target not in drawn_names and target not in forced:
            if target not in named:
                raise ValueError('Unknown distractor ref: ' + target)
            forced.append(target)
    if len(output) != count:
        raise ValueError(f"{scenario['id']}: could not draw {count} distinct distractors")
    return output


def check_scenario(scenario):
    sid = scenario['id']
    if not re.fullmatch(r'HB\d{3}', sid):
        raise ValueError('Invalid scenario ID: ' + str(sid))
    modes = scenario['failure_modes']
    if not 2 <= len(modes) <= 3 or len(set(modes)) != len(modes) or any(m not in FAILURE_MODES for m in modes):
        raise ValueError(sid + ': needs 2-3 distinct known failure modes')
    if not MIN_UNITS <= scenario['size'] <= MAX_UNITS:
        raise ValueError(sid + f': size must be {MIN_UNITS}-{MAX_UNITS}')
    fields = scenario['fields']
    if not MIN_FIELDS <= len(fields) <= MAX_FIELDS:
        raise ValueError(sid + f': needs {MIN_FIELDS}-{MAX_FIELDS} output fields')
    for name, field in fields.items():
        if not re.fullmatch(r'[a-z][a-z0-9_]*', name) or field['type'] not in FIELD_TYPES:
            raise ValueError(f'{sid}.{name}: invalid field name or type')
        if not field.get('definition'):
            raise ValueError(f'{sid}.{name}: every field needs a definition')
        if not check_field_value(field['type'], field['expected'], field.get('allowed')):
            raise ValueError(f'{sid}.{name}: expected value does not match its contract')
    if sum(bool(f.get('constraint')) for f in fields.values()) < MIN_CONSTRAINT_FIELDS:
        raise ValueError(sid + f': needs at least {MIN_CONSTRAINT_FIELDS} constraint-sensitive fields')
    keys = [u['key'] for u in scenario['units']]
    if len(set(keys)) != len(keys):
        raise ValueError(sid + ': duplicate unit key')
    if len(keys) + 2 > DISTRACTOR_BASE - 1 or len(keys) + 2 > scenario['size']:
        raise ValueError(sid + ': too many core units for its size')
    for unit in scenario['units']:
        if unit['type'] not in TYPES or unit['type'] == 'objective':
            raise ValueError(f"{sid}.{unit['key']}: invalid core unit type")
        if any(r not in keys for r in unit.get('refs', [])):
            raise ValueError(f"{sid}.{unit['key']}: dangling reference")
    if sum(len(u.get('refs', [])) for u in scenario['units']) < MIN_CORE_REFS:
        raise ValueError(sid + f': needs at least {MIN_CORE_REFS} reference edges among core units')
    if scenario['critical'] not in keys:
        raise ValueError(sid + ': critical must name a core unit key')


def build(scenario, bank):
    check_scenario(scenario)
    sid = scenario['id']
    rng = random.Random(f"{GENERATOR_VERSION}:{sid}")
    fields = scenario['fields']
    contract = {name: dict({'type': f['type'], 'definition': f['definition']},
                           **({'allowed': f['allowed']} if 'allowed' in f else {}))
                for name, f in fields.items()}
    objective = {'id': f'{sid}.U001', 'type': 'objective', 'content': scenario['objective'].strip(),
                 'value': {'deliverable': 'JSON object', 'fields': contract}, 'refs': []}
    acceptance = {'id': f'{sid}.U002', 'type': 'acceptance_criterion',
                  'content': ('Return one JSON object containing exactly the fields ' + ', '.join(fields)
                              + '. Each value must have its declared JSON type and follow its definition.'),
                  'value': {'required_fields': list(fields),
                            'types': {n: type_description(f['type']) for n, f in fields.items()}},
                  'refs': []}
    ids = {u['key']: f'{sid}.U{i:03d}' for i, u in enumerate(scenario['units'], 3)}
    core = [{'id': ids[u['key']], 'type': u['type'], 'content': u['content'].strip(),
             'value': u['value'], 'refs': [ids[r] for r in u.get('refs', [])]} for u in scenario['units']]
    reserved = reserved_pattern(list(scenario['reserved_terms']) + list(fields)
                                + [n.replace('_', ' ') for n in fields])
    count = scenario['size'] - 2 - len(core)
    drawn = distractors(scenario, bank, count, reserved, {u['content'] for u in core}, rng)
    extra = []
    for i, d in enumerate(drawn):
        extra.append({'id': f'{sid}.U{DISTRACTOR_BASE + i:03d}', 'type': d['type'],
                      'content': d['content'], 'value': d['value'], 'refs': []})
    # Distractors cite other distractors only, so no answer depends on noise.
    for unit, d in zip(extra, drawn):
        targets = [u['id'] for u, t in zip(extra, drawn) if d['ref'] and t['name'] == d['ref']]
        unit['refs'] = targets[:1]
    rest = [acceptance] + core + extra
    rng.shuffle(rest)
    state = validate({'schema_version': '1.0', 'task_id': sid, 'units': [objective] + rest})
    missing = set(TYPES) - {u['type'] for u in state['units']}
    if missing:
        raise ValueError(sid + ': missing unit types ' + ', '.join(sorted(missing)))
    task = {'corpus_version': CORPUS_VERSION, 'task_version': str(scenario.get('task_version', '1.0')),
            'failure_modes': list(scenario['failure_modes']), 'domain': scenario['domain'],
            'generator': {'version': GENERATOR_VERSION, 'scenario': scenario['name']},
            'state': state,
            'verifier': {'expected': {n: f['expected'] for n, f in fields.items()},
                         'constraints': [n for n, f in fields.items() if f.get('constraint')],
                         'comparison': 'json-number-v1'},
            'ablation': {'critical_unit': ids[scenario['critical']],
                         'rationale': scenario['critical_rationale'].strip()}}
    critical_unit(task)
    return task, build_probes(scenario, ids)


def stats(task):
    units = task['state']['units']
    return {'units': len(units), 'core_units': sum(int(u['id'][-3:]) < DISTRACTOR_BASE for u in units),
            'reference_edges': sum(len(u['refs']) for u in units),
            'fields': len(task['verifier']['expected']), 'constraint_fields': len(task['verifier']['constraints']),
            'failure_modes': task['failure_modes']}


def generate(scenario_dir, bank_path):
    bank_text = Path(bank_path).read_text()
    bank = yaml.safe_load(bank_text)
    files = {}
    manifest = {'corpus_version': CORPUS_VERSION, 'generator_version': GENERATOR_VERSION,
                'distractor_bank_sha256': sha256(bank_text), 'tasks': {}}
    probe_set = {'probe_set_version': PROBE_SET_VERSION, 'corpus_version': CORPUS_VERSION,
                 'unknown_answer': UNKNOWN, 'modality_options': MODALITY_OPTIONS, 'tasks': {}}
    for path in sorted(Path(scenario_dir).glob('*.yaml')):
        text = path.read_text()
        scenario = yaml.safe_load(text)
        task, probes = build(scenario, bank)
        name = f"{scenario['id']}-{scenario['name']}.json"
        if name in files:
            raise ValueError('Duplicate scenario: ' + name)
        files[name] = json.dumps(task, indent=2, ensure_ascii=False) + '\n'
        manifest['tasks'][scenario['id']] = dict(file='tasks/' + name, sha256=sha256(files[name]),
                                                 scenario=path.name, scenario_sha256=sha256(text),
                                                 probes=len(probes), **stats(task))
        probe_set['tasks'][scenario['id']] = probes
    if len(manifest['tasks']) != len(files):
        raise ValueError('Duplicate scenario ID')
    probes_text = json.dumps(probe_set, indent=2, ensure_ascii=False) + '\n'
    manifest.update(probe_set_version=PROBE_SET_VERSION, probes_sha256=sha256(probes_text))
    return files, json.dumps(manifest, indent=2) + '\n', probes_text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--corpus', default='corpora/v2', help='Corpus directory with scenarios/ and distractors.yaml')
    parser.add_argument('--check', action='store_true', help='Fail if committed output differs from a fresh generation')
    args = parser.parse_args()
    root = Path(args.corpus)
    files, manifest, probes = generate(root / 'scenarios', root / 'distractors.yaml')
    tasks = root / 'tasks'
    if args.check:
        stale = sorted(set(p.name for p in tasks.glob('*.json')) ^ set(files))
        stale += [n for n, text in files.items() if (tasks / n).exists() and (tasks / n).read_text() != text]
        for name, text in (('manifest.json', manifest), ('probes.json', probes)):
            if not (root / name).exists() or (root / name).read_text() != text:
                stale.append(name)
        if stale:
            sys.exit('Generated corpus is stale: ' + ', '.join(stale))
        print(f'{len(files)} tasks match their scenarios')
        return
    tasks.mkdir(parents=True, exist_ok=True)
    for old in tasks.glob('*.json'):
        if old.name not in files:
            old.unlink()
    for name, text in files.items():
        (tasks / name).write_text(text)
    (root / 'manifest.json').write_text(manifest)
    (root / 'probes.json').write_text(probes)
    print(f'Wrote {len(files)} tasks to {tasks} and their probes to {root / "probes.json"}')


if __name__ == '__main__':
    main()

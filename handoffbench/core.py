import json
import re
import yaml

TYPES = ('objective', 'hard_constraint', 'preference', 'fact', 'assumption',
         'decision', 'unresolved_question', 'dependency', 'acceptance_criterion',
         'artifact', 'provenance')
FORMATS = ('markdown', 'json', 'yaml')


def corpus_version(task):
    """Task corpora are separate experiments; v1 tasks predate the field."""
    return task.get('corpus_version', '1.0')


def validate(state):
    if not isinstance(state, dict) or set(state) != {'schema_version', 'task_id', 'units'}:
        raise ValueError('State requires exactly schema_version, task_id, units')
    if state['schema_version'] != '1.0' or not re.fullmatch(r'HB\d{3}', state['task_id']):
        raise ValueError('Unsupported version or task ID')
    if not isinstance(state['units'], list):
        raise ValueError('units must be a list')
    seen = set()
    for unit in state['units']:
        if not isinstance(unit, dict) or set(unit) != {'id', 'type', 'content', 'value', 'refs'}:
            raise ValueError('Invalid unit fields')
        if not re.fullmatch(re.escape(state['task_id']) + r'\.U\d{3}', unit['id']):
            raise ValueError('Invalid stable unit ID')
        if unit['id'] in seen or unit['type'] not in TYPES:
            raise ValueError('Duplicate ID or unknown semantic type')
        seen.add(unit['id'])
        if not isinstance(unit['content'], str) or not isinstance(unit['refs'], list):
            raise ValueError('Invalid content or refs')
        if any(not isinstance(ref, str) for ref in unit['refs']):
            raise ValueError('References must be IDs')
        # Reject YAML-native dates, sets, non-finite numbers and other non-JSON values.
        json.dumps(unit['value'], allow_nan=False)
    if any(ref not in seen for unit in state['units'] for ref in unit['refs']):
        raise ValueError('Dangling reference')
    return state


def encode(state, format):
    validate(state)
    if format == 'json':
        return json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False)
    if format == 'yaml':
        return yaml.safe_dump(state, sort_keys=False, allow_unicode=True)
    if format != 'markdown':
        raise ValueError('Unknown format')
    lines = ['# ' + state['task_id'], '', '- schema_version: "1.0"']
    for unit in state['units']:
        lines += ['', '## ' + unit['id']]
        lines += ['- ' + key + ': ' + json.dumps(unit[key], ensure_ascii=False)
                  for key in ('type', 'content', 'value', 'refs')]
    return '\n'.join(lines)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate key: ' + str(key))
        result[key] = value
    return result


class UniqueLoader(yaml.SafeLoader):
    pass


def _yaml_mapping(loader, node):
    return _unique((loader.construct_object(k), loader.construct_object(v)) for k, v in node.value)


UniqueLoader.add_constructor('tag:yaml.org,2002:map', _yaml_mapping)


def decode(text, format):
    if format == 'json':
        state = json.loads(text, object_pairs_hook=_unique)
    elif format == 'yaml':
        state = yaml.load(text, Loader=UniqueLoader)
    elif format == 'markdown':
        state = {'units': []}
        current = state
        for line in text.splitlines():
            if not line.strip():
                continue
            if line.startswith('# '):
                if 'task_id' in state:
                    raise ValueError('Duplicate title')
                state['task_id'] = line[2:]
            elif line.startswith('## '):
                current = {'id': line[3:]}
                state['units'].append(current)
            elif line.startswith('- ') and ': ' in line:
                key, value = line[2:].split(': ', 1)
                if key in current:
                    raise ValueError('Duplicate field')
                current[key] = json.loads(value, object_pairs_hook=_unique)
            else:
                raise ValueError('Unexpected Markdown line')
    else:
        raise ValueError('Unknown format')
    return validate(state)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def score(gold, observed):
    """Deterministic registered-value fidelity; content paraphrases are not judged."""
    validate(gold)
    validate(observed)
    if observed['task_id'] != gold['task_id']:
        raise ValueError('Task identity changed')
    expected = {u['id']: u for u in gold['units']}
    actual = {u['id']: u for u in observed['units']}
    retained, mutated, type_changed, refs_changed, content_changed = [], [], [], [], []
    for uid in sorted(expected.keys() & actual.keys()):
        a, b = expected[uid], actual[uid]
        same_value = canonical(a['value']) == canonical(b['value'])
        same_type = a['type'] == b['type']
        same_refs = set(a['refs']) == set(b['refs'])
        if same_value and same_type and same_refs:
            retained.append(uid)
        if not same_value:
            mutated.append(uid)
        if not same_type:
            type_changed.append(uid)
        if not same_refs:
            refs_changed.append(uid)
        if a['content'] != b['content']:
            content_changed.append(uid)
    dropped = sorted(expected.keys() - actual.keys())
    hallucinated = sorted(actual.keys() - expected.keys())
    n = len(expected)
    return dict(retained=retained, dropped=dropped, mutated=mutated,
                hallucinated=hallucinated, type_changed=type_changed,
                refs_changed=refs_changed, content_changed=content_changed,
                semantic_retention=len(retained) / n if n else 1.0,
                mutation_rate=len(mutated) / n if n else 0.0,
                hallucination_rate=len(hallucinated) / len(actual) if actual else 0.0,
                type_change_rate=len(type_changed) / n if n else 0.0,
                drop_rate=len(dropped) / n if n else 0.0)


def json_number_equal(actual, expected):
    """Numeric equality without Python's bool/int conflation or NaN acceptance."""
    import math
    from decimal import Decimal
    if type(actual) in (int, float) and type(expected) in (int, float):
        return (not isinstance(actual, float) or math.isfinite(actual)) and (not isinstance(expected, float) or math.isfinite(expected)) and Decimal(str(actual)) == Decimal(str(expected))
    if type(actual) is not type(expected): return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(json_number_equal(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(json_number_equal(a,b) for a,b in zip(actual,expected))
    return actual == expected


def verify(task, artifact):
    checks = task['verifier']
    mode = checks.get('comparison', 'serialized-v1')
    if mode not in ('serialized-v1', 'json-number-v1'): raise ValueError('Unknown verifier comparison')
    equal = json_number_equal if mode == 'json-number-v1' else lambda a,b: canonical(a) == canonical(b)
    failed = [key for key, value in checks['expected'].items()
              if key not in artifact or not equal(artifact[key], value)]
    violated = [key for key in checks['constraints'] if key in failed]
    return {'task_success': not failed, 'failed_fields': failed,
            'constraint_violations': violated,
            'constraint_violation_rate': len(violated) / len(checks['constraints'])
            if checks['constraints'] else None}

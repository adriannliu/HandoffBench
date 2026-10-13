"""Closed-form probe questions per answer-bearing unit, with exact-match keys (P4.1).

Scenarios author probes in a top-level `probes:` map keyed by unit key. The generator
emits them to a separate probe-set file so task files, and so the hashes of recorded
runs, stay unchanged, and no chain model ever sees a probe. A fixed reader answers
probes from a handoff text (P4.2); `score` grades its answers deterministically.
"""
import re

PROBE_SET_VERSION = '1.1'
KINDS = ('value', 'modality', 'provenance')
MAX_PROBES_PER_UNIT = 3
UNKNOWN = 'unknown'
# Modality answers come from the unit's semantic type, so authors cannot mis-key them.
MODALITY = {'hard_constraint': 'binding requirement', 'preference': 'preference',
            'decision': 'decision', 'unresolved_question': 'open question',
            'assumption': 'assumption', 'fact': 'established fact'}
MODALITY_OPTIONS = sorted(set(MODALITY.values()))
YES_NO = ['no', 'yes']
WORD_NUMBERS = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve'.split())}
NUMBER = re.compile(r'\d+(?:\.\d+)?')


def normalize(text):
    text = re.sub(r'(?<=\d),(?=\d{3}\b)', '', str(text).casefold())
    return re.sub(r'\s+', ' ', text).strip().strip('"\'`.,;:!? ')


def numbers(text):
    text = normalize(text)
    found = [float(n) for n in NUMBER.findall(text)]
    found += [float(WORD_NUMBERS[w]) for w in re.findall(r'[a-z]+', text) if w in WORD_NUMBERS]
    return found


def answer_type(probe):
    if 'options' in probe:
        return 'choice'
    if type(probe['answer']) in (int, float):
        return 'number'
    return 'text'


def appears(probe, text):
    """True if the key is stated in the given source text (numbers compared as numbers)."""
    if answer_type(probe) == 'number':
        return float(probe['answer']) in numbers(text)
    keys = [probe['answer']] + list(probe.get('accept', []))
    return any(re.search(r'(?<![a-z0-9])' + re.escape(normalize(k)) + r'(?![a-z0-9])', normalize(text)) for k in keys)


def build_probes(scenario, ids):
    """Validate a scenario's probes and return them with stable IDs, in unit order."""
    sid = scenario['id']
    authored = scenario.get('probes') or {}
    units = {u['key']: u for u in scenario['units']}
    unknown = set(authored) - set(units)
    if unknown:
        raise ValueError(f"{sid}: probes for unknown units: {', '.join(sorted(unknown))}")
    neighbours = {k: {k} | set(u.get('refs', [])) for k, u in units.items()}
    for k, u in units.items():
        for r in u.get('refs', []):
            neighbours[r].add(k)
    output = []
    for key, unit in units.items():
        probes = authored.get(key) or []
        where = f'{sid}.{key}'
        if not 1 <= len(probes) <= MAX_PROBES_PER_UNIT:
            raise ValueError(f'{where}: needs 1-{MAX_PROBES_PER_UNIT} probes')
        source = ' '.join(units[k]['content'] for k in sorted(neighbours[key]))
        for n, authored_probe in enumerate(probes, 1):
            probe = {'id': f'{ids[key]}.P{n}', 'unit': ids[key], 'kind': authored_probe['kind'],
                     'question': authored_probe['question'].strip()}
            if probe['kind'] not in KINDS or not probe['question'].endswith('?'):
                raise ValueError(f'{where}: probe {n} needs a known kind and a question')
            if probe['kind'] == 'modality':
                if unit['type'] not in MODALITY or 'answer' in authored_probe:
                    raise ValueError(f'{where}: modality probes take their key from the unit type ({unit["type"]})')
                # Readers may echo the source's type name; it names the same status.
                probe.update(options=MODALITY_OPTIONS, answer=MODALITY[unit['type']],
                             accept=sorted({unit['type'], unit['type'].replace('_', ' ')}))
            else:
                probe['answer'] = authored_probe['answer']
                for name in ('options', 'accept'):
                    if name in authored_probe:
                        probe[name] = list(authored_probe[name])
                kind = answer_type(probe)
                if type(probe['answer']) is bool or (kind != 'number' and not isinstance(probe['answer'], str)):
                    raise ValueError(f'{where}: probe {n} key must be a string or number; use options [no, yes]')
                if kind == 'choice' and (probe['answer'] not in probe['options'] or len(probe['options']) < 2
                                         or UNKNOWN in map(normalize, probe['options'])):
                    raise ValueError(f'{where}: probe {n} key must be one of 2+ options, none of them "unknown"')
                # A free-form key must be stated in the unit or a unit it cites or is cited by.
                if kind != 'choice' and not appears(probe, source):
                    raise ValueError(f'{where}: probe {n} key {probe["answer"]!r} is not stated in its source units')
            probe['answer_type'] = answer_type(probe)
            output.append(probe)
    # A reader may see all of a task's probes at once, so no question may reveal another's key.
    for probe in output:
        for other in output:
            if probe['answer_type'] != 'choice' and appears(probe, other['question']):
                raise ValueError(f"{sid}: question {other['id']} gives away the key of {probe['id']}")
    return output


def score(probe, answer):
    """Grade one reader answer: 'correct', 'wrong' or 'unknown' (the reader abstained)."""
    if answer is None or normalize(answer) in ('', UNKNOWN):
        return 'unknown'
    kind = answer_type(probe)
    if kind == 'number':
        found = numbers(answer)
        return 'correct' if found and found[0] == float(probe['answer']) else 'wrong'
    keys = [probe['answer']] + list(probe.get('accept', []))
    return 'correct' if normalize(answer) in {normalize(k) for k in keys} else 'wrong'

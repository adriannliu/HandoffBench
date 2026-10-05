"""Split execution failures into contract (format) failures and decision failures (P4.3).

The strict verifier score stays primary. This is a derived diagnostic computed from the
recorded raw output, so it can be re-run on any past run without new model calls.
"""
import json
import re
from .core import verify

DIAGNOSIS_VERSION = '1.0'
FENCED = re.compile(r'```(?:json)?\s*\n?(.*?)```', re.DOTALL | re.IGNORECASE)


def json_kind(value):
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, (int, float)):
        return 'number'
    return {str: 'string', list: 'array', dict: 'object', type(None): 'null'}[type(value)]


def recover(text):
    """Return (object, how) for the answer object, or (None, reason)."""
    try:
        value = json.loads(text)
        return (value, 'strict') if isinstance(value, dict) else (None, 'not_object')
    except ValueError:
        pass
    fenced = [m.group(1) for m in FENCED.finditer(text)]
    for block in reversed(fenced):
        try:
            value = json.loads(block)
            if isinstance(value, dict):
                return value, 'fenced_json'
        except ValueError:
            continue
    # Last top-level object embedded in prose (answers usually follow their reasoning).
    decoder = json.JSONDecoder()
    found = None
    for match in re.finditer(r'\{', text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(value, dict):
            found = value
    return (found, 'surrounding_text') if found is not None else (None, 'unparseable')


def diagnose(task, text):
    expected = task['verifier']['expected']
    artifact, how = recover(text)
    result = {'version': DIAGNOSIS_VERSION, 'parse': how,
              'contract_ok': how == 'strict', 'decision_scored': artifact is not None}
    if artifact is None:
        return result
    missing = [k for k in expected if k not in artifact]
    mismatched = [k for k in expected if k in artifact and json_kind(artifact[k]) != json_kind(expected[k])]
    score = verify(task, artifact)
    wrong = [k for k in score['failed_fields'] if k not in missing and k not in mismatched]
    result.update(missing_fields=missing, type_mismatches=mismatched,
                  contract_ok=how == 'strict' and not missing and not mismatched,
                  decision_success=score['task_success'], wrong_value_fields=wrong,
                  constraint_violations=score['constraint_violations'])
    return result


def diagnose_row(row, tasks):
    response = row.get('execution', {}).get('response')
    if not response or row.get('chain_failure') or row.get('provider_error'):
        return None
    return diagnose(tasks[row['task_id']], response['text'])

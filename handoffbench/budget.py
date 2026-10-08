"""Hop pressure: hop types, token budgets, work steps and injected distractors."""
import hashlib
import random
import threading
from pathlib import Path
import yaml
from .runtime import request

HOP_TYPES = ('relay', 'budgeted_summary', 'work_then_handoff', 'distractor_injection')
LEVELLED = ('budgeted_summary',)
BUDGET_PROMPT_VERSION = '1.0'
WORK_PROMPT_VERSION = '1.0'
INJECTION_VERSION = '1.0'
INJECTION_HEADER = 'New messages from the project channel since the last handoff:'
DEFAULT_BANK = 'corpora/v2/distractors.yaml'
DEFAULT_SCENARIOS = 'corpora/v2/scenarios'
BASELINE_TEXT = '.'


def budget_clause(budget):
    return (f'The handoff must fit within {budget} tokens. Keep what the next agent needs to '
            'complete the task correctly and condense or drop the rest. ')


def work_clause(field):
    return ('Exception to the instruction not to execute the task: before handing off, complete '
            f'one work step. Determine the value of the output field "{field}" from the state, '
            'record it in the handoff as a decision together with what it was based on, and then '
            'hand off the complete updated state for the remaining work. ')


def work_field(task, hop):
    """Work steps rotate through the output fields in contract order."""
    fields = list(task['verifier']['expected'])
    return fields[(hop - 1) % len(fields)]


def pressures(config):
    """Expand hop types into (hop_type, level) treatments; only budgets have levels."""
    levels = config.get('budget_levels', [])
    result = []
    for hop_type in config.get('hop_types', ['relay']):
        if hop_type in LEVELLED:
            result += [(hop_type, level) for level in levels]
        else:
            result.append((hop_type, None))
    return result


def check(config):
    hop_types = config.get('hop_types', ['relay'])
    if not hop_types or len(set(hop_types)) != len(hop_types) or any(h not in HOP_TYPES for h in hop_types):
        raise ValueError('hop_types must be distinct values from ' + ', '.join(HOP_TYPES))
    levels = config.get('budget_levels', [])
    if ('budgeted_summary' in hop_types) != bool(levels):
        raise ValueError('budget_levels must be set exactly when budgeted_summary is used')
    if len(set(levels)) != len(levels) or any(type(l) not in (int, float) or not 0 < l <= 1 for l in levels):
        raise ValueError('budget_levels must be distinct numbers in (0, 1]')
    count = config.get('distractor_units_per_hop', 20)
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError('distractor_units_per_hop must be an integer from 1 to 100')


class Injector:
    """Unrelated channel messages appended before each hop, identical for every model and format."""
    def __init__(self, bank_path=DEFAULT_BANK, count=20, scenario_dir=DEFAULT_SCENARIOS):
        self.text = Path(bank_path).read_text()
        self.bank = yaml.safe_load(self.text)
        self.count = count
        # Scenario reserved terms keep injected messages off every answer-bearing topic.
        self.reserved = {}
        for path in sorted(Path(scenario_dir).glob('*.yaml')):
            scenario = yaml.safe_load(path.read_text())
            self.reserved[scenario['id']] = scenario['reserved_terms']

    def messages(self, task, hop, repeat):
        from .generate import distractors, reserved_pattern
        if 'domain' not in task:
            raise ValueError('distractor_injection needs tasks with a domain (corpus v2)')
        sid = task['state']['task_id']
        if sid not in self.reserved:
            raise ValueError('No scenario reserved terms for ' + sid)
        fields = list(task['verifier']['expected'])
        reserved = reserved_pattern(self.reserved[sid] + fields + [f.replace('_', ' ') for f in fields])
        rng = random.Random(f'{INJECTION_VERSION}:{sid}:{hop}:{repeat}')
        scenario = {'id': sid, 'domain': task['domain'], 'units': task['state']['units']}
        taken = {u['content'] for u in task['state']['units']}
        return [d['content'] for d in distractors(scenario, self.bank, self.count, reserved, taken, rng)]

    def inject(self, payload, task, hop, repeat):
        notes = self.messages(task, hop, repeat)
        return payload + '\n\n' + INJECTION_HEADER + '\n' + '\n'.join('- ' + n for n in notes), notes


class TokenCounter:
    """Counts text in a model's own tokens from provider-reported input usage.

    count(text) = input tokens of a call whose only message is text, minus the same
    for a one-character baseline. Every measurement call is kept for audit.
    """
    def __init__(self, provider):
        self.provider = provider
        self.cache = {}
        self.lock = threading.Lock()
        self.calls = []

    def _input_tokens(self, model, text):
        result = request(self.provider, model, [{'role': 'user', 'content': text}], 1, 'token_count',
                         max_attempts=3)
        tokens = (result.get('usage') or {}).get('prompt_tokens')
        if tokens is None:
            raise ValueError('Provider did not report input tokens for ' + model)
        with self.lock:
            self.calls.append({'model': model, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
                               'input_tokens': tokens, 'attempts': result.get('attempts')})
        return tokens

    def count(self, model, text):
        key = (model, hashlib.sha256(text.encode()).hexdigest())
        base_key = (model, None)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        if base_key not in self.cache:
            baseline = self._input_tokens(model, BASELINE_TEXT)
            with self.lock:
                self.cache[base_key] = baseline
        tokens = max(self._input_tokens(model, text) - self.cache[base_key], 1)
        with self.lock:
            self.cache[key] = tokens
        return tokens


class FixtureCounter:
    """Echo-fixture stand-in (about four characters per token); never a real model count."""
    calls = []

    def count(self, model, text):
        return max(len(text) // 4, 1)


def hop_type(row):
    """Hop-0 chains execute the source directly, so no hop type applies; legacy rows are relay."""
    return row.get('hop_type') or ('none' if row['hops'] == 0 else 'relay')

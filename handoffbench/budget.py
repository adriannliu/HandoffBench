"""Hop pressure: hop types and token budgets for budgeted_summary handoffs."""
import hashlib
import threading
from .runtime import request

HOP_TYPES = ('relay', 'budgeted_summary')
BUDGET_PROMPT_VERSION = '1.0'
BASELINE_TEXT = '.'


def budget_clause(budget):
    return (f'The handoff must fit within {budget} tokens. Keep what the next agent needs to '
            'complete the task correctly and condense or drop the rest. ')


def pressures(config):
    """Expand hop types into (hop_type, budget_level) treatments; relay has no level."""
    levels = config.get('budget_levels', [])
    result = []
    for hop_type in config.get('hop_types', ['relay']):
        if hop_type == 'relay':
            result.append(('relay', None))
        else:
            result += [(hop_type, level) for level in levels]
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

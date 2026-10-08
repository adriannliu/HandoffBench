import hashlib
import itertools
import json
import platform
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from .core import corpus_version, decode, score, verify
from .conditions import condition_state, removed_units
from .budget import (pressures, budget_clause, hop_type, TokenCounter, FixtureCounter,
                     BUDGET_PROMPT_VERSION, WORK_PROMPT_VERSION, INJECTION_VERSION, INJECTION_HEADER,
                     DEFAULT_BANK, DEFAULT_SCENARIOS, Injector, work_clause, work_field)
from .formats import STRUCTURED_FORMATS, protocol, initial_payload, handoff_prompt, LEGACY_HANDOFF, prose_diagnostics, decode_public

PROMPT_VERSION = '3.1'
from .runtime import request, output_failure, environment_metadata
HANDOFF = LEGACY_HANDOFF
EXECUTE = ('Execute the task using only the inherited state below. Return only a JSON object '
           'with the fields requested by the objective. Resolve decisions using inherited '
           'facts, constraints, uncertainty, and provenance. No wrapper fences or commentary.')


def chain_key(row):
    return (row['task_id'], row.get('context_condition', 'full'), row['model'],
            row['format'], row['hops'], row['repeat'], hop_type(row), row.get('budget_level'))


def job_key(job):
    task, condition, (kind, level), model, fmt, hops, repeat = job
    return (task['state']['task_id'], condition, model, fmt, hops, repeat, kind, level)


def expand_jobs(tasks, config, conditions):
    # Hop 0 executes the source directly, so it runs once rather than once per hop pressure.
    jobs = []
    for task, condition, model, fmt, hops, repeat in itertools.product(
            tasks, conditions, config['models'], config['formats'], config['hops'], range(config['repeats'])):
        for pressure in ([('none', None)] if hops == 0 else pressures(config)):
            jobs.append((task, condition, pressure, model, fmt, hops, repeat))
    return jobs


def measure_sources(jobs, config, counter, workers):
    """Source size per budgeted chain input, in the chain model's own tokens."""
    selected = protocol(config)
    wanted = {}
    for task, condition, (kind, _), model, fmt, hops, _ in jobs:
        if kind == 'budgeted_summary':
            payload = initial_payload(condition_state(task, condition), fmt, selected)
            key = (model, hashlib.sha256(payload.encode()).hexdigest())
            wanted.setdefault(key, (payload, task['state']['task_id'], condition, fmt))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        counts = dict(zip(wanted, pool.map(lambda k: counter.count(k[0], wanted[k][0]), wanted)))
    records = [{'model': m, 'payload_sha256': h, 'task_id': t, 'context_condition': c, 'format': f,
                'tokens': counts[(m, h)]} for (m, h), (_, t, c, f) in wanted.items()]
    return counts, records


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run(tasks, config, provider, output):
    selected = protocol(config)
    conditions = config.get('context_conditions', ['full'])
    corpora = {corpus_version(t) for t in tasks}
    if len(corpora) != 1:
        raise ValueError('Do not mix task corpora in one run: ' + ', '.join(sorted(corpora)))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=config, prompt_version=PROMPT_VERSION, environment=environment_metadata(),
                    input_protocol=selected, corpus_version=corpora.pop(),
                    prompts={'handoff':{f:handoff_prompt(f,selected) for f in config['formats']},'execution':EXECUTE},
                    task_hashes={t['state']['task_id']:digest(t) for t in tasks},
                    context_conditions={c:{t['state']['task_id']:removed_units(t,c) for t in tasks} for c in conditions},
                    hop_pressures=[list(p) for p in pressures(config)],
                    created_at=datetime.now(timezone.utc).isoformat(), python=platform.python_version())
    if any(kind == 'budgeted_summary' for kind, _ in pressures(config)):
        manifest['prompts']['budget'] = budget_clause('{budget}')
        manifest['budget'] = {'prompt_version': BUDGET_PROMPT_VERSION,
                              'basis': 'fraction of the chain input source, in the chain model\'s tokens, same at every hop',
                              'token_counting': 'fixture estimate' if config['provider'] == 'echo' else
                                  'provider-reported input tokens of the text minus a one-character baseline',
                              'hard_cap': 'max_tokens (reasoning tokens share the output limit)'}
    kinds = {kind for kind, _ in pressures(config)}
    if 'work_then_handoff' in kinds:
        manifest['prompts']['work'] = work_clause('{field}')
        manifest['work'] = {'prompt_version': WORK_PROMPT_VERSION,
                            'steps': 'one output field per hop, rotating in contract order'}
    injector = None
    if 'distractor_injection' in kinds:
        bank = config.get('distractor_bank', DEFAULT_BANK)
        scenarios = config.get('scenario_dir', DEFAULT_SCENARIOS)
        injector = Injector(bank, config.get('distractor_units_per_hop', 20), scenarios)
        manifest['injection'] = {'version': INJECTION_VERSION, 'header': INJECTION_HEADER,
                                 'units_per_hop': injector.count, 'bank': bank,
                                 'bank_sha256': hashlib.sha256(injector.text.encode()).hexdigest(),
                                 'scenario_dir': scenarios, 'placement': 'appended to each hop input',
                                 'seed': 'injection version, task, hop and repeat (same for every model and format)'}
    # Archive exact inputs and implementation hashes for replay/audit.
    manifest['code_hashes'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in Path(__file__).parent.glob('*.py')}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (output/'tasks.json').write_text(json.dumps(tasks, indent=2))
    jobs = expand_jobs(tasks, config, conditions)
    random.Random(config['order_seed']).shuffle(jobs)
    imported = []
    if config.get('resume_from'):
        source = Path(config['resume_from'])
        old = json.loads((source/'manifest.json').read_text())
        comparable = lambda c: {k:v for k,v in c.items() if k not in ('workers','resume_from')}
        if comparable(old['config']) != comparable(config) or old['task_hashes'] != manifest['task_hashes'] or old['prompts'] != manifest['prompts'] or old.get('prompt_version') != PROMPT_VERSION:
            raise ValueError('Resume requires identical task hashes, prompts and experimental settings')
        imported = [json.loads(line) for line in (source/'results.jsonl').read_text().splitlines()]
        # Provider errors are infrastructure failures, not outcomes, so resume reruns them.
        # Every other row, including output failures, is kept as recorded.
        retried = [chain_key(r) for r in imported if 'provider_error' in r]
        imported = [r for r in imported if 'provider_error' not in r]
        (output/'resume-retried.json').write_text(json.dumps(retried, indent=2))
        done = {chain_key(r) for r in imported}
        if len(done) != len(imported):
            raise ValueError('Duplicate imported chain')
        jobs = [j for j in jobs if job_key(j) not in done]
        (output/'resume-manifest.json').write_text(json.dumps(old,indent=2))
    workers = config.get('workers', 1)
    counter = FixtureCounter() if config['provider'] == 'echo' else TokenCounter(provider)
    sources, records = measure_sources(jobs, config, counter, workers)
    if records:
        (output/'source-tokens.json').write_text(json.dumps(records, indent=2))
    with (output/'results.jsonl').open('w') as stream:
        for row in imported:
            stream.write(json.dumps(row)+'\n')
        stream.flush()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_chain, task, model, fmt, hops, repeat, config, provider, condition,
                                   pressure, counter, sources, injector)
                       for task, condition, pressure, model, fmt, hops, repeat in jobs]
            for future in as_completed(futures):
                row = future.result()
                stream.write(json.dumps(row)+'\n')
                stream.flush()
    if counter.calls:
        (output/'token-counts.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in counter.calls))
    return len(jobs) + len(imported)


def run_chain(task, model, fmt, hops, repeat, config, provider, condition='full',
              pressure=None, counter=None, sources=None, injector=None):
    kind, level = pressure or (('none', None) if hops == 0 else ('relay', None))
    row = {'task_id':task['state']['task_id'], 'model':model, 'format':fmt,
           'hops':hops, 'repeat':repeat, 'fixture':config['provider']=='echo', 'transfers':[],
           'hop_type':kind, 'budget_level':level}
    # Controls start from a reduced state; scoring still targets the full task.
    row['context_condition'] = condition
    row['removed_units'] = removed_units(task, condition)
    source = condition_state(task, condition)
    selected = protocol(config)
    row['input_protocol'] = selected
    row['task_version'] = task['task_version']
    row['corpus_version'] = corpus_version(task)
    payload = initial_payload(source, fmt, selected)
    row['initial_payload'] = payload
    previous = source
    system = handoff_prompt(fmt,selected)
    if kind == 'budgeted_summary':
        if sources is None:
            counter = counter or FixtureCounter()
            row['source_tokens'] = counter.count(model, payload)
        else:
            row['source_tokens'] = sources[(model, hashlib.sha256(payload.encode()).hexdigest())]
        row['budget_tokens'] = max(round(level * row['source_tokens']), 1)
        system += budget_clause(row['budget_tokens'])
    for hop in range(1,hops+1):
        hop_system, hop_input, extra = system, payload, {}
        if kind == 'work_then_handoff':
            field = work_field(task, hop)
            hop_system += work_clause(field)
            # Gold delta for this hop: the decision the agent should add (P3.2).
            extra = {'work_field': field, 'gold_delta': {field: task['verifier']['expected'][field]}}
        elif kind == 'distractor_injection':
            hop_input, notes = (injector or Injector()).inject(payload, task, hop, repeat)
            extra = {'injected_notes': notes}
        messages=[{'role':'system','content':hop_system}, {'role':'user','content':hop_input}]
        event = dict({'hop':hop, 'messages':messages}, **extra)
        try:
            result = request(provider, model, messages, config['max_tokens'], f'handoff:{hop}')
            event['response'] = result
            failure = output_failure(result)
            if failure:
                event['output_failure'] = failure
                row['chain_failure'] = failure
                row['transfers'].append(event)
                break
            payload = result['text']  # Relay raw output, never repair/re-encode it.
            if kind == 'budgeted_summary':
                measure_handoff(event, row, model, payload, counter or FixtureCounter())
            if fmt not in STRUCTURED_FORMATS:
                event['deterministic_score_status'] = 'not_applicable_prose'
                event['format_diagnostics'] = prose_diagnostics(payload,selected)
                previous = None
                row['transfers'].append(event)
                continue
            if selected == 'id-free-v3':
                event['deterministic_score_status'] = 'not_applicable_id_free'
                decode_public(payload,fmt)
                event['public_parse_valid'] = True
                previous = None
                row['transfers'].append(event)
                continue
            observed = decode(payload,fmt)
            event['from_gold'] = score(task['state'],observed)
            if previous is not None:
                event['from_previous'] = score(previous,observed)
            previous = observed
        except Exception as exc:
            event['error'] = type(exc).__name__ + ': ' + str(exc)
            if hasattr(exc, 'attempts'): event['attempts'] = exc.attempts
            previous = None
            if 'response' not in event:
                row['provider_error'] = event['error']
                row['transfers'].append(event)
                break
        row['transfers'].append(event)
    if 'provider_error' not in row and 'chain_failure' not in row:
        messages=[{'role':'system','content':EXECUTE}, {'role':'user','content':payload}]
        row['execution'] = {'messages':messages}
        try:
            result = request(provider,model,messages,config['max_tokens'],'execution')
            row['execution']['response'] = result
            failure = output_failure(result)
            if failure:
                row['execution']['output_failure'] = failure
                row['chain_failure'] = failure
                return row
            artifact = json.loads(result['text'])
            if not isinstance(artifact,dict):
                raise ValueError('Execution output must be an object')
            row['execution']['score'] = verify(task,artifact)
        except Exception as exc:
            row['execution']['error'] = type(exc).__name__ + ': ' + str(exc)
            if hasattr(exc, 'attempts'): row['execution']['attempts'] = exc.attempts
            if 'response' in row['execution']:
                row['execution']['score'] = {'task_success':False,'constraint_violation_rate':None}
            else:
                row['provider_error'] = row['execution']['error']
    return row


def measure_handoff(event, row, model, text, counter):
    """Budget compliance is a measurement, not a gate: the handoff is relayed either way."""
    try:
        tokens = counter.count(model, text)
    except Exception as exc:
        event['token_count_error'] = type(exc).__name__ + ': ' + str(exc)
        return
    event['handoff_tokens'] = tokens
    event['budget_compliant'] = tokens <= row['budget_tokens']
    event['overshoot_ratio'] = tokens / row['budget_tokens']

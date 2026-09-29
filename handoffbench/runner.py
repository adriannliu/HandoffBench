import hashlib
import itertools
import json
import platform
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from .core import decode, score, verify
from .formats import STRUCTURED_FORMATS, protocol, initial_payload, handoff_prompt, LEGACY_HANDOFF, prose_diagnostics, decode_public

PROMPT_VERSION = '3.1'
from .runtime import request, output_failure, environment_metadata
HANDOFF = LEGACY_HANDOFF
EXECUTE = ('Execute the task using only the inherited state below. Return only a JSON object '
           'with the fields requested by the objective. Resolve decisions using inherited '
           'facts, constraints, uncertainty, and provenance. No wrapper fences or commentary.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run(tasks, config, provider, output):
    selected = protocol(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=config, prompt_version=PROMPT_VERSION, environment=environment_metadata(),
                    input_protocol=selected,
                    prompts={'handoff':{f:handoff_prompt(f,selected) for f in config['formats']},'execution':EXECUTE},
                    task_hashes={t['state']['task_id']:digest(t) for t in tasks},
                    created_at=datetime.now(timezone.utc).isoformat(), python=platform.python_version())
    # Archive exact inputs and implementation hashes for replay/audit.
    manifest['code_hashes'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in Path(__file__).parent.glob('*.py')}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (output/'tasks.json').write_text(json.dumps(tasks, indent=2))
    jobs = list(itertools.product(tasks, config['models'], config['formats'], config['hops'], range(config['repeats'])))
    random.Random(config['order_seed']).shuffle(jobs)
    imported = []
    if config.get('resume_from'):
        source = Path(config['resume_from'])
        old = json.loads((source/'manifest.json').read_text())
        comparable = lambda c: {k:v for k,v in c.items() if k not in ('workers','resume_from')}
        if comparable(old['config']) != comparable(config) or old['task_hashes'] != manifest['task_hashes'] or old['prompts'] != manifest['prompts'] or old.get('prompt_version') != PROMPT_VERSION:
            raise ValueError('Resume requires identical task hashes, prompts and experimental settings')
        imported = [json.loads(line) for line in (source/'results.jsonl').read_text().splitlines()]
        key = lambda r: (r['task_id'],r['model'],r['format'],r['hops'],r['repeat'])
        done = {key(r) for r in imported}
        if len(done) != len(imported):
            raise ValueError('Duplicate imported chain')
        jobs = [j for j in jobs if (j[0]['state']['task_id'],*j[1:]) not in done]
        (output/'resume-manifest.json').write_text(json.dumps(old,indent=2))
    workers = config.get('workers', 1)
    with (output/'results.jsonl').open('w') as stream:
        for row in imported:
            stream.write(json.dumps(row)+'\n')
        stream.flush()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_chain, task, model, fmt, hops, repeat, config, provider)
                       for task, model, fmt, hops, repeat in jobs]
            for future in as_completed(futures):
                row = future.result()
                stream.write(json.dumps(row)+'\n')
                stream.flush()
    return len(jobs) + len(imported)


def run_chain(task, model, fmt, hops, repeat, config, provider):
    row = {'task_id':task['state']['task_id'], 'model':model, 'format':fmt,
           'hops':hops, 'repeat':repeat, 'fixture':config['provider']=='echo', 'transfers':[]}
    selected = protocol(config)
    row['input_protocol'] = selected
    row['task_version'] = task['task_version']
    payload = initial_payload(task['state'], fmt, selected)
    row['initial_payload'] = payload
    previous = task['state']
    for hop in range(1,hops+1):
        messages=[{'role':'system','content':handoff_prompt(fmt,selected)}, {'role':'user','content':payload}]
        event = {'hop':hop, 'messages':messages}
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

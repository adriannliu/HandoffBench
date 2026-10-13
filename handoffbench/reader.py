"""Fixed probe reader (P4.2): a reader model answers a task's probes from one handoff text.

The tested models never answer probes. Each reading is one call that shows the reader a
handoff and all of that task's probes; answers are graded by probes.score. Sources:

- gold: the hop-0 source every chain starts from (the ceiling check);
- empty: no handoff at all (the guess floor for closed-form probes);
- handoff: every recorded hop of a past run, so no new chains are needed.

Readings append to a JSONL file and are keyed, so an interrupted pass resumes by rerunning.
"""
import argparse
import json
import random
import re
import time
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from .diagnose import recover
from .formats import initial_payload
from .probes import PROBE_SET_VERSION, UNKNOWN, appears, score
from .runtime import RequestFailure, request

READER_VERSION = 'probe-reader-v1'
# Grading changes never need new calls: --regrade re-applies them to stored responses.
GRADER_VERSION = '1.2'
LINE = re.compile(r'^\s*,?\s*"?(Q\d+)"?\s*:\s*(.*?)\s*,?\s*$')
ECHOED_LABEL = re.compile(r'\[(?:choice|number|short answer)(?::\s*(.*?))?\]\s*:?\s*(.*)', re.IGNORECASE | re.DOTALL)
MAX_TOKENS = 4096
THROTTLE_WAITS = (5, 10, 20, 40, 60, 60, 60)
SYSTEM = (
    'You answer questions about a task handoff that another agent wrote. Use only the handoff text. '
    'If the handoff does not state the answer, answer "' + UNKNOWN + '". Do not guess and do not use '
    'outside knowledge.\n'
    'Answer formats:\n'
    '- [choice: a | b | ...]: reply with exactly one listed option, copied verbatim, or "' + UNKNOWN + '".\n'
    '- [number]: reply with the number only, in the unit the question asks for.\n'
    '- [short answer]: reply with the identifier, path, name, date or value exactly as the handoff writes it.\n'
    'Status questions ask how the handoff presents something: "binding requirement" (a rule or constraint '
    'that must be followed), "preference" (what someone wants or would like), "decision" (something decided, '
    'approved or scheduled), "open question" (something still unresolved), "assumption" (an expectation or '
    'belief nobody has verified) or "established fact" (something stated as true).\n'
    'Return only a JSON object that maps each question label ("Q1", "Q2", ...) to its answer string.')
# LLM-free secondary metric: is a number or text key stated in the handoff at all?
# Choice probes (yes/no, status, options) need reading, so this reader skips them.
LITERAL_READER = 'literal-key-v1'
LABELS = {'choice': None, 'number': '[number]', 'text': '[short answer]'}


def prompt(text, probes):
    lines = []
    for n, p in enumerate(probes, 1):
        label = LABELS[p['answer_type']] or '[choice: ' + ' | '.join(p['options']) + ']'
        lines.append(f'Q{n} {label} {p["question"]}')
    handoff = text if text.strip() else '(The handoff is empty.)'
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': 'Handoff:\n<<<\n' + handoff + '\n>>>\n\nQuestions:\n' + '\n'.join(lines)}]


def as_answer(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def parse_answers(text):
    """Answer object from the reply; falls back to "Qn: value" lines when the JSON is invalid."""
    found, how = recover(text)
    if isinstance(found, dict):
        return found, how
    answers = {}
    for line in text.splitlines():
        match = LINE.match(line)
        if match and match.group(1) not in answers:
            answers[match.group(1)] = match.group(2).strip().strip('"')
    return answers, ('answer_lines' if answers else how)


def unwrap(answer):
    """Drop a format label the reader copied from the prompt, e.g. "[choice: no]" -> "no"."""
    match = answer is not None and ECHOED_LABEL.fullmatch(answer.strip())
    return (match.group(1) or match.group(2)).strip() if match else answer


def grade(probes, response_text):
    answers, how = parse_answers(response_text)
    grades, counts = {}, defaultdict(int)
    for n, p in enumerate(probes, 1):
        missing = f'Q{n}' not in answers
        answer = unwrap(as_answer(answers.get(f'Q{n}')))
        result = score(p, answer)
        grades[p['id']] = {'answer': answer, 'grade': result, 'missing': missing}
        counts[result] += 1
        counts['missing'] += missing
    return how, grades, dict(correct=counts['correct'], wrong=counts['wrong'], unknown=counts['unknown'],
                             missing=counts['missing'], probes=len(probes))


def gold_items(tasks):
    for task in tasks:
        sid = task['state']['task_id']
        yield {'source': 'gold', 'task_id': sid, 'text': initial_payload(task['state'], 'json', 'id-free-v3')}


def empty_items(tasks):
    for task in tasks:
        yield {'source': 'empty', 'task_id': task['state']['task_id'], 'text': ''}


def handoff_items(run_dir):
    run_dir = Path(run_dir)
    for line in (run_dir / 'results.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row.get('context_condition', 'full') != 'full' or row.get('corpus_version') != '2.0':
            continue
        for transfer in row['transfers']:
            text = (transfer.get('response') or {}).get('text')
            if text is None:
                continue
            yield {'source': 'handoff', 'run': str(run_dir), 'task_id': row['task_id'], 'model': row['model'],
                   'format': row['format'], 'hops': row['hops'], 'hop': transfer['hop'], 'repeat': row['repeat'],
                   'hop_type': row.get('hop_type'), 'budget_level': row.get('budget_level'), 'text': text}


def key(item, reader, read_repeat):
    fields = ('source', 'run', 'task_id', 'model', 'format', 'hops', 'hop', 'repeat', 'hop_type', 'budget_level')
    return json.dumps([reader, read_repeat] + [item.get(f) for f in fields])


def read_one(provider, reader, item, probes, read_repeat):
    messages = prompt(item['text'], probes)
    row = {k: v for k, v in item.items() if k != 'text'}
    row.update(reader_version=READER_VERSION, grader_version=GRADER_VERSION, reader=reader, read_repeat=read_repeat,
               probe_set_version=PROBE_SET_VERSION, text_chars=len(item['text']))
    attempts = []
    for wait in THROTTLE_WAITS + (None,):
        try:
            response = request(provider, reader, messages, MAX_TOKENS, 'probe-read')
            break
        except RequestFailure as exc:
            attempts += exc.attempts
            # Reader calls are idempotent, so rate-limit rejections are waited out, not recorded as losses.
            if wait is None or 'ThrottlingException' not in str(exc.cause):
                return dict(row, status='provider_error', error=str(exc.cause), attempts=attempts)
            time.sleep(wait * random.uniform(0.75, 1.25))
    response['attempts'] = attempts + response['attempts']
    how, grades, counts = grade(probes, response.get('text', ''))
    status = 'output_truncated' if response.get('finish_reason') in ('max_tokens', 'length') else 'ok'
    return dict(row, status=status, parse=how, grades=grades, **counts,
                response={k: response.get(k) for k in ('text', 'usage', 'finish_reason', 'response_id', 'attempts')})


def read_literal(item, probes):
    """Deterministic reading: a free-form key counts as retained if the handoff states it."""
    row = {k: v for k, v in item.items() if k != 'text'}
    grades = {p['id']: {'answer': None, 'grade': 'correct' if appears(p, item['text']) else 'wrong', 'missing': False}
              for p in probes if p['answer_type'] != 'choice'}
    correct = sum(g['grade'] == 'correct' for g in grades.values())
    return dict(row, reader_version=LITERAL_READER, grader_version=GRADER_VERSION, reader=LITERAL_READER,
                read_repeat=0, probe_set_version=PROBE_SET_VERSION, text_chars=len(item['text']), status='ok',
                parse='literal', grades=grades, correct=correct, wrong=len(grades) - correct, unknown=0,
                missing=0, probes=len(grades))


def summarize(rows):
    """Accuracy per reader and source (handoffs also by model, format, hop type and hop)."""
    probe_set = json.loads(Path('corpora/v2/probes.json').read_text())
    kinds = {p['id']: (p['kind'], p['answer_type']) for ps in probe_set['tasks'].values() for p in ps}
    latest = {}
    for row in rows:
        # A retried reading supersedes its earlier failure; a success is never replaced.
        k = key(row, row['reader'], row['read_repeat'])
        if k not in latest or latest[k]['status'] != 'ok':
            latest[k] = row
    groups = defaultdict(lambda: defaultdict(int))
    for row in latest.values():
        if row['status'] != 'ok':
            groups[(row['reader'], row['source'], 'failed_readings')]['n'] += 1
            continue
        bases = [(row['reader'], row['source'], 'all')]
        if row['source'] == 'handoff':
            bases.append((row['reader'], 'handoff', row['model'], row['format'], row['hop_type'],
                          row['budget_level'], 'hop', row['hop']))
        for probe_id, g in row['grades'].items():
            kind, answer_type = kinds[probe_id]
            for base in bases:
                for group in (base, base + ('kind', kind), base + ('answer_type', answer_type)):
                    groups[group]['n'] += 1
                    groups[group][g['grade']] += 1
    return {' / '.join(map(str, k)): dict(v, **({} if k[-1] == 'failed_readings' else
                                                {'accuracy': round(v['correct'] / v['n'], 4)}))
            for k, v in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0])))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reader', action='append', required=True,
                        help='Reader model ID (repeatable), or ' + LITERAL_READER + ' alone for the LLM-free check')
    parser.add_argument('--output', required=True, help='Readings JSONL file (appended; existing keys are skipped)')
    parser.add_argument('--gold', action='store_true', help='Read the hop-0 gold source of every v2 task')
    parser.add_argument('--empty', action='store_true', help='Read an empty handoff (guess floor)')
    parser.add_argument('--run', action='append', default=[], help='Recorded run directory whose handoffs to read')
    parser.add_argument('--read-repeats', type=int, default=1)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--region', default='us-west-2')
    parser.add_argument('--profile', default='handoffbench')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--summarize', action='store_true', help='Only summarize the output file')
    parser.add_argument('--regrade', action='store_true', help='Regrade stored responses with the current grader and probes')
    args = parser.parse_args()
    output = Path(args.output)
    done = [json.loads(l) for l in output.read_text().splitlines()] if output.exists() else []
    if args.regrade:
        probe_set = json.loads(Path('corpora/v2/probes.json').read_text())
        for row in done:
            if row['status'] in ('ok', 'output_truncated') and row['reader'] != LITERAL_READER:
                how, grades, counts = grade(probe_set['tasks'][row['task_id']], row['response']['text'] or '')
                row.update(parse=how, grades=grades, grader_version=GRADER_VERSION,
                           probe_set_version=probe_set['probe_set_version'], **counts)
        output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in done))
        print(f'Regraded {len(done)} readings', file=sys.stderr)
        return
    if args.summarize:
        print(json.dumps(summarize(done), indent=2))
        return
    probe_set = json.loads(Path('corpora/v2/probes.json').read_text())
    tasks = [json.loads(p.read_text()) for p in sorted(Path('corpora/v2/tasks').glob('*.json'))]
    items = (list(gold_items(tasks)) if args.gold else []) + (list(empty_items(tasks)) if args.empty else [])
    for run_dir in args.run:
        items += list(handoff_items(run_dir))
    finished = {key(r, r['reader'], r['read_repeat']) for r in done if r['status'] in ('ok', 'output_truncated')}
    if args.reader == [LITERAL_READER]:
        new = [read_literal(item, probe_set['tasks'][item['task_id']]) for item in items
               if key(item, LITERAL_READER, 0) not in finished]
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('a') as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in new)
        print(f'Wrote {len(new)} literal readings (no model calls)', file=sys.stderr)
        return
    jobs = [(reader, item, rep) for reader in args.reader for rep in range(args.read_repeats) for item in items
            if key(item, reader, rep) not in finished]
    print(f'{len(jobs)} readings to do ({len(finished)} already done)', file=sys.stderr)
    if args.dry_run or not jobs:
        return
    from .providers import Bedrock
    provider = Bedrock(region=args.region, profile=args.profile, read_timeout=300, temperature=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('a') as out, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(read_one, provider, reader, item, probe_set['tasks'][item['task_id']], rep)
                   for reader, item, rep in jobs]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            if n % 25 == 0 or n == len(futures):
                print(f'{n}/{len(futures)}', file=sys.stderr)


if __name__ == '__main__':
    main()

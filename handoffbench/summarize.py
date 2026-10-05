"""Aggregate completed chains without treating provider/parse errors as semantic scores."""
import argparse
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from .formats import PROSE_FORMATS, prose_diagnostics
from .budget import hop_type
from .diagnose import diagnose_row, DIAGNOSIS_VERSION


def average(values):
    values=[v for v in values if v is not None]
    return mean(values) if values else None


def condition(row):
    return row.get('context_condition','full')


def guessability(rows, threshold=0.5):
    """Per-task direct-execution success (hop 0) under each context condition, pooled over formats."""
    groups=defaultdict(list)
    for row in rows:
        if row['hops']==0 and 'provider_error' not in row:
            groups[(row['task_id'],row['model'])].append(row)
    output=[]
    for (task,model),items in sorted(groups.items()):
        entry={'task_id':task,'model':model}
        for name in sorted({condition(r) for r in items}):
            selected=[r for r in items if condition(r)==name]
            entry[name]={'chains':len(selected),
                         'success_rate':average([r.get('execution',{}).get('score',{}).get('task_success',False) for r in selected])}
        no_context=entry.get('objective_only',{}).get('success_rate')
        entry['flagged_for_redesign']=None if no_context is None else no_context>=threshold
        output.append(entry)
    return output


def identity(row):
    return tuple(row[k] for k in ('task_id','model','format','hops','repeat'))+(hop_type(row),row.get('budget_level'))


def summarize(rows, evaluations=None, tasks=None):
    groups=defaultdict(list)
    for row in rows:
        # Level sorts as -1 when absent so relay and hop-0 groups order before budgeted ones.
        groups[(condition(row),hop_type(row),row.get('budget_level') or -1,row['model'],row['format'],row['hops'])].append(row)
    if len({r.get('input_protocol','serialized-v1') for r in rows})>1:
        raise ValueError('Do not aggregate different input protocols')
    if len({r.get('corpus_version','1.0') for r in rows})>1:
        raise ValueError('Do not aggregate different task corpora')
    assisted={}
    for row in evaluations or []:
        if row['hop']==row['hops']:
            key=identity(row)
            if key in assisted: raise ValueError('Duplicate semantic evaluation')
            assisted[key]=row['evaluation']
    output=[]
    for (context,kind,level,model,fmt,hops),items in sorted(groups.items()):
        level=None if level==-1 else level
        final=[r['transfers'][-1] for r in items if len(r['transfers'])==hops and hops and not r['transfers'][-1].get('output_failure')]
        scores=[t['from_gold'] for t in final if 'from_gold' in t]
        executions=[r['execution']['score'] for r in items if 'score' in r.get('execution',{})]
        transfers=[t for r in items for t in r['transfers']]
        responses=[t['response'] for t in transfers if 'response' in t]
        budgeted=[t for t in transfers if 'handoff_tokens' in t]
        diagnoses=[diagnose_row(r,tasks) for r in items] if tasks else []
        output.append(dict(context_condition=context,hop_type=kind,budget_level=level,model=model,format=fmt,hops=hops,chains=len(items),
            provider_error_chains=sum('provider_error' in r for r in items),
            output_failure_chains=sum('chain_failure' in r for r in items),
            end_to_end_success_rate=sum(r.get('execution',{}).get('score',{}).get('task_success',False) for r in items)/len(items),
            final_states_scored=len(scores),
            deterministic_score_applicable=fmt not in PROSE_FORMATS and all(r.get('input_protocol')!='id-free-v3' for r in items),
            prose_surface_compliance_rate=average([prose_diagnostics(t['response']['text'],items[0].get('input_protocol','common-source-v2'))['surface_compliant'] for t in final if 'response' in t]) if fmt in PROSE_FORMATS else None,
            final_state_parse_failures=sum('response' in t and 'error' in t and t.get('deterministic_score_status') != 'not_applicable_prose' for t in final),
            semantic_retention=average([s['semantic_retention'] for s in scores]),
            mutation_rate=average([s['mutation_rate'] for s in scores]),
            hallucination_rate=average([s['hallucination_rate'] for s in scores]),
            type_change_rate=average([s['type_change_rate'] for s in scores]),
            execution_scored=len(executions),task_success_rate=average([s['task_success'] for s in executions]),
            constraint_violation_rate=average([s['constraint_violation_rate'] for s in executions]),
            handoff_calls=len(responses),
            mean_handoff_input_tokens=average([(r.get('usage') or {}).get('prompt_tokens') for r in responses]),
            mean_handoff_output_tokens=average([(r.get('usage') or {}).get('completion_tokens') for r in responses])))
        if tasks:
            scored=[d for d in diagnoses if d]
            output[-1].update(
                # Same denominator as end_to_end_success_rate: every chain in the group.
                decision_success_rate=sum(bool(d.get('decision_success')) for d in scored)/len(items),
                contract_failures=sum(not d['contract_ok'] for d in scored),
                contract_failure_kinds=dict(sorted(Counter(
                    d['parse'] if d['parse']!='strict' else ('missing_fields' if d.get('missing_fields') else 'type_mismatch')
                    for d in scored if not d['contract_ok']).items())),
                decision_failures=sum(d['decision_scored'] and not d['decision_success'] for d in scored),
                constraint_violation_chains=sum(bool(d.get('constraint_violations')) for d in scored))
        if kind=='budgeted_summary':
            output[-1].update(mean_budget_tokens=average([r.get('budget_tokens') for r in items]),
                budgeted_handoffs_measured=len(budgeted),
                budget_compliance_rate=average([t['budget_compliant'] for t in budgeted]),
                mean_overshoot_ratio=average([t['overshoot_ratio'] for t in budgeted]),
                budget_truncations=sum(t.get('output_failure')=='output_truncated' for t in transfers))
        if evaluations is not None and context=='full':
            judged=[assisted[identity(r)] for r in items if identity(r) in assisted]
            valid=[e['score'] for e in judged if 'score' in e]
            output[-1].update(assisted_states_evaluated=len(judged),assisted_states_scored=len(valid),
                assisted_evaluator_errors=sum('score' not in e for e in judged),
                assisted_semantic_retention=average([e['semantic_retention'] for e in valid]),
                assisted_mutation_rate=average([e['mutation_rate'] for e in valid]),
                assisted_drop_rate=average([e['drop_rate'] for e in valid]),
                assisted_type_change_rate=average([e['type_change_rate'] for e in valid]),
                assisted_hallucination_rate=average([e['hallucination_rate'] for e in valid]),
                assisted_uncertainty_rate=average([e['uncertainty_rate'] for e in valid]),
                assisted_unassessed_claim_rate=average([e['unassessed_claim_rate'] for e in valid]))
    responses=[event['response'] for row in rows for event in row['transfers']+[row.get('execution',{})] if 'response' in event]
    result = {'completed_chains':len(rows),'fixture':any(r.get('fixture') for r in rows),
            'successful_api_responses':len(responses),
            'input_tokens':sum((r.get('usage') or {}).get('prompt_tokens') or 0 for r in responses),
            'output_tokens':sum((r.get('usage') or {}).get('completion_tokens') or 0 for r in responses),
            'token_usage_available':any(r.get('usage') for r in responses),
            'groups':output,
            'execution_diagnosis':{'version':DIAGNOSIS_VERSION,'primary':'end_to_end_success_rate (strict parse)',
                'decision_success':'correct after recovering the answer object from code fences or surrounding text'} if tasks else None,
            'guessability':guessability(rows),
            'input_protocol':rows[0].get('input_protocol','serialized-v1') if rows else None,
            'corpus_version':rows[0].get('corpus_version','1.0') if rows else None,
            'prose_diagnostic_version':'surface-v3.1' if rows and rows[0].get('input_protocol')=='id-free-v3' else 'legacy-v2',
            'caveat':'One-repeat synthetic pilot; retention scores only registered values in valid states. No reproducibility or format-superiority claim.'}

    if evaluations is not None:
        eval_responses=[stage['response'] for row in evaluations for name in ('extraction','alignment')
                        for stage in [row['evaluation'].get(name,{})] if 'response' in stage]
        result['caveat']='Deterministic registered-value and model-assisted semantic scores are separate. Model-assisted scores are experimental and not independently human-validated; no format-superiority claim.'
        stages=[r['evaluation'].get(name,{}) for r in evaluations for name in ('extraction','alignment')]
        attempts=[a for stage in stages for a in stage.get('response',stage).get('attempts',[])]
        result['semantic_evaluation']={
            'method':'blind-claims-then-gold-alignment','status':'experimental_not_human_validated',
            'recorded_attempts':len(attempts),
            'failed_transport_attempts':sum(a['status']=='error' for a in attempts),
            'recovered_requests':sum(len(stage.get('response',{}).get('attempts',[]))>1 for stage in stages),
            'evaluated_states':len(evaluations),
            'scored_states':sum('score' in r['evaluation'] for r in evaluations),
            'evaluator_failures':sum('score' not in r['evaluation'] for r in evaluations),
            'successful_api_responses':len(eval_responses),
            'input_tokens':sum((r.get('usage') or {}).get('prompt_tokens') or 0 for r in eval_responses),
            'output_tokens':sum((r.get('usage') or {}).get('completion_tokens') or 0 for r in eval_responses)}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_dir')
    parser.add_argument('--evaluation-dir')
    args=parser.parse_args()
    path=Path(args.run_dir)
    rows=[json.loads(line) for line in (path/'results.jsonl').read_text().splitlines()]
    evaluations=None
    if args.evaluation_dir:
        directory=Path(args.evaluation_dir)
        manifest=json.loads((directory/'manifest.json').read_text())
        for name,expected in manifest['source_hashes'].items():
            if hashlib.sha256((path/name).read_bytes()).hexdigest()!=expected:
                parser.error('Semantic evaluation source mismatch: '+name)
        evaluations=[json.loads(line) for line in (directory/'evaluations.jsonl').read_text().splitlines()]
    tasks={t['state']['task_id']:t for t in json.loads((path/'tasks.json').read_text())}
    result=summarize(rows,evaluations,tasks)
    (path/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='groups'},indent=2))


if __name__=='__main__':
    main()

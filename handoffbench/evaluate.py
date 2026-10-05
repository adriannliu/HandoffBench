"""Offline, opt-in semantic evaluation and calibration. Never alters chain results."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from .providers import Bedrock, OpenAI
from .semantic import evaluate, EXTRACT, ALIGN, VERSION
from .runtime import environment_metadata
from .budget import hop_type


def evaluate_run(run_dir, output, config, provider, final_only=False):
    run_dir=Path(run_dir); output=Path(output)
    tasks={t['state']['task_id']:t['state'] for t in json.loads((run_dir/'tasks.json').read_text())}
    rows=[json.loads(line) for line in (run_dir/'results.jsonl').read_text().splitlines()]
    jobs=[]
    keys=set()
    for row in rows:
        # Reduced-context controls are scored by execution only; their states are not handoffs of the gold task.
        if row.get('context_condition','full')!='full': continue
        chain_key=(row['task_id'],row['model'],row['format'],row['hops'],row['repeat'],hop_type(row),row.get('budget_level'))
        if chain_key in keys: raise ValueError('Duplicate source chain')
        keys.add(chain_key)
        events=row['transfers'][-1:] if final_only else row['transfers']
        # No intermediate incomplete chain is mislabeled as a final handoff.
        if final_only and (not events or events[0]['hop']!=row['hops']): events=[]
        for event in events:
            if 'response' not in event or event.get('output_failure'): continue
            identity=dict({k:row[k] for k in ('task_id','model','format','hops','repeat')},hop_type=hop_type(row),budget_level=row.get('budget_level'))
            identity['hop']=event['hop']
            jobs.append((identity,event['response']['text'],tasks[row['task_id']]))
        if row['hops']==0 and 'initial_payload' in row:
            identity=dict({k:row[k] for k in ('task_id','model','format','hops','repeat')},hop_type=hop_type(row),budget_level=row.get('budget_level'))
            identity['hop']=0
            jobs.append((identity,row['initial_payload'],tasks[row['task_id']]))
    output.mkdir(parents=True,exist_ok=False)
    manifest={'environment':environment_metadata(),'created_at':datetime.now(timezone.utc).isoformat(),'config':config,
              'version':VERSION,'scope':'final_only' if final_only else 'all_hops',
              'prompts':{'extract':EXTRACT,'align':ALIGN},'source_run':str(run_dir.resolve()),
              'source_hashes':{f:hashlib.sha256((run_dir/f).read_bytes()).hexdigest() for f in ('manifest.json','tasks.json','results.jsonl')},
              'code_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
              'status':'experimental_not_human_validated'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def work(job):
        identity,source,gold=job
        return dict(identity,evaluation=evaluate(source,gold,provider,config['model'],config.get('max_tokens',4096),config.get('max_attempts',1)))
    with (output/'evaluations.jsonl').open('w') as stream, ThreadPoolExecutor(max_workers=config.get('workers',2)) as pool:
        futures=[pool.submit(work,job) for job in jobs]
        for future in as_completed(futures):
            stream.write(json.dumps(future.result())+'\n');stream.flush()
    return len(jobs)


def calibrate(fixtures_path, output, config, provider):
    corpus=json.loads(Path(fixtures_path).read_text())
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report={'environment':environment_metadata(),'config':config,'annotation_source':corpus['annotation_source'],
            'independent_human_review':corpus['independent_human_review'],
            'fixtures_sha256':hashlib.sha256(Path(fixtures_path).read_bytes()).hexdigest(),
            'prompts':{'extract':EXTRACT,'align':ALIGN},'version':VERSION,'cases':[]}
    for case in corpus['cases']:
        result=evaluate(case['text'],case['gold'],provider,config['model'],config.get('max_tokens',4096),config.get('max_attempts',1))
        observed=result.get('score')
        agrees=observed is not None and all(
            (len(observed['hallucinated_claim_ids']) if k=='hallucinated_count' else observed[k])==v
            for k,v in case['expected'].items())
        report['cases'].append({'id':case['id'],'expected':case['expected'],'agrees':agrees,'evaluation':result})
        (output/'calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    report['cases_agree']=sum(c['agrees'] for c in report['cases'])
    report['case_count']=len(report['cases'])
    report['note']='Agent-authored labeled fixtures exercise known failure modes; agreement is not independent human validation.'
    (output/'calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    return report['cases_agree'],report['case_count']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run-dir');mode.add_argument('--fixtures')
    parser.add_argument('--config',default='experiments/semantic-evaluator.json')
    parser.add_argument('--output',required=True)
    parser.add_argument('--final-only',action='store_true')
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text())
    if not isinstance(config.get('model'),str) or not config['model']:
        parser.error('Specify an evaluator model')
    if type(config.get('workers',2)) is not int or not 1<=config.get('workers',2)<=16:
        parser.error('workers must be 1–16')
    if type(config.get('max_tokens',4096)) is not int or config.get('max_tokens',4096)<1:
        parser.error('max_tokens must be a positive integer')
    if config['provider']=='bedrock':
        provider=Bedrock(region=config.get('aws_region'),profile=config.get('aws_profile'))
    elif config['provider']=='openai': provider=OpenAI()
    else: parser.error('Evaluator provider must be bedrock or openai')
    if type(config.get('max_attempts',1)) is not int or not 1 <= config.get('max_attempts',1) <= 3:
        parser.error('max_attempts must be 1–3')
    from .runtime import awake
    with awake(config.get('prevent_idle_sleep',True)):
        dispatch(args, config, provider)


def dispatch(args, config, provider):
    if args.fixtures:
        if args.final_only: raise ValueError('--final-only requires --run-dir')
        print('Calibration agreements / cases:',calibrate(args.fixtures,args.output,config,provider))
    else:
        print('Evaluated states:',evaluate_run(args.run_dir,args.output,config,provider,args.final_only))


if __name__=='__main__': main()

import argparse
import json
from pathlib import Path
from .core import corpus_version, validate
from .conditions import CONDITIONS, removed_units
from .budget import check as check_pressure, pressures
from .formats import FORMATS, protocol
from .providers import Echo, OpenAI, Bedrock
from .runner import run


def main():
    parser=argparse.ArgumentParser(description='Run HandoffBench from a repository checkout')
    parser.add_argument('--config',default='experiments/pilot.json')
    parser.add_argument('--tasks',help='Task directory (default: the config\'s tasks key, else tasks)')
    parser.add_argument('--output',required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text())
    if config['provider'] not in ('echo','openai','bedrock'):
        parser.error('Unknown provider')
    if not config['formats'] or any(f not in FORMATS for f in config['formats']):
        parser.error('Invalid formats')
    if not config['hops'] or any(type(h) is not int or h < 0 for h in config['hops']):
        parser.error('Invalid hops')
    conditions=config.get('context_conditions',['full'])
    if not conditions or len(set(conditions))!=len(conditions) or any(c not in CONDITIONS for c in conditions):
        parser.error('context_conditions must be distinct values from '+', '.join(CONDITIONS))
    if not config['models'] or config['repeats'] < 1 or config['max_tokens'] < 1:
        parser.error('Models, repeats and max_tokens must be nonempty/positive')
    if type(config.get('read_timeout_seconds',90)) is not int or not 10 <= config.get('read_timeout_seconds',90) <= 3600:
        parser.error('read_timeout_seconds must be an integer between 10 and 3600')
    temperature=config.get('temperature',0)
    if type(temperature) not in (int,float) or not 0 <= temperature <= 1:
        parser.error('temperature must be a number from 0 to 1')
    if type(config.get('workers',1)) is not int or not 1 <= config.get('workers',1) <= 16:
        parser.error('workers must be an integer between 1 and 16')
    try:
        protocol(config)
        check_pressure(config)
    except ValueError as exc:
        parser.error(str(exc))
    tasks=[json.loads(p.read_text()) for p in sorted(Path(args.tasks or config.get('tasks','tasks')).glob('*.json'))]
    if 'task_ids' in config:
        found={t['state']['task_id'] for t in tasks}
        if not config['task_ids'] or not set(config['task_ids'])<=found:
            parser.error('task_ids must name tasks in the task directory: '+', '.join(sorted(set(config['task_ids'])-found)))
        tasks=[t for t in tasks if t['state']['task_id'] in config['task_ids']]
    if not tasks:
        parser.error('No tasks found')
    if len({corpus_version(t) for t in tasks})>1:
        parser.error('Do not mix task corpora in one run')
    for task in tasks:
        validate(task['state'])
        try:
            for condition in conditions:
                removed_units(task,condition)
        except ValueError as exc:
            parser.error(str(exc))
    cells=len(tasks)*len(conditions)*len(config['models'])*len(config['formats'])*config['repeats']
    treatments=[(h,p) for h in config['hops'] for p in ([('none',None)] if h==0 else pressures(config))]
    runs=cells*len(treatments)
    calls=cells*sum(h+1 for h,_ in treatments)
    # Budget measurement: one per handoff plus source and baseline counts (upper bound).
    counts=cells*sum(h+1 for h,(kind,_) in treatments if kind=='budgeted_summary')+len(config['models'])
    live=config['provider']!='echo'
    print(json.dumps({'chains':runs,'maximum_api_calls':calls if live else 0,
                      'maximum_token_count_calls':counts if live and counts>len(config['models']) else 0,
                      'provider':config['provider']}))
    if not args.dry_run:
        provider = (OpenAI(temperature) if config['provider']=='openai' else
                    Bedrock(region=config.get('aws_region'), profile=config.get('aws_profile'),
                            read_timeout=config.get('read_timeout_seconds', 90), temperature=temperature)
                    if config['provider']=='bedrock' else Echo())
        from .runtime import awake
        with awake(config.get('prevent_idle_sleep',True)):
            print('Completed chains:',run(tasks,config,provider,args.output))


if __name__ == '__main__':
    main()

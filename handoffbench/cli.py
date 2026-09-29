import argparse
import json
from pathlib import Path
from .core import validate
from .formats import FORMATS, protocol
from .providers import Echo, OpenAI, Bedrock
from .runner import run


def main():
    parser=argparse.ArgumentParser(description='Run HandoffBench from a repository checkout')
    parser.add_argument('--config',default='experiments/pilot.json')
    parser.add_argument('--tasks',default='tasks')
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
    if not config['models'] or config['repeats'] < 1 or config['max_tokens'] < 1:
        parser.error('Models, repeats and max_tokens must be nonempty/positive')
    if type(config.get('workers',1)) is not int or not 1 <= config.get('workers',1) <= 16:
        parser.error('workers must be an integer between 1 and 16')
    try:
        protocol(config)
    except ValueError as exc:
        parser.error(str(exc))
    tasks=[json.loads(p.read_text()) for p in sorted(Path(args.tasks).glob('*.json'))]
    if not tasks:
        parser.error('No tasks found')
    for task in tasks:
        validate(task['state'])
    runs=len(tasks)*len(config['models'])*len(config['formats'])*len(config['hops'])*config['repeats']
    calls=len(tasks)*len(config['models'])*len(config['formats'])*sum(h+1 for h in config['hops'])*config['repeats']
    print(json.dumps({'chains':runs,'maximum_api_calls':calls if config['provider']!='echo' else 0,'provider':config['provider']}))
    if not args.dry_run:
        provider = (OpenAI() if config['provider']=='openai' else
                    Bedrock(region=config.get('aws_region'), profile=config.get('aws_profile'))
                    if config['provider']=='bedrock' else Echo())
        from .runtime import awake
        with awake(config.get('prevent_idle_sleep',True)):
            print('Completed chains:',run(tasks,config,provider,args.output))


if __name__ == '__main__':
    main()

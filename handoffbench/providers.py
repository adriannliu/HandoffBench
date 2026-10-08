import json
import os
import urllib.request


class OpenAI:
    def __init__(self, temperature=0):
        self.temperature = temperature
        self.key = os.environ.get('OPENAI_API_KEY')
        if not self.key:
            raise ValueError('Set OPENAI_API_KEY in your local environment; do not commit it.')

    def complete(self, model, messages, max_tokens):
        body = {'model': model, 'messages': messages, 'temperature': self.temperature,
                'max_completion_tokens': max_tokens}
        request = urllib.request.Request('https://api.openai.com/v1/chat/completions',
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + self.key,
            'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.load(response)
        choice = result['choices'][0]
        return {'text': choice['message'].get('content') or '',
                'usage': result.get('usage'), 'model': result.get('model'),
                'response_id': result.get('id'), 'fingerprint': result.get('system_fingerprint'),
                'finish_reason': choice.get('finish_reason')}


class Echo:
    """Transport-only fixture. Never produces claims about real model quality."""
    def complete(self, model, messages, max_tokens):
        text = messages[-1]['content']
        # Execution fixture intentionally fails; it never reads hidden answers.
        if messages[0]['content'].startswith('Execute'):
            text = '{}'
        return {'text': text, 'usage': None, 'model': 'fixture-echo',
                'finish_reason': 'stop'}


class Bedrock:
    """AWS-billed inference via Converse and the standard AWS credential chain."""
    def __init__(self, region=None, profile=None, client=None, read_timeout=90, temperature=0):
        self.temperature = temperature
        if client is not None:
            self.client = client
            return
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:
            raise ValueError('Install the AWS extra: pip install -e ".[aws]"') from exc
        session = boto3.Session(profile_name=profile, region_name=region)
        if 'reasoningContent' not in session._session.get_service_model('bedrock-runtime').shape_for('ContentBlock').members:
            raise ValueError('AWS SDK is too old for reasoningContent; install the project AWS extra before live runs')
        if not session.region_name:
            raise ValueError('Set aws_region in the experiment or AWS_DEFAULT_REGION')
        self.client = session.client('bedrock-runtime', config=Config(
            connect_timeout=10, read_timeout=read_timeout, retries={'total_max_attempts':1}))

    def complete(self, model, messages, max_tokens):
        result = self.client.converse(
            modelId=model,
            system=[{'text':m['content']} for m in messages if m['role']=='system'],
            messages=[{'role':m['role'],'content':[{'text':m['content']}]} for m in messages if m['role']!='system'],
            inferenceConfig={'temperature':self.temperature,'maxTokens':max_tokens})
        blocks = result['output']['message']['content']
        usage = result.get('usage',{})
        return {'text': ''.join(b['text'] for b in blocks if 'text' in b),
                'usage': {'prompt_tokens':usage.get('inputTokens'),
                          'completion_tokens':usage.get('outputTokens'),
                          'total_tokens':usage.get('totalTokens'),
                          'provider_usage':usage},
                'model':model, 'response_id':result.get('ResponseMetadata',{}).get('RequestId'),
                'finish_reason':result.get('stopReason'), 'metrics':result.get('metrics'),
                'output_blocks':blocks}

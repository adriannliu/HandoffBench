import unittest
from handoffbench.providers import Bedrock


class ProviderTests(unittest.TestCase):
    def test_bedrock_request_and_response(self):
        class Client:
            def converse(self,**kwargs):
                self.request=kwargs
                return {'output':{'message':{'content':[{'reasoningContent':{'reasoningText':{'text':'private reasoning'}}},{'text':'answer'}]}},
                        'usage':{'inputTokens':12,'outputTokens':4,'totalTokens':16},
                        'stopReason':'end_turn','ResponseMetadata':{'RequestId':'test-id'}}
        client=Client()
        result=Bedrock(client=client).complete('model-id',[{'role':'system','content':'instruction'},{'role':'user','content':'state'}],512)
        self.assertEqual(client.request,{'modelId':'model-id','system':[{'text':'instruction'}],
            'messages':[{'role':'user','content':[{'text':'state'}]}],
            'inferenceConfig':{'temperature':0,'maxTokens':512}})
        self.assertEqual(result['text'],'answer')
        self.assertEqual(result['usage']['prompt_tokens'],12)
        self.assertEqual(result['response_id'],'test-id')
        self.assertEqual(len(result['output_blocks']),2)

    def test_provider_error_is_not_hidden(self):
        class Client:
            def converse(self,**kwargs): raise RuntimeError('access denied')
        with self.assertRaisesRegex(RuntimeError,'access denied'):
            Bedrock(client=Client()).complete('model',[],100)


class TransientTests(unittest.TestCase):
    def test_errors_without_a_response_do_not_crash_classification(self):
        from handoffbench.runtime import transient

        class NoResponse(Exception):
            response = None
        self.assertFalse(transient(NoResponse('dropped')))


class TemperatureTests(unittest.TestCase):
    def test_bedrock_sends_configured_temperature(self):
        sent = {}

        class Client:
            def converse(self, **kwargs):
                sent.update(kwargs)
                return {'output': {'message': {'content': [{'text': 'ok'}]}}, 'usage': {}, 'stopReason': 'end_turn'}
        from handoffbench.providers import Bedrock
        Bedrock(client=Client(), temperature=0.7).complete('m', [{'role': 'user', 'content': 'hi'}], 8)
        self.assertEqual(sent['inferenceConfig']['temperature'], 0.7)
        Bedrock(client=Client()).complete('m', [{'role': 'user', 'content': 'hi'}], 8)
        self.assertEqual(sent['inferenceConfig']['temperature'], 0)

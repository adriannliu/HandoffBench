import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from handoffbench.runtime import request, RequestFailure, output_failure, awake
from handoffbench.runner import run_chain
from handoffbench.semantic import alignment_score, evaluate
from handoffbench.core import verify
from handoffbench.formats import public_state, encode_public, decode_public

TASK = json.loads(next(Path('tasks').glob('HB004*')).read_text())

class ReadTimeoutError(Exception): pass

class SequenceProvider:
    def __init__(self, responses): self.responses=iter(responses); self.calls=0
    def complete(self,*args):
        self.calls+=1
        answer=next(self.responses)
        if isinstance(answer,Exception): raise answer
        return answer

class FailureFixTests(unittest.TestCase):
    @patch('handoffbench.runtime.time.sleep')
    def test_transport_retry_records_failure_and_first_success(self,sleep):
        p=SequenceProvider([ReadTimeoutError('timeout'), {'text':'answer','finish_reason':'end_turn'}])
        r=request(p,'m',[],100,'extraction',3)
        self.assertEqual([a['status'] for a in r['attempts']],['error','success'])
        self.assertNotEqual(r['attempts'][0]['attempt_id'],r['attempts'][1]['attempt_id'])
        self.assertIn('started_at',r['attempts'][0])
        self.assertIn('clock_or_suspend_gap_seconds',r['attempts'][0])
        self.assertEqual(p.calls,2)

    @patch('handoffbench.runtime.time.sleep')
    def test_retries_bounded_and_permanent_errors_not_retried(self,sleep):
        p=SequenceProvider([ReadTimeoutError('timeout')]*3)
        with self.assertRaises(RequestFailure) as caught: request(p,'m',[],100,'alignment',3)
        self.assertEqual(len(caught.exception.attempts),3)
        p=SequenceProvider([ValueError('bad request')])
        with self.assertRaises(RequestFailure): request(p,'m',[],100,'alignment',3)
        self.assertEqual(p.calls,1)

    def test_empty_or_truncated_handoff_never_forwarded(self):
        for response in ({'text':'','finish_reason':'end_turn'}, {'text':'partial','finish_reason':'max_tokens'}):
            p=SequenceProvider([response])
            row=run_chain(TASK,'m','prose',3,0,dict(provider='test',formats=['prose'],input_protocol='id-free-v3',max_tokens=100),p)
            self.assertEqual(p.calls,1)
            self.assertNotIn('execution',row)
            self.assertNotIn('provider_error',row)
            self.assertEqual(row['chain_failure'],output_failure(response))

    def test_truncated_evaluator_not_retried_as_transport(self):
        p=SequenceProvider([{'text':'','finish_reason':'max_tokens'}])
        result=evaluate('source',TASK['state'],p,'m',100,3)
        self.assertEqual(p.calls,1)
        self.assertEqual(result['extraction']['output_failure'],'output_truncated')
        self.assertNotIn('score',result)

    def test_number_contract_preserves_legacy_and_rejects_booleans(self):
        self.assertTrue(verify(TASK,{'timeout_ms':1250.0,'attempts':3.0})['task_success'])
        old=copy.deepcopy(TASK);old['verifier'].pop('comparison')
        self.assertFalse(verify(old,{'timeout_ms':1250.0,'attempts':3})['task_success'])
        for value in (True,'1250',float('nan'),float('inf'),1250.1):
            self.assertFalse(verify(TASK,{'timeout_ms':value,'attempts':3})['task_success'])

    def test_multiline_markdown_does_not_accept_malformed_or_duplicate_fields(self):
        state=public_state(TASK['state'])
        text=encode_public(state,'markdown')
        # A populated value must survive multiline formatting, not just empty arrays.
        compact=json.dumps(state['units'][0]['value'],ensure_ascii=False)
        text=text.replace(compact,json.dumps(state['units'][0]['value'],indent=2))
        self.assertEqual(decode_public(text,'markdown'),state)
        with self.assertRaises(ValueError):decode_public(text+'\n- references: []','markdown')
        with self.assertRaises(ValueError):decode_public(text.replace('"objective"','{"objective"}',1),'markdown')

    def test_per_claim_dispositions_require_total_consistent_coverage(self):
        gold={'units':[{'id':'u1','type':'fact'}]}
        claims={'claims':[{'id':'c1'},{'id':'c2'}]}
        a={'units':[dict(id='u1',meaning='equivalent',observed_type='fact',refs_preserved=True,claim_ids=['c1'])],
           'claim_assessments':[{'id':'c1','disposition':'aligned'},{'id':'c2','disposition':'unassessed'}]}
        _,score=alignment_score(json.dumps(a),gold,claims,version='0.5')
        self.assertEqual(score['unassessed_claim_rate'],.5)
        for bad in (a['claim_assessments'][:1],a['claim_assessments']*2,
                    [{'id':'c1','disposition':'hallucinated'},{'id':'c2','disposition':'unassessed'}],
                    [{'id':'c1','disposition':'aligned'},{'id':'c2','disposition':'aligned'}]):
            b=dict(a,claim_assessments=bad)
            with self.assertRaises(ValueError):alignment_score(json.dumps(b),gold,claims,version='0.5')

    @patch('handoffbench.runtime.subprocess.Popen')
    @patch('handoffbench.runtime.platform.system',return_value='Darwin')
    def test_awake_guard_cleans_up_on_failure(self,system,popen):
        with self.assertWarns(UserWarning):
            with self.assertRaises(RuntimeError):
                with awake(): raise RuntimeError('stop')
        popen.return_value.terminate.assert_called_once()
        popen.return_value.wait.assert_called_once()

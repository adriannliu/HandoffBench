import json
import tempfile
import unittest
from pathlib import Path
from handoffbench.formats import FORMATS, handoff_prompt, initial_payload, protocol
from handoffbench.providers import Echo
from handoffbench.runner import run_chain
from handoffbench.summarize import summarize

TASK=json.loads(Path('tasks/HB008-dependency-loss.json').read_text())

class ProseTests(unittest.TestCase):
    def test_all_formats_have_identical_initial_content(self):
        payloads=[initial_payload(TASK['state'],f,'common-source-v2') for f in FORMATS]
        self.assertEqual(len(set(payloads)),1)
        self.assertNotIn('verifier',payloads[0])

    def test_prose_protocol_and_guidance(self):
        self.assertEqual(protocol({'formats':['json','prose']}),'id-free-v3')
        with self.assertRaises(ValueError): protocol({'formats':['prose'],'input_protocol':'serialized-v1'})
        free=handoff_prompt('prose','common-source-v2')
        guided=handoff_prompt('guided_prose','common-source-v2')
        self.assertIn('Do not include benchmark unit IDs',free)
        self.assertNotIn('Before finishing, check',free)
        self.assertTrue(guided.startswith(free))

    def test_prose_is_relayed_raw_and_not_miscounted_as_parse_failure(self):
        class Provider:
            def __init__(self): self.inputs=[]
            def complete(self,model,messages,max_tokens):
                self.inputs.append(messages[-1]['content'])
                return {'text':'The migration is blocked by backup verification.' if len(self.inputs)<4 else '{"migrate":false,"blocker":"backup_verified"}','usage':None}
        p=Provider()
        c={'formats':['prose'],'provider':'echo','max_tokens':1024}
        row=run_chain(TASK,'m','prose',3,0,c,p)
        self.assertEqual(p.inputs[1:],['The migration is blocked by backup verification.']*3)
        self.assertTrue(row['execution']['score']['task_success'])
        self.assertEqual(len(row['transfers']),3)
        self.assertTrue(all('from_gold' not in t and 'error' not in t for t in row['transfers']))
        g=summarize([row])['groups'][0]
        self.assertEqual(g['final_state_parse_failures'],0)
        self.assertIsNone(g['semantic_retention'])
        self.assertFalse(g['deterministic_score_applicable'])

    def test_zero_hop_execution_uses_the_same_source(self):
        c={'formats':list(FORMATS),'provider':'echo','max_tokens':1024}
        sources=[run_chain(TASK,'m',f,0,0,c,Echo())['execution']['messages'][-1]['content'] for f in FORMATS]
        self.assertEqual(len(set(sources)),1)

class ProseComplianceTests(unittest.TestCase):
    def test_id_leakage_and_lists_are_observable_not_repaired(self):
        from handoffbench.formats import prose_diagnostics
        text='HB008.U001 says:\n- Backups must be verified.'
        result=prose_diagnostics(text)
        self.assertFalse(result['surface_compliant'])
        self.assertEqual(result['issues'],['benchmark_ids','list_items'])
        self.assertTrue(prose_diagnostics('Verify the backup before migration.')['surface_compliant'])

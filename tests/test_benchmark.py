import copy
import json
import tempfile
import unittest
from pathlib import Path
from handoffbench.core import encode, decode, score, verify, validate, FORMATS
from handoffbench.providers import Echo
from handoffbench.runner import run

TASKS=[json.loads(p.read_text()) for p in sorted(Path('tasks').glob('*.json'))]


class BenchmarkTests(unittest.TestCase):
    def test_all_tasks_all_formats_roundtrip(self):
        self.assertEqual(len(TASKS),10)
        for task in TASKS:
            for fmt in FORMATS:
                with self.subTest(task=task['state']['task_id'],format=fmt):
                    self.assertEqual(decode(encode(task['state'],fmt),fmt),task['state'])
                    self.assertEqual(score(task['state'],task['state'])['semantic_retention'],1)

    def test_fault_categories(self):
        gold=TASKS[1]['state']
        state=copy.deepcopy(gold)
        state['units'][1]['type']='fact'
        state['units'][1]['value']['rps']=2000
        removed=state['units'].pop()
        new=copy.deepcopy(removed)
        new['id']='HB002.U999'
        state['units'].append(new)
        metrics=score(gold,state)
        self.assertEqual(metrics['mutated'],['HB002.U002'])
        self.assertEqual(metrics['type_changed'],['HB002.U002'])
        self.assertEqual(metrics['dropped'],[removed['id']])
        self.assertEqual(metrics['hallucinated'],['HB002.U999'])
        self.assertLess(metrics['semantic_retention'],1)

    def test_provenance_loss(self):
        gold=TASKS[5]['state']
        changed=copy.deepcopy(gold)
        changed['units'][2]['refs']=[]
        self.assertEqual(score(gold,changed)['refs_changed'],['HB006.U003'])

    def test_rephrasing_is_audited_separately(self):
        gold=TASKS[0]['state']
        changed=copy.deepcopy(gold)
        changed['units'][0]['content']='A rephrased objective'
        metrics=score(gold,changed)
        self.assertEqual(metrics['semantic_retention'],1)
        self.assertEqual(metrics['content_changed'],['HB001.U001'])

    def test_verifiers_reject_missing_or_wrong_fields(self):
        for task in TASKS:
            self.assertTrue(verify(task,task['verifier']['expected'])['task_success'])
            self.assertFalse(verify(task,{})['task_success'])
            for field in task['verifier']['constraints']:
                bad=dict(task['verifier']['expected'])
                bad[field]='WRONG'
                self.assertIn(field,verify(task,bad)['constraint_violations'])

    def test_duplicate_ids_rejected(self):
        bad=copy.deepcopy(TASKS[0]['state'])
        bad['units'].append(bad['units'][0])
        with self.assertRaises(ValueError):
            validate(bad)

    def test_duplicate_json_yaml_keys_rejected(self):
        for fmt,text in [('json','{"x":1,"x":2}'),('yaml','x: 1\nx: 2')]:
            with self.assertRaises(ValueError):
                decode(text,fmt)

    def test_pipeline_has_no_gold_in_execution(self):
        config=dict(provider='echo',models=['fixture'],formats=list(FORMATS),hops=[1,3,5],repeats=1,order_seed=42,max_tokens=4096)
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'run'
            self.assertEqual(run(TASKS,config,Echo(),out),90)
            rows=[json.loads(line) for line in (out/'results.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),90)
            for row in rows:
                self.assertEqual(len(row['transfers']),row['hops'])
                self.assertEqual(row['transfers'][-1]['from_gold']['semantic_retention'],1)
                self.assertFalse(row['execution']['score']['task_success'])
                self.assertNotIn('verifier',row['execution']['messages'][-1]['content'])

    def test_invalid_output_is_forwarded_without_repair(self):
        class Broken:
            def __init__(self): self.inputs=[]
            def complete(self,model,messages,max_tokens):
                self.inputs.append(messages[-1]['content'])
                return {'text':'BROKEN','usage':None}
        provider=Broken()
        config=dict(provider='echo',models=['fixture'],formats=['json'],hops=[3],repeats=1,order_seed=42,max_tokens=4096)
        with tempfile.TemporaryDirectory() as root:
            run(TASKS[:1],config,provider,Path(root)/'run')
        self.assertEqual(provider.inputs[1:],['BROKEN']*3)


if __name__=='__main__':
    unittest.main()

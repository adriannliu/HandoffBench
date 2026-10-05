import copy
import json
import tempfile
import unittest
from pathlib import Path
from handoffbench.providers import Echo
from handoffbench.runner import run


class ResumeTests(unittest.TestCase):
    def test_resume_retains_completed_rows_without_calls(self):
        task=json.loads(next(Path('tasks').glob('*.json')).read_text())
        config=dict(provider='echo',models=['fixture'],formats=['json'],hops=[1,3],repeats=1,order_seed=42,max_tokens=4096,workers=2)
        class NoCalls:
            def complete(self,*args): raise AssertionError('Resume repeated a completed chain')
        with tempfile.TemporaryDirectory() as root:
            first=Path(root)/'first'
            run([task],config,Echo(),first)
            updated=dict(config,resume_from=str(first))
            second=Path(root)/'second'
            self.assertEqual(run([task],updated,NoCalls(),second),2)
            self.assertEqual((first/'results.jsonl').read_text(),(second/'results.jsonl').read_text())
            changed=copy.deepcopy(task)
            changed['state']['units'][0]['content']='changed'
            with self.assertRaises(ValueError):
                run([changed],updated,NoCalls(),Path(root)/'third')


class ResumeRetryTests(unittest.TestCase):
    def test_resume_reruns_provider_errors_but_keeps_output_failures(self):
        task=json.loads(next(Path('tasks').glob('*.json')).read_text())
        config=dict(provider='echo',models=['fixture'],formats=['json'],hops=[1,3],repeats=1,order_seed=42,max_tokens=4096)
        with tempfile.TemporaryDirectory() as root:
            first=Path(root)/'first'
            run([task],config,Echo(),first)
            rows=[json.loads(l) for l in (first/'results.jsonl').read_text().splitlines()]
            rows[0]['provider_error']='ConnectionClosedError: dropped'
            rows[1]['chain_failure']='output_truncated'
            (first/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            second=Path(root)/'second'
            self.assertEqual(run([task],dict(config,resume_from=str(first)),Echo(),second),2)
            resumed=[json.loads(l) for l in (second/'results.jsonl').read_text().splitlines()]
            self.assertFalse(any('provider_error' in r for r in resumed))
            self.assertEqual(sum(r.get('chain_failure')=='output_truncated' for r in resumed),1)
            self.assertEqual(len(json.loads((second/'resume-retried.json').read_text())),1)

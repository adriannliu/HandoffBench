import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from handoffbench.evaluate import evaluate_run
from handoffbench.runner import run
from handoffbench.providers import Echo
from handoffbench.formats import FORMATS
from handoffbench.summarize import summarize

TASK=json.loads(Path('tasks/HB008-dependency-loss.json').read_text())

class EvaluationPipelineTests(unittest.TestCase):
    def test_all_formats_use_same_evaluator_without_mutating_chain_results(self):
        config=dict(provider='echo',models=['m'],formats=list(FORMATS),hops=[1,3],repeats=1,max_tokens=1024,order_seed=42,workers=2)
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/'source';destination=Path(root)/'evaluation'
            run([TASK],config,Echo(),source)
            before=(source/'results.jsonl').read_bytes()
            with patch('handoffbench.evaluate.evaluate',return_value={'error_kind':'test-sentinel'}) as evaluate:
                count=evaluate_run(source,destination,{'model':'shared-evaluator','workers':1},object())
            self.assertEqual(count,20)
            self.assertEqual(evaluate.call_count,20)
            self.assertTrue(all(c.args[3]=='shared-evaluator' for c in evaluate.call_args_list))
            self.assertEqual((source/'results.jsonl').read_bytes(),before)
            rows=[json.loads(s) for s in before.decode().splitlines()]
            evaluations=[json.loads(s) for s in (destination/'evaluations.jsonl').read_text().splitlines()]
            summary=summarize(rows,evaluations)
            self.assertEqual(sum(g['assisted_evaluator_errors'] for g in summary['groups']),10)
            self.assertTrue(all(g['assisted_semantic_retention'] is None for g in summary['groups']))

    def test_final_only_and_zero_hop_controls(self):
        config=dict(provider='echo',models=['m'],formats=['prose'],hops=[0,3],repeats=1,max_tokens=1024,order_seed=42)
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/'source';destination=Path(root)/'evaluation'
            run([TASK],config,Echo(),source)
            with patch('handoffbench.evaluate.evaluate',return_value={'error_kind':'test-sentinel'}):
                self.assertEqual(evaluate_run(source,destination,{'model':'evaluator'},object(),final_only=True),2)
            rows=[json.loads(s) for s in (destination/'evaluations.jsonl').read_text().splitlines()]
            self.assertEqual({r['hop'] for r in rows},{0,3})

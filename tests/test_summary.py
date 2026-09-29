import unittest
from handoffbench.summarize import summarize

class SummaryTests(unittest.TestCase):
    def test_errors_are_not_zero_retention(self):
        base=dict(model='m',format='json',hops=1,repeat=0,fixture=False)
        rows=[dict(base,transfers=[{'response':{'text':'bad','usage':None},'error':'parse error'}],execution={'score':{'task_success':False,'constraint_violation_rate':None}}),dict(base,transfers=[{'error':'provider error'}],provider_error='error')]
        result=summarize(rows)
        group=result['groups'][0]
        self.assertIsNone(group['semantic_retention'])
        self.assertEqual(group['final_state_parse_failures'],1)
        self.assertEqual(group['provider_error_chains'],1)
        self.assertEqual(group['execution_scored'],1)
        self.assertEqual(group['task_success_rate'],0)
        self.assertFalse(result['token_usage_available'])

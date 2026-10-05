import json
import unittest
from pathlib import Path
from handoffbench.diagnose import diagnose, diagnose_row, recover
from handoffbench.summarize import summarize

TASK = json.loads(next(Path('corpora/v2/tasks').glob('HB101*.json')).read_text())
GOOD = dict(TASK['verifier']['expected'])


class RecoverTests(unittest.TestCase):
    def test_parse_kinds(self):
        self.assertEqual(recover('{"a": 1}')[1], 'strict')
        self.assertEqual(recover('[1]')[1], 'not_object')
        self.assertEqual(recover('```json\n{"a": 1}\n```'), ({'a': 1}, 'fenced_json'))
        self.assertEqual(recover('Reasoning {not json} then {"a": 2}'), ({'a': 2}, 'surrounding_text'))
        self.assertEqual(recover('no answer here')[1], 'unparseable')

    def test_last_object_wins_after_reasoning(self):
        text = 'Draft: {"a": 1}\nFinal answer:\n{"a": 3}'
        self.assertEqual(recover(text), ({'a': 3}, 'surrounding_text'))


class DiagnoseTests(unittest.TestCase):
    def test_correct_strict_answer(self):
        d = diagnose(TASK, json.dumps(GOOD))
        self.assertTrue(d['contract_ok'] and d['decision_success'])

    def test_fenced_correct_answer_is_contract_failure_only(self):
        d = diagnose(TASK, '```json\n' + json.dumps(GOOD) + '\n```')
        self.assertFalse(d['contract_ok'])
        self.assertTrue(d['decision_success'])

    def test_wrong_value_is_a_decision_failure(self):
        d = diagnose(TASK, json.dumps(dict(GOOD, region='us-east-1')))
        self.assertTrue(d['contract_ok'])
        self.assertFalse(d['decision_success'])
        self.assertEqual(d['wrong_value_fields'], ['region'])
        self.assertEqual(d['constraint_violations'], ['region'])

    def test_missing_and_mistyped_fields_are_contract_failures(self):
        answer = dict(GOOD, request_timeout_ms='2500')
        del answer['deploy']
        d = diagnose(TASK, json.dumps(answer))
        self.assertFalse(d['contract_ok'])
        self.assertEqual(d['missing_fields'], ['deploy'])
        self.assertEqual(d['type_mismatches'], ['request_timeout_ms'])
        self.assertEqual(d['wrong_value_fields'], [])

    def test_unscored_rows(self):
        tasks = {'HB101': TASK}
        self.assertIsNone(diagnose_row({'task_id': 'HB101', 'execution': {}}, tasks))
        self.assertIsNone(diagnose_row({'task_id': 'HB101', 'chain_failure': 'output_truncated',
                                        'execution': {'response': {'text': '{}'}}}, tasks))


class SummaryTests(unittest.TestCase):
    def test_summary_reports_strict_and_decision_rates_side_by_side(self):
        def row(text, strict):
            return {'task_id': 'HB101', 'model': 'm', 'format': 'json', 'hops': 0, 'repeat': 0, 'transfers': [],
                    'execution': {'response': {'text': text}, 'score': {'task_success': strict, 'constraint_violation_rate': None}}}
        rows = [row(json.dumps(GOOD), True), dict(row('```json\n' + json.dumps(GOOD) + '\n```', False), repeat=1),
                dict(row(json.dumps(dict(GOOD, deploy=False)), False), repeat=2)]
        group = summarize(rows, tasks={'HB101': TASK})['groups'][0]
        self.assertAlmostEqual(group['end_to_end_success_rate'], 1 / 3)
        self.assertAlmostEqual(group['decision_success_rate'], 2 / 3)
        self.assertEqual(group['contract_failure_kinds'], {'fenced_json': 1})
        self.assertEqual(group['decision_failures'], 1)
        self.assertNotIn('decision_success_rate', summarize(rows)['groups'][0])


if __name__ == '__main__':
    unittest.main()

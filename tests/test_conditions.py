import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from handoffbench.conditions import condition_state, removed_units
from handoffbench.core import validate
from handoffbench.evaluate import evaluate_run
from handoffbench.providers import Echo
from handoffbench.runner import run, run_chain
from handoffbench.summarize import summarize, guessability

TASKS = sorted(Path('tasks').glob('*.json'))


def load(name):
    return json.loads(next(p for p in TASKS if p.name.startswith(name)).read_text())


class ConditionTests(unittest.TestCase):
    def test_every_task_has_a_valid_critical_unit(self):
        for path in TASKS:
            task = json.loads(path.read_text())
            unit = task['ablation']['critical_unit']
            state = condition_state(task, 'critical_ablated')
            self.assertNotIn(unit, {u['id'] for u in state['units']})
            self.assertEqual(len(state['units']), len(task['state']['units']) - 1)

    def test_objective_only_keeps_only_the_objective(self):
        for path in TASKS:
            state = condition_state(json.loads(path.read_text()), 'objective_only')
            self.assertEqual([u['type'] for u in state['units']], ['objective'])

    def test_ablation_strips_dangling_references(self):
        task = load('HB006')
        state = condition_state(task, 'critical_ablated')
        validate(state)
        self.assertEqual(next(u for u in state['units'] if u['id'] == 'HB006.U003')['refs'], [])
        # The source task is never mutated.
        self.assertEqual(next(u for u in task['state']['units'] if u['id'] == 'HB006.U003')['refs'], ['HB006.U002'])

    def test_full_condition_is_the_unchanged_source(self):
        task = load('HB001')
        self.assertEqual(removed_units(task, 'full'), [])
        self.assertEqual(condition_state(task, 'full'), task['state'])

    def test_unknown_condition_or_missing_annotation_is_rejected(self):
        task = load('HB001')
        with self.assertRaises(ValueError):
            removed_units(task, 'shuffled')
        with self.assertRaises(ValueError):
            removed_units(dict(task, ablation={}), 'critical_ablated')

    def test_chain_records_condition_and_reduced_payload(self):
        task = load('HB001')
        config = dict(provider='echo', formats=['json'], input_protocol='id-free-v3', max_tokens=1024)
        row = run_chain(task, 'm', 'json', 0, 0, config, Echo(), 'critical_ablated')
        self.assertEqual(row['context_condition'], 'critical_ablated')
        self.assertEqual(row['removed_units'], ['HB001.U004'])
        self.assertNotIn('Customer data must stay in eu-west', row['initial_payload'])
        self.assertNotIn('Customer data must stay in eu-west', row['execution']['messages'][1]['content'])


class ConditionRunTests(unittest.TestCase):
    def test_conditions_are_distinct_chains_and_summarized_separately(self):
        tasks = [load('HB001'), load('HB006')]
        config = dict(provider='echo', models=['fixture'], formats=['json'], hops=[0, 1], repeats=1,
                      order_seed=1, max_tokens=1024, input_protocol='id-free-v3',
                      context_conditions=['full', 'objective_only', 'critical_ablated'])
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'run'
            self.assertEqual(run(tasks, config, Echo(), out), 12)
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertEqual(manifest['context_conditions']['critical_ablated']['HB001'], ['HB001.U004'])
            rows = [json.loads(l) for l in (out / 'results.jsonl').read_text().splitlines()]
            result = summarize(rows)
            self.assertEqual({g['context_condition'] for g in result['groups']},
                             {'full', 'objective_only', 'critical_ablated'})
            # Resume distinguishes conditions instead of treating them as duplicates.
            class NoCalls:
                def complete(self, *args): raise AssertionError('Resume repeated a completed chain')
            self.assertEqual(run(tasks, dict(config, resume_from=str(out)), NoCalls(), Path(root) / 'resumed'), 12)
            # Semantic evaluation covers full-context handoffs only.
            class Judge:
                def complete(self, *args): raise RuntimeError('offline')
            self.assertEqual(evaluate_run(out, Path(root) / 'eval', {'model': 'judge'}, Judge(), final_only=True), 4)

    def test_guessability_flags_high_no_context_success(self):
        def row(task, cond, success, hops=0):
            return {'task_id': task, 'model': 'm', 'format': 'json', 'hops': hops, 'repeat': 0,
                    'context_condition': cond, 'transfers': [],
                    'execution': {'score': {'task_success': success}}}
        rows = [row('HB001', 'objective_only', True), row('HB001', 'full', True),
                row('HB002', 'objective_only', False), row('HB002', 'critical_ablated', False),
                row('HB002', 'objective_only', True, hops=1),
                dict(row('HB002', 'objective_only', True), provider_error='boom')]
        report = {e['task_id']: e for e in guessability(rows)}
        self.assertTrue(report['HB001']['flagged_for_redesign'])
        self.assertEqual(report['HB001']['full']['success_rate'], 1)
        # Only hop-0 chains without infrastructure errors count.
        self.assertEqual(report['HB002']['objective_only'], {'chains': 1, 'success_rate': 0})
        self.assertFalse(report['HB002']['flagged_for_redesign'])

    def test_legacy_rows_default_to_full_context(self):
        rows = [{'task_id': 'HB001', 'model': 'm', 'format': 'json', 'hops': 0, 'repeat': 0, 'transfers': []}]
        self.assertEqual(summarize(rows)['groups'][0]['context_condition'], 'full')
        self.assertIsNone(guessability(rows)[0]['flagged_for_redesign'])

    def test_cli_rejects_unknown_condition(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / 'c.json'
            config.write_text(json.dumps(dict(provider='echo', models=['m'], formats=['json'], hops=[0],
                                              repeats=1, order_seed=1, max_tokens=64,
                                              context_conditions=['full', 'bogus'])))
            result = subprocess.run([sys.executable, '-m', 'handoffbench.cli', '--config', str(config),
                                     '--output', str(Path(root) / 'o'), '--dry-run'], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('context_conditions', result.stderr)


if __name__ == '__main__':
    unittest.main()

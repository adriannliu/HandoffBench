import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from handoffbench.budget import TokenCounter, pressures, check, hop_type
from handoffbench.providers import Echo
from handoffbench.runner import run, run_chain
from handoffbench.summarize import summarize

TASK = json.loads(next(Path('corpora/v2/tasks').glob('HB101*.json')).read_text())
BASE = dict(provider='echo', models=['m'], formats=['json'], repeats=1, order_seed=3,
            max_tokens=4096, input_protocol='id-free-v3')


class Usage:
    """Reports one input token per character, plus three tokens of message overhead."""
    def __init__(self):
        self.calls = 0

    def complete(self, model, messages, max_tokens):
        self.calls += 1
        return {'text': 'x', 'usage': {'prompt_tokens': len(messages[-1]['content']) + 3},
                'finish_reason': 'max_tokens'}


class PressureConfigTests(unittest.TestCase):
    def test_hop_types_expand_into_levels(self):
        config = dict(hop_types=['relay', 'budgeted_summary'], budget_levels=[1.0, 0.5])
        self.assertEqual(pressures(config), [('relay', None), ('budgeted_summary', 1.0), ('budgeted_summary', 0.5)])
        self.assertEqual(pressures({}), [('relay', None)])

    def test_invalid_pressure_configs_are_rejected(self):
        for bad in [dict(hop_types=['budgeted_summary']), dict(budget_levels=[0.5]),
                    dict(hop_types=['budgeted_summary'], budget_levels=[1.5]),
                    dict(hop_types=['budgeted_summary'], budget_levels=[0.5, 0.5]),
                    dict(hop_types=['shout'])]:
            with self.assertRaises(ValueError):
                check(bad)

    def test_legacy_rows_get_a_hop_type(self):
        self.assertEqual(hop_type({'hops': 0}), 'none')
        self.assertEqual(hop_type({'hops': 3}), 'relay')


class TokenCounterTests(unittest.TestCase):
    def test_counts_text_net_of_message_overhead_and_caches(self):
        provider = Usage()
        counter = TokenCounter(provider)
        self.assertEqual(counter.count('m', 'abcdef'), 5)  # (6+3) - (1+3)
        self.assertEqual(counter.count('m', 'abcdef'), 5)
        self.assertEqual(provider.calls, 2)  # baseline plus one measurement; second count is cached
        self.assertEqual(len(counter.calls), 2)


class BudgetedChainTests(unittest.TestCase):
    def test_budget_is_stated_and_compliance_measured_every_hop(self):
        config = dict(BASE, hops=[2], hop_types=['budgeted_summary'], budget_levels=[0.5])
        row = run_chain(TASK, 'm', 'json', 2, 0, config, Echo(), 'full', ('budgeted_summary', 0.5))
        self.assertEqual(row['budget_tokens'], round(0.5 * row['source_tokens']))
        for event in row['transfers']:
            self.assertIn(f"within {row['budget_tokens']} tokens", event['messages'][0]['content'])
            # Echo copies the full source, so it overshoots a half budget by about 2x.
            self.assertFalse(event['budget_compliant'])
            self.assertAlmostEqual(event['overshoot_ratio'], 2, delta=0.01)

    def test_run_skips_budget_for_hop_zero_and_summarizes_compliance(self):
        config = dict(BASE, hops=[0, 1], hop_types=['relay', 'budgeted_summary'], budget_levels=[1.0, 0.5])
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'run'
            self.assertEqual(run([TASK], config, Echo(), out), 4)  # hop 0 once, hop 1 x 3 pressures
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertIn('budget', manifest['prompts'])
            self.assertEqual(len(json.loads((out / 'source-tokens.json').read_text())), 1)
            rows = [json.loads(l) for l in (out / 'results.jsonl').read_text().splitlines()]
            groups = {(g['hop_type'], g['budget_level'], g['hops']): g for g in summarize(rows)['groups']}
            self.assertEqual(set(groups), {('none', None, 0), ('relay', None, 1),
                                           ('budgeted_summary', 1.0, 1), ('budgeted_summary', 0.5, 1)})
            self.assertEqual(groups[('budgeted_summary', 1.0, 1)]['budget_compliance_rate'], 1)
            self.assertEqual(groups[('budgeted_summary', 0.5, 1)]['budget_compliance_rate'], 0)
            self.assertNotIn('budget_compliance_rate', groups[('relay', None, 1)])

    def test_resume_distinguishes_hop_pressures(self):
        config = dict(BASE, hops=[1], hop_types=['relay', 'budgeted_summary'], budget_levels=[0.5])

        class NoCalls:
            def complete(self, *args): raise AssertionError('Resume repeated a completed chain')
        with tempfile.TemporaryDirectory() as root:
            run([TASK], config, Echo(), Path(root) / 'first')
            self.assertEqual(run([TASK], dict(config, resume_from=str(Path(root) / 'first')), NoCalls(),
                                 Path(root) / 'second'), 2)

    def test_cli_counts_budget_chains_and_measurement_calls(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'c.json'
            path.write_text(json.dumps(dict(BASE, provider='bedrock', models=['m'], tasks='corpora/v2/tasks',
                                            hops=[0, 1, 3], hop_types=['relay', 'budgeted_summary'],
                                            budget_levels=[0.5, 0.25])))
            result = subprocess.run([sys.executable, '-m', 'handoffbench.cli', '--config', str(path),
                                     '--output', str(Path(root) / 'o'), '--dry-run'], capture_output=True, text=True)
            counts = json.loads(result.stdout)
            self.assertEqual(counts['chains'], 20 * (1 + 2 * 3))
            self.assertEqual(counts['maximum_api_calls'], 20 * (1 + 3 * (2 + 4)))
            self.assertEqual(counts['maximum_token_count_calls'], 20 * 2 * (2 + 4) + 1)


if __name__ == '__main__':
    unittest.main()


class WorkAndInjectionTests(unittest.TestCase):
    def test_work_steps_rotate_fields_and_record_gold_deltas(self):
        task = json.loads(next(Path('corpora/v2/tasks').glob('HB117*.json')).read_text())
        config = dict(BASE, hops=[6], hop_types=['work_then_handoff'])
        row = run_chain(task, 'm', 'json', 6, 0, config, Echo(), 'full', ('work_then_handoff', None))
        fields = list(task['verifier']['expected'])
        self.assertEqual([e['work_field'] for e in row['transfers']], (fields * 2)[:6])
        for event in row['transfers']:
            self.assertIn(f'"{event["work_field"]}"', event['messages'][0]['content'])
            self.assertEqual(event['gold_delta'], {event['work_field']: task['verifier']['expected'][event['work_field']]})

    def test_injected_notes_are_appended_and_identical_across_models_and_formats(self):
        config = dict(BASE, hops=[2], hop_types=['distractor_injection'])
        a = run_chain(TASK, 'm1', 'json', 2, 0, config, Echo(), 'full', ('distractor_injection', None))
        b = run_chain(TASK, 'm2', 'prose', 2, 0, config, Echo(), 'full', ('distractor_injection', None))
        for x, y in zip(a['transfers'], b['transfers']):
            self.assertEqual(len(x['injected_notes']), 20)
            self.assertEqual(x['injected_notes'], y['injected_notes'])
            self.assertTrue(x['messages'][1]['content'].endswith(x['injected_notes'][-1]))
        self.assertNotEqual(a['transfers'][0]['injected_notes'], a['transfers'][1]['injected_notes'])

    def test_injection_never_mentions_reserved_terms(self):
        from handoffbench.budget import Injector
        from handoffbench.generate import reserved_pattern
        import yaml
        injector = Injector()
        for path in sorted(Path('corpora/v2/tasks').glob('*.json')):
            task = json.loads(path.read_text())
            scenario = yaml.safe_load(Path(f"corpora/v2/scenarios/{task['state']['task_id']}.yaml").read_text())
            pattern = reserved_pattern(scenario['reserved_terms'] + list(task['verifier']['expected']))
            for note in injector.messages(task, 1, 0):
                self.assertIsNone(pattern.search(note), (task['state']['task_id'], note))

    def test_injection_requires_v2_tasks(self):
        v1 = json.loads(next(Path('tasks').glob('*.json')).read_text())
        from handoffbench.budget import Injector
        with self.assertRaises(ValueError):
            Injector().messages(v1, 1, 0)

    def test_run_records_new_hop_types_in_manifest(self):
        config = dict(BASE, hops=[1], hop_types=['relay', 'work_then_handoff', 'distractor_injection'])
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'run'
            self.assertEqual(run([TASK], config, Echo(), out), 3)
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertIn('work', manifest['prompts'])
            self.assertEqual(manifest['injection']['units_per_hop'], 20)
            rows = [json.loads(l) for l in (out / 'results.jsonl').read_text().splitlines()]
            self.assertEqual({r['hop_type'] for r in rows}, {'relay', 'work_then_handoff', 'distractor_injection'})
            self.assertEqual({g['hop_type'] for g in summarize(rows)['groups']},
                             {'relay', 'work_then_handoff', 'distractor_injection'})

import copy
import json
import tempfile
import unittest
from pathlib import Path
import yaml
from handoffbench.core import TYPES, validate
from handoffbench.conditions import condition_state
from handoffbench.generate import (build, generate, check_field_value, reserved_pattern,
                                   DISTRACTOR_BASE, FAILURE_MODES)
from handoffbench.providers import Echo
from handoffbench.runner import run
from handoffbench.summarize import summarize

ROOT = Path('corpora/v2')
TASKS = [json.loads(p.read_text()) for p in sorted((ROOT / 'tasks').glob('*.json'))]
SCENARIOS = {yaml.safe_load(p.read_text())['id']: yaml.safe_load(p.read_text())
             for p in sorted((ROOT / 'scenarios').glob('*.yaml'))}
BANK = yaml.safe_load((ROOT / 'distractors.yaml').read_text())


def distractor(unit):
    return int(unit['id'][-3:]) >= DISTRACTOR_BASE


class CommittedCorpusTests(unittest.TestCase):
    def test_committed_corpus_matches_a_fresh_generation(self):
        files, manifest, probes = generate(ROOT / 'scenarios', ROOT / 'distractors.yaml')
        self.assertEqual(sorted(files), sorted(p.name for p in (ROOT / 'tasks').glob('*.json')))
        for name, text in files.items():
            self.assertEqual((ROOT / 'tasks' / name).read_text(), text, name)
        self.assertEqual((ROOT / 'manifest.json').read_text(), manifest)
        self.assertEqual((ROOT / 'probes.json').read_text(), probes)

    def test_corpus_size_and_isolation_from_v1(self):
        self.assertGreaterEqual(len(TASKS), 20)
        v1_ids = {json.loads(p.read_text())['state']['task_id'] for p in Path('tasks').glob('*.json')}
        ids = [t['state']['task_id'] for t in TASKS]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertFalse(v1_ids & set(ids))
        self.assertTrue(all(t['corpus_version'] == '2.0' for t in TASKS))


class TaskRuleTests(unittest.TestCase):
    def test_every_task_meets_the_v2_rules(self):
        for task in TASKS:
            with self.subTest(task=task['state']['task_id']):
                units = validate(task['state'])['units']
                self.assertTrue(30 <= len(units) <= 150)
                self.assertEqual({u['type'] for u in units}, set(TYPES))
                self.assertEqual(units[0]['type'], 'objective')
                contract = units[0]['value']['fields']
                verifier = task['verifier']
                self.assertEqual(list(contract), list(verifier['expected']))
                self.assertTrue(4 <= len(contract) <= 8)
                self.assertGreaterEqual(len(verifier['constraints']), 2)
                self.assertEqual(verifier['comparison'], 'json-number-v1')
                for name, field in contract.items():
                    self.assertTrue(field['definition'])
                    self.assertTrue(check_field_value(field['type'], verifier['expected'][name], field.get('allowed')))
                self.assertTrue(2 <= len(task['failure_modes']) <= 3)
                self.assertTrue(set(task['failure_modes']) <= set(FAILURE_MODES))
                core_edges = [r for u in units if not distractor(u) for r in u['refs']]
                self.assertGreaterEqual(len(core_edges), 2)
                self.assertFalse(distractor({'id': task['ablation']['critical_unit']}))
                self.assertEqual(len(condition_state(task, 'critical_ablated')['units']), len(units) - 1)

    def test_distractors_stay_clear_of_answers(self):
        for task in TASKS:
            sid = task['state']['task_id']
            scenario = SCENARIOS[sid]
            fields = list(scenario['fields'])
            pattern = reserved_pattern(scenario['reserved_terms'] + fields + [f.replace('_', ' ') for f in fields])
            noise = [u for u in task['state']['units'] if distractor(u)]
            noise_ids = {u['id'] for u in noise}
            with self.subTest(task=sid):
                self.assertTrue(noise)
                contents = [u['content'] for u in task['state']['units']]
                self.assertEqual(len(set(contents)), len(contents))
                for unit in noise:
                    self.assertIsNone(pattern.search(unit['content'] + ' ' + json.dumps(unit['value'])), unit['content'])
                    self.assertTrue(set(unit['refs']) <= noise_ids)

    def test_generation_is_deterministic(self):
        scenario = SCENARIOS['HB117']
        self.assertEqual(build(copy.deepcopy(scenario), BANK), build(copy.deepcopy(scenario), BANK))


class ScenarioValidationTests(unittest.TestCase):
    def rejects(self, change):
        scenario = copy.deepcopy(SCENARIOS['HB101'])
        change(scenario)
        with self.assertRaises(ValueError):
            build(scenario, BANK)

    def test_rejects_contract_and_structure_violations(self):
        self.rejects(lambda s: s['fields']['deploy'].update(expected='yes'))
        self.rejects(lambda s: s['fields']['region'].update(expected='mars-1'))
        self.rejects(lambda s: [f.pop('constraint', None) for f in s['fields'].values()])
        self.rejects(lambda s: s['units'][0].update(refs=['missing']))
        self.rejects(lambda s: s.update(size=20))
        self.rejects(lambda s: s.update(failure_modes=['buried-constraint']))
        self.rejects(lambda s: s.update(critical='missing'))
        self.rejects(lambda s: s['fields']['deploy'].pop('definition'))

    def test_array_fields_must_be_sorted_and_unique(self):
        self.assertTrue(check_field_value('array<string>', ['a', 'b']))
        self.assertFalse(check_field_value('array<string>', ['b', 'a']))
        self.assertFalse(check_field_value('array<string>', ['a', 'a']))
        self.assertFalse(check_field_value('integer', True))


class CorpusPoolingTests(unittest.TestCase):
    def test_runs_and_summaries_refuse_mixed_corpora(self):
        v1 = json.loads(next(Path('tasks').glob('*.json')).read_text())
        config = dict(provider='echo', models=['m'], formats=['json'], hops=[0], repeats=1,
                      order_seed=1, max_tokens=64, input_protocol='id-free-v3')
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                run([v1, TASKS[0]], config, Echo(), Path(root) / 'mixed')
            run([TASKS[0]], config, Echo(), Path(root) / 'v2')
            rows = [json.loads(l) for l in (Path(root) / 'v2' / 'results.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['corpus_version'], '2.0')
            self.assertEqual(summarize(rows)['corpus_version'], '2.0')
            legacy = dict(rows[0], corpus_version='1.0')
            with self.assertRaises(ValueError):
                summarize(rows + [legacy])


if __name__ == '__main__':
    unittest.main()

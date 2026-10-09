import copy
import json
import unittest
from pathlib import Path
import yaml
from handoffbench.generate import build, DISTRACTOR_BASE
from handoffbench.probes import MODALITY, PROBE_SET_VERSION, score

ROOT = Path('corpora/v2')
PROBE_SET = json.loads((ROOT / 'probes.json').read_text())
TASKS = {json.loads(p.read_text())['state']['task_id']: json.loads(p.read_text())
         for p in sorted((ROOT / 'tasks').glob('*.json'))}
TASK_TEXT = {p.name: p.read_text() for p in (ROOT / 'tasks').glob('*.json')}
SCENARIO = yaml.safe_load((ROOT / 'scenarios' / 'HB101.yaml').read_text())
BANK = yaml.safe_load((ROOT / 'distractors.yaml').read_text())


class ProbeSetTests(unittest.TestCase):
    def test_every_core_unit_has_one_to_three_probes(self):
        self.assertEqual(PROBE_SET['probe_set_version'], PROBE_SET_VERSION)
        self.assertEqual(set(PROBE_SET['tasks']), set(TASKS))
        ids = [p['id'] for probes in PROBE_SET['tasks'].values() for p in probes]
        self.assertEqual(len(ids), len(set(ids)))
        for sid, probes in PROBE_SET['tasks'].items():
            with self.subTest(task=sid):
                units = {u['id']: u for u in TASKS[sid]['state']['units']}
                core = {i for i, u in units.items()
                        if int(i[-3:]) < DISTRACTOR_BASE and u['type'] not in ('objective', 'acceptance_criterion')}
                counts = {i: sum(p['unit'] == i for p in probes) for i in core}
                self.assertTrue(all(1 <= c <= 3 for c in counts.values()), counts)
                self.assertTrue({p['unit'] for p in probes} <= core)
                for p in probes:
                    if p['kind'] == 'modality':
                        self.assertEqual(p['answer'], MODALITY[units[p['unit']]['type']])
                    if p['answer_type'] == 'choice':
                        self.assertIn(p['answer'], p['options'])
                    self.assertEqual(score(p, str(p['answer'])), 'correct')

    def test_probes_never_reach_model_visible_text(self):
        for name, text in TASK_TEXT.items():
            self.assertNotIn('"probes"', text)
            sid = name[:5]
            for p in PROBE_SET['tasks'][sid]:
                self.assertFalse(p['question'] in text, p['id'])


class ProbeValidationTests(unittest.TestCase):
    def rejects(self, change):
        scenario = copy.deepcopy(SCENARIO)
        change(scenario['probes'])
        with self.assertRaises(ValueError):
            build(scenario, BANK)

    def test_rejects_bad_probes(self):
        self.rejects(lambda p: p.pop('merchants'))
        self.rejects(lambda p: p['merchants'].extend(copy.deepcopy(p['residency']) * 2))
        self.rejects(lambda p: p.update(nonexistent=p['merchants']))
        self.rejects(lambda p: p['runbook'].append({'kind': 'modality', 'question': 'What is the status of the runbook?'}))
        self.rejects(lambda p: p['volume'][1].update(answer='fact'))
        self.rejects(lambda p: p['gateway'][0].update(answer=3.5))
        self.rejects(lambda p: p['merchants'][0].update(answer=False))
        self.rejects(lambda p: p['merchants'][0].update(answer='maybe'))
        self.rejects(lambda p: p['merchants'][0].update(kind='guess'))
        self.rejects(lambda p: p['merchants'][0].update(options=['no', 'unknown']))
        # A question may not reveal any probe's free-form key.
        self.rejects(lambda p: p['merchants'][0].update(question='Is ledgerd governed by DPA-2291?'))


class ScoreTests(unittest.TestCase):
    def test_exact_match_after_normalization(self):
        number = {'answer': 2.5}
        self.assertEqual(score(number, '2.5 seconds'), 'correct')
        self.assertEqual(score(number, '2500'), 'wrong')
        self.assertEqual(score({'answer': 52428800}, '52,428,800'), 'correct')
        self.assertEqual(score({'answer': 3}, 'three'), 'correct')
        text = {'answer': 'DPA-2291', 'accept': ['agreement DPA-2291']}
        self.assertEqual(score(text, ' dpa-2291. '), 'correct')
        self.assertEqual(score(text, 'Agreement DPA-2291'), 'correct')
        self.assertEqual(score(text, 'DPA-2290'), 'wrong')
        choice = {'answer': 'yes', 'options': ['no', 'yes']}
        self.assertEqual(score(choice, 'Yes'), 'correct')
        self.assertEqual(score(choice, 'yes, probably'), 'wrong')
        for abstain in ('unknown', 'Unknown.', '', None):
            self.assertEqual(score(choice, abstain), 'unknown')


if __name__ == '__main__':
    unittest.main()

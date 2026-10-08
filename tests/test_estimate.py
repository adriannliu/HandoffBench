import json
import tempfile
import unittest
from pathlib import Path
from handoffbench.estimate import estimate, lookup, measure
from handoffbench.providers import Echo
from handoffbench.runner import run

TASKS = [json.loads(p.read_text()) for p in sorted(Path('corpora/v2/tasks').glob('*.json'))[:2]]
PRICES = {'m': {'input_per_million': 1.0, 'output_per_million': 2.0}}


class Usage(Echo):
    """Echo that reports fixed usage so estimates have something to measure."""
    def complete(self, model, messages, max_tokens):
        return dict(super().complete(model, messages, max_tokens),
                    usage={'prompt_tokens': 100, 'completion_tokens': 10})


class EstimateTests(unittest.TestCase):
    def test_lookup_interpolates_hops_and_shares_hop_zero_across_formats(self):
        means = {('m', 'relay', None, 'prose', 1): (200.0, 20.0), ('m', 'none', None, 'structured', 0): (100.0, 10.0)}
        self.assertEqual(lookup(means, ('m', 'relay', None, 'prose', 3)), ((400.0, 40.0), 'scaled from hop 1'))
        self.assertEqual(lookup(means, ('m', 'none', None, 'prose', 0))[0], (100.0, 10.0))
        self.assertEqual(lookup(means, ('m', 'work_then_handoff', None, 'prose', 1)), (None, 'missing'))

    def test_estimate_from_a_measured_run(self):
        config = dict(provider='echo', models=['m'], formats=['json'], hops=[0, 1], repeats=1, order_seed=1,
                      max_tokens=64, input_protocol='id-free-v3')
        with tempfile.TemporaryDirectory() as root:
            run(TASKS, config, Usage(), Path(root) / 'pilot')
            means, size = measure([Path(root) / 'pilot'])
            self.assertEqual(means[('m', 'relay', None, 'structured', 1)], (200.0, 20.0))
            result = estimate(dict(config, repeats=3), TASKS, means, size, PRICES)
        model = result['models']['m']
        self.assertEqual(model['chains'], 2 * 2 * 3)
        self.assertAlmostEqual(model['input_tokens'], 3 * 2 * (100 + 200))
        self.assertAlmostEqual(model['cost_usd'], (model['input_tokens'] + 2 * model['output_tokens']) / 1e6)
        self.assertEqual(result['missing'], [])

    def test_v1_runs_are_rejected(self):
        v1 = [json.loads(next(Path('tasks').glob('*.json')).read_text())]
        config = dict(provider='echo', models=['m'], formats=['json'], hops=[0], repeats=1, order_seed=1, max_tokens=64)
        with tempfile.TemporaryDirectory() as root:
            run(v1, config, Usage(), Path(root) / 'pilot')
            with self.assertRaises(ValueError):
                measure([Path(root) / 'pilot'])


if __name__ == '__main__':
    unittest.main()

import csv
import json
import tempfile
import unittest
from pathlib import Path
from handoffbench.blind_review import KEY_FILE, agreement, export, relabel, score
from handoffbench.reader import handoff_items, read_literal

PROBES = json.loads(Path('corpora/v2/probes.json').read_text())['tasks']


def fake_run(root):
    run = Path(root) / 'run'
    run.mkdir()
    rows = []
    for model in ('m1', 'm2'):
        for fmt in ('json', 'prose'):
            rows.append(dict(task_id='HB101', model=model, format=fmt, hops=3, repeat=0, hop_type='relay',
                             budget_level=None, context_condition='full', corpus_version='2.0',
                             transfers=[{'hop': h, 'response': {'text': f'{model} {fmt} hop {h}: DPA-2291, 5 percent'}}
                                        for h in (1, 2, 3, 4, 5)]))
    (run / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return run


def fill(packet, label):
    path = Path(packet) / 'labels.csv'
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['label'] = label(row)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BlindReviewTests(unittest.TestCase):
    def test_binary_agreement_counts_negative_labels(self):
        pairs = [('retained', 'retained'), ('absent', 'absent'),
                 ('retained', 'absent'), ('absent', 'retained')]
        result = agreement(pairs)
        self.assertEqual(result['pairs'], 4)
        self.assertEqual(result['raw_agreement'], 0.5)
        self.assertEqual(result['kappa_retained'], 0.0)

    def test_export_is_blind_and_scores_against_readers_and_relabels(self):
        with tempfile.TemporaryDirectory() as root:
            run = fake_run(root)
            packet = Path(root) / 'packet'
            self.assertEqual(export([run], packet, cases=12, probes_per_case=5, seed=3), (12, 60))
            visible = (packet / 'labels.csv').read_text() + ''.join(p.read_text() for p in (packet / 'cases').glob('*.txt'))
            names = [p.stem for p in (packet / 'cases').glob('*.txt')]
            self.assertEqual(len(names), 12)
            self.assertTrue(all(n.startswith('C') and n[1:].isdigit() for n in names))
            self.assertNotIn('evaluator', visible)
            hidden = json.loads((packet / KEY_FILE).read_text())
            self.assertEqual({c['hop'] for c in hidden['cases'].values()}, {1, 3, 5})
            self.assertEqual(len({(c['model'], c['format'], c['hop']) for c in hidden['cases'].values()}), 12)
            for case in hidden['cases'].values():
                kinds = {p['kind'] for p in PROBES['HB101'] if p['id'] in case['probe_ids']}
                self.assertEqual(kinds, {'value', 'modality', 'provenance'})
            # The literal reader stands in for a model reader.
            readings = Path(root) / 'readings.jsonl'
            readings.write_text(''.join(json.dumps(read_literal(i, PROBES['HB101'])) + '\n' for i in handoff_items(run)))
            fill(packet, lambda row: 'retained' if 'DPA-2291' in row['answer_key'] else 'absent')
            result = score(packet, readings)
            self.assertEqual(result['unlabeled'], 0)
            literal = result['readers']['literal-key-v1']
            self.assertGreater(literal['pairs'], 0)
            self.assertLessEqual(literal['raw_agreement'], 1)
            second = Path(root) / 'relabel'
            self.assertEqual(relabel(packet, second, 0.25, seed=3)[0], 3)
            fill(second, lambda row: 'retained' if 'DPA-2291' in row['answer_key'] else 'absent')
            agreement = score(packet, readings, second)['self_agreement']
            self.assertEqual((agreement['pairs'], agreement['raw_agreement']), (15, 1.0))

    def test_rejects_unknown_labels(self):
        with tempfile.TemporaryDirectory() as root:
            packet = Path(root) / 'packet'
            export([fake_run(root)], packet, cases=2, probes_per_case=2, seed=1)
            fill(packet, lambda row: 'maybe')
            with self.assertRaises(ValueError):
                score(packet, Path(root) / 'none')


if __name__ == '__main__':
    unittest.main()

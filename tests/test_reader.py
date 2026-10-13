import json
import unittest
from pathlib import Path
from handoffbench.reader import gold_items, grade, prompt, read_literal, read_one, summarize

PROBES = json.loads(Path('corpora/v2/probes.json').read_text())['tasks']
TASKS = [json.loads(p.read_text()) for p in sorted(Path('corpora/v2/tasks').glob('*.json'))]


class KeyReader:
    """Fake reader that answers every probe with its key, or 'unknown' when the handoff is empty."""
    def __init__(self, probes):
        self.probes = probes

    def complete(self, model, messages, max_tokens):
        empty = '(The handoff is empty.)' in messages[1]['content']
        answers = {f'Q{n}': 'unknown' if empty else p['answer'] for n, p in enumerate(self.probes, 1)}
        return {'text': '```json\n' + json.dumps(answers) + '\n```', 'finish_reason': 'end_turn', 'usage': None}


class ReaderTests(unittest.TestCase):
    def test_prompt_lists_every_probe_without_its_key(self):
        probes = PROBES['HB101']
        messages = prompt('some handoff', probes)
        user = messages[1]['content']
        self.assertIn('Q%d ' % len(probes), user)
        self.assertNotIn('Q%d ' % (len(probes) + 1), user)
        self.assertNotIn('DPA-2291', user.split('Questions:')[1])
        self.assertIn('[choice: no | yes]', user)
        self.assertIn('[number]', user)

    def test_gold_source_is_the_hop0_payload(self):
        item = next(gold_items(TASKS[:1]))
        self.assertEqual(item['source'], 'gold')
        self.assertIn('"units"', item['text'])
        self.assertNotIn('HB101.U', item['text'])

    def test_grading_and_reading(self):
        probes = PROBES['HB101']
        how, grades, counts = grade(probes, '{"Q1": "us-east-1", "Q2": true}')
        self.assertEqual(how, 'strict')
        self.assertEqual(counts['probes'], len(probes))
        self.assertEqual(counts['missing'], len(probes) - 2)
        self.assertEqual(grades[probes[0]['id']]['grade'], 'correct')
        row = read_one(KeyReader(probes), 'fake', {'source': 'gold', 'task_id': 'HB101', 'text': 'x'}, probes, 0)
        self.assertEqual((row['status'], row['parse'], row['correct']), ('ok', 'fenced_json', len(probes)))
        empty = read_one(KeyReader(probes), 'fake', {'source': 'empty', 'task_id': 'HB101', 'text': ''}, probes, 0)
        self.assertEqual(empty['unknown'], len(probes))
        failed = dict(row, status='provider_error')
        summary = summarize([failed, row, empty])
        self.assertNotIn('fake / gold / failed_readings', summary)
        self.assertEqual(summary['fake / gold / all']['accuracy'], 1.0)
        self.assertEqual(summary['fake / empty / all']['accuracy'], 0.0)


    def test_lenient_parsing_and_echoed_labels(self):
        probes = PROBES['HB101']
        how, grades, _ = grade(probes, '{\n  "Q1": us-east-1,\n  "Q2": [choice: decision],\n  "Q3": [short answer]: nope\n}')
        self.assertEqual(how, 'answer_lines')
        self.assertEqual([grades[p['id']]['answer'] for p in probes[:3]], ['us-east-1', 'decision', 'nope'])
        _, grades, counts = grade(probes, '{\n,Q1: "us-east-1"\n,Q2: "no"\n}')
        self.assertEqual((grades[probes[1]['id']]['answer'], counts['missing']), ('no', len(probes) - 2))
        modality = next(p for p in probes if p['kind'] == 'modality' and p['answer'] == 'preference')
        self.assertEqual(modality['accept'], ['preference'])
        rule = next(p for p in probes if p['kind'] == 'modality' and p['answer'] == 'binding requirement')
        self.assertIn('hard_constraint', rule['accept'])


    def test_literal_reader_checks_free_form_keys_only(self):
        probes = PROBES['HB101']
        gold = read_literal(next(gold_items(TASKS[:1])), probes)
        free = [p for p in probes if p['answer_type'] != 'choice']
        self.assertEqual((gold['probes'], gold['correct']), (len(free), len(free)))
        partial = read_literal({'source': 'handoff', 'task_id': 'HB101', 'text': 'Use DPA-2291 and a 5 percent cap.'}, probes)
        retained = {p['question'] for p in free if partial['grades'][p['id']]['grade'] == 'correct'}
        self.assertIn('Which signed agreement governs where EU merchant ledger records may be processed?', retained)
        self.assertLess(partial['correct'], len(free))


if __name__ == '__main__':
    unittest.main()

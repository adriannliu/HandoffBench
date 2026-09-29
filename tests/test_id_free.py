import json
import unittest
from pathlib import Path
from handoffbench.formats import FORMATS, STRUCTURED_FORMATS, public_state, initial_payload, encode_public, decode_public, prose_diagnostics
from handoffbench.runner import run_chain
from handoffbench.providers import Echo
from handoffbench.summarize import summarize
from handoffbench.semantic import source_spans, parse_claims

class IDFreeTests(unittest.TestCase):
    def test_same_source_all_formats_preserves_values_and_edges(self):
        for p in Path('tasks').glob('*.json'):
            task=json.loads(p.read_text());state=task['state']
            source=public_state(state)
            originals={u['id']:u for u in state['units']}
            self.assertEqual(len(source['units']),len(state['units']))
            for old,new in zip(state['units'],source['units']):
                self.assertEqual(new['value'],old['value'])
                self.assertNotIn('id',new)
                self.assertEqual([r['content'] for r in new['references']],[originals[i]['content'] for i in old['refs']])
            payloads=[initial_payload(state,f,'id-free-v3') for f in FORMATS]
            self.assertEqual(len(set(payloads)),1)
            self.assertNotIn(state['task_id'],payloads[0])
            for fmt in STRUCTURED_FORMATS:
                self.assertEqual(decode_public(encode_public(source,fmt),fmt),source)

    def test_native_parse_success_does_not_become_id_retention(self):
        task=json.loads(Path('tasks/HB008-dependency-loss.json').read_text())
        c=dict(formats=['json'],input_protocol='id-free-v3',provider='echo',max_tokens=1024)
        row=run_chain(task,'m','json',1,0,c,Echo())
        self.assertTrue(row['transfers'][0]['public_parse_valid'])
        self.assertNotIn('from_gold',row['transfers'][0])
        g=summarize([row])['groups'][0]
        self.assertFalse(g['deterministic_score_applicable'])
        self.assertIsNone(g['semantic_retention'])
        self.assertEqual(g['final_state_parse_failures'],0)

    def test_prose_headings_and_bullets_allowed_only_under_new_protocol(self):
        text='# Migration\n- Verify backup before migration. Path: reports/final-v2.csv.'
        self.assertTrue(prose_diagnostics(text,'id-free-v3')['surface_compliant'])
        self.assertFalse(prose_diagnostics(text,'common-source-v2')['surface_compliant'])
        self.assertFalse(prose_diagnostics('{"units":[]}','id-free-v3')['surface_compliant'])
        self.assertTrue(prose_diagnostics('Return these fields, for example:\n```json\n{"ok":false}\n```','id-free-v3')['surface_compliant'])
        self.assertFalse(prose_diagnostics('```json\n{"units":[]}\n```','id-free-v3')['surface_compliant'])

    def test_spans_are_lossless_and_resolved_by_harness(self):
        source='Quotes: “hello”, backslash \\ and newline\n'+('🚀 multi-byte text. '*80)
        spans=source_spans(source)
        self.assertGreater(len(spans),1)
        self.assertEqual(''.join(s['text'] for s in spans),source)
        for s in spans:self.assertEqual(source[s['start']:s['end']],s['text'])
        raw={'claims':[dict(id='c1',type='fact',statement='Text contains a quotation.',span_ids=[spans[0]['id'],spans[1]['id']])]}
        parsed=parse_claims(json.dumps(raw),source)
        self.assertEqual(parsed['claims'][0]['evidence'],spans[:2])
        raw['claims'][0]['span_ids']=['s9999']
        with self.assertRaises(ValueError):parse_claims(json.dumps(raw),source)

    def test_mixed_protocol_aggregation_is_rejected(self):
        rows=[dict(model='m',format='json',hops=1,input_protocol=p) for p in ('common-source-v2','id-free-v3')]
        with self.assertRaises(ValueError):summarize(rows)

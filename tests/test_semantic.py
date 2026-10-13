import json
import unittest
from pathlib import Path
from handoffbench.semantic import parse_claims, alignment_score, evaluate

CORPUS=json.loads(Path('calibration/semantic-fixtures.json').read_text())

class SemanticTests(unittest.TestCase):
    def test_span_ids_must_exist_in_source(self):
        claims={'claims':[{'id':'c1','type':'fact','statement':'Invented','span_ids':['s9999']}]}
        with self.assertRaises(ValueError): parse_claims(json.dumps(claims),'The actual handoff.')

    def test_absent_units_and_unassessed_claims_remain_distinct(self):
        gold=CORPUS['cases'][0]['gold']
        claims={'claims':[{'id':'c1','type':'fact','statement':'Something else','evidence':'Something else'}]}
        alignment={'units':[dict(id=u['id'],meaning='absent',observed_type=None,refs_preserved=None,claim_ids=[]) for u in gold['units']], 'hallucinated_claim_ids':[],'unassessed_claim_ids':['c1']}
        _,m=alignment_score(json.dumps(alignment),gold,claims)
        self.assertEqual(m['drop_rate'],1)
        self.assertEqual(m['unassessed_claim_rate'],1)
        self.assertEqual(m['hallucination_rate'],0)
        alignment['hallucinated_claim_ids']=['c1']
        with self.assertRaises(ValueError): alignment_score(json.dumps(alignment),gold,claims)

    def test_gold_never_reaches_extractor_and_scores_require_evidence(self):
        source='The timeout is 1250 milliseconds.'
        gold=CORPUS['cases'][5]['gold']
        claims={'claims':[{'id':'c1','type':'fact','statement':source,'span_ids':['s0001']}]}
        alignment={'units':[dict(id='HB901.U001',meaning='equivalent',observed_type='fact',refs_preserved=True,claim_ids=['c1'])],'hallucinated_claim_ids':[],'unassessed_claim_ids':[]}
        class Provider:
            def __init__(self):self.requests=[]
            def complete(self,model,messages,max_tokens):
                self.requests.append(messages)
                answer=claims if len(self.requests)==1 else dict(units=alignment['units'], claim_assessments=[{'id':'c1','disposition':'aligned'}])
                return {'text':json.dumps(answer),'usage':None}
        p=Provider();result=evaluate(source,gold,p,'evaluator')
        self.assertEqual(json.loads(p.requests[0][-1]['content'])['source_spans'],[{'id':'s0001','text':source}])
        self.assertNotIn('HB901',json.dumps(p.requests[0]))
        self.assertIn('reference_units',p.requests[1][-1]['content'])
        self.assertEqual(result['score']['semantic_retention'],1)
        alignment['units'][0]['claim_ids']=[]
        with self.assertRaises(ValueError): alignment_score(json.dumps(alignment),gold,claims)

    def test_extraction_failure_is_not_zero_retention(self):
        class Bad:
            def complete(self,*args):return {'text':'not JSON'}
        result=evaluate('test',CORPUS['cases'][0]['gold'],Bad(),'evaluator')
        self.assertNotIn('score',result)
        self.assertEqual(result['error_kind'],'invalid_evaluator_output')
        self.assertNotIn('alignment',result)

    def test_type_drift_is_not_value_mutation(self):
        case=CORPUS['cases'][3]
        claims={'claims':[{'id':'c1','type':'fact','statement':case['text'],'evidence':case['text']}]}
        a={'units':[dict(id='HB901.U001',meaning='equivalent',observed_type='fact',refs_preserved=True,claim_ids=['c1'])],'hallucinated_claim_ids':[],'unassessed_claim_ids':[]}
        _,m=alignment_score(json.dumps(a),case['gold'],claims)
        self.assertEqual(m['type_change_rate'],1)
        self.assertEqual(m['mutation_rate'],0)
        self.assertEqual(m['semantic_retention'],0)


class LoadObjectTests(unittest.TestCase):
    def test_only_stray_closing_brackets_are_tolerated(self):
        from handoffbench.semantic import load_object
        self.assertEqual(load_object('{"claims": []}}'), {'claims': []})
        self.assertEqual(load_object('{"claims": []}\n]}'), {'claims': []})
        self.assertEqual(load_object('```json\n{"claims": []}\n```'), {'claims': []})
        for bad in ('Here: ```json\n{"claims": []}\n```', '{"claims": []} extra', '{"claims": []}{"claims": []}', '{"claims": ['):
            with self.assertRaises(ValueError):
                load_object(bad)

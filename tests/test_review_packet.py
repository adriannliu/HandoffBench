import unittest
from handoffbench.review_packet import score_review

class ReviewTests(unittest.TestCase):
    def test_unreviewed_cases_cannot_produce_validation(self):
        with self.assertRaisesRegex(ValueError,'No independently'):
            score_review({'cases':[{'id':'case','review':{'independent_human':False}}]})

    def test_omissions_and_false_matches_from_explicit_annotations(self):
        labels=dict(retained=[],dropped=['HB902.U001'],mutated=[],type_changed=[],refs_changed=[],uncertain=[],hallucinated_count=1)
        case=dict(id='test',reference_claims=[{'id':'a1'},{'id':'a2'}],
            extracted_claims=[{'id':'c1'},{'id':'c2'}],extraction_succeeded=True,
            aligned_claim_ids=['c1','c2'],gold_state={'units':[{'id':'HB902.U001'}]},evaluator_score=None,
            review=dict(reviewer='TEST FIXTURE ONLY',independent_human=True,reference_claims_verified=True,
                matches={'c1':['a1']},unsupported_claim_ids=['c2'],unassessed_claim_ids=[],gold_unit_labels=labels))
        result=score_review({'cases':[case]})['reviewed_cases'][0]
        self.assertEqual(result['extraction_recall'],.5)
        self.assertEqual(result['omitted_atom_ids'],['a2'])
        self.assertEqual(result['unsupported_extraction_rate'],.5)
        self.assertEqual(result['false_aligned_claim_ids'],['c2'])

"""Prevent the original HB008 mismatch between the public task and hidden verifier."""
import json
import unittest
from pathlib import Path
from handoffbench.core import FORMATS, encode, decode, verify


class DependencyContractTests(unittest.TestCase):
    def test_public_contract_supplies_the_required_identifier_in_every_format(self):
        task=json.loads(Path('tasks/HB008-dependency-loss.json').read_text())
        self.assertNotEqual(task['task_version'],'1.0')
        for fmt in FORMATS:
            with self.subTest(format=fmt):
                public=decode(encode(task['state'],fmt),fmt)
                objective=next(u for u in public['units'] if u['type']=='objective')
                dependency=next(u for u in public['units'] if u['type']=='dependency')
                self.assertIn('exact dependency identifier',objective['content'])
                self.assertIn('dependency.value.requires',objective['value']['blocker_encoding'])
                artifact={'migrate':False,'blocker':dependency['value']['requires']}
                self.assertTrue(verify(task,artifact)['task_success'])
                # Keeping the right blocker must not mask a hard-constraint violation.
                artifact['migrate']=True
                result=verify(task,artifact)
                self.assertFalse(result['task_success'])
                self.assertEqual(result['constraint_violations'],['migrate'])

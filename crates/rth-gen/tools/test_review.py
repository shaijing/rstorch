import unittest
from review import compare


class ReviewTest(unittest.TestCase):
    def test_same_count_rename_and_default(self):
        row = dict(schema=None, changes=[], reason="supported", decision="selected",
                   signature=dict(rust=["Tensor::old()"], symbol="atg_old"),
                   defaults=[{"value": 1}])
        new = dict(row, signature=dict(rust=["Tensor::new()"], symbol="atg_new"),
                   defaults=[{"value": True}])
        changes = compare({"key": row}, {"key": new})
        self.assertEqual(set(changes), {"renamed", "signature", "defaults"})

    def test_unsupported_replaces_selected(self):
        row = dict(schema=None, changes=[], reason="supported", decision="selected",
                   signature=dict(rust=["Tensor::old()"], symbol="atg_old"), defaults=[])
        new = dict(row, signature=None, decision="skipped", reason="return_type", detail="double")
        changes = compare({"key": row}, {"key": new})
        self.assertIn("key", changes["removed"])
        self.assertEqual(changes["new_unsupported"], {"key": "double"})

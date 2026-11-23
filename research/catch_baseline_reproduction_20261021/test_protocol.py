import ast
import unittest

import numpy as np

from reproduce import VENDOR, affiliation, official_pad, recipe


class ProtocolTests(unittest.TestCase):
    def test_padding_matches_released_strategy_block(self):
        source = ast.parse((VENDOR / "ts_benchmark/evaluation/strategy/anomaly_detect.py").read_text())
        blocks = [node for node in ast.walk(source) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "remaining_length > 0"]
        self.assertEqual(len(blocks), 1)
        code = compile(ast.fix_missing_locations(ast.Module(body=blocks[0].body, type_ignores=[])),
                       "<released-padding-block>", "exec")
        for length in (1, 3, 4):
            values = np.arange(length, dtype=float)
            namespace = {"np": np, "predict_label": values, "another": values,
                         "remaining_length": 4 - length}
            exec(code, namespace)
            np.testing.assert_array_equal(official_pad(values, 4), namespace["predict_label"])
        with self.assertRaises(ValueError):
            official_pad(np.zeros(5), 4)

    def test_released_label_recipe_not_validation_threshold(self):
        self.assertEqual(recipe("label")["anomaly_ratio"], 3)
        self.assertEqual(recipe("score")["num_epochs"], 10)
        self.assertEqual(recipe("label")["num_epochs"], 5)
        self.assertNotEqual(recipe("score"), recipe("label"))

    def test_affiliation_identity(self):
        labels = np.array([0, 0, 1, 1, 1, 0, 0])
        self.assertAlmostEqual(affiliation(labels, labels)["f1"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

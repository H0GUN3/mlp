import unittest

import numpy as np

from common import original
from components import capture_components, combine, joint_gain


class ComponentTests(unittest.TestCase):
    def test_fixed_component_alternatives(self):
        t, f = np.array([1., 2.]), np.array([3., 4.])
        np.testing.assert_array_equal(combine(t, f, 0.5, "combined"), [2.5, 4.])
        np.testing.assert_array_equal(combine(t, f, 0.5, "temporal"), t)
        np.testing.assert_array_equal(combine(t, f, 0.5, "frequency"), [1.5, 2.])
        with self.assertRaises(ValueError):
            combine(t, f, 0.5, "tuned")

    def test_factory_restored_on_error(self):
        before = original.CATCH_MODULE.frequency_criterion
        with self.assertRaises(RuntimeError):
            with capture_components([]):
                raise RuntimeError("injected")
        self.assertIs(original.CATCH_MODULE.frequency_criterion, before)

    def test_tradeoff_not_counted_as_joint_gain(self):
        baseline = {"auroc": .8, "auprc": .2, "f1": .3, "affiliation_f1": .8}
        changed = {**baseline, "f1": .5, "affiliation_f1": .7}
        self.assertFalse(joint_gain(changed, baseline, "label"))
        self.assertTrue(joint_gain({**baseline, "f1": .31}, baseline, "label"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

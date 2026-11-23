import unittest
import numpy as np
from cached_diagnostics import context_moments


class ContextTests(unittest.TestCase):
    def test_physical_point_alignment(self):
        mean, std, count = context_moments(np.array([[1., 2., 3.], [4., 5., 6.]]))
        np.testing.assert_array_equal(mean, [1., 3., 4., 6.])
        np.testing.assert_array_equal(std, [0., 1., 1., 0.])
        np.testing.assert_array_equal(count, [1., 2., 2., 1.])

    def test_constant_context_consistency(self):
        mean, std, count = context_moments(np.ones((4, 3)) * 2)
        np.testing.assert_array_equal(mean, np.ones(6) * 2)
        np.testing.assert_array_equal(std, np.zeros(6))
        np.testing.assert_array_equal(count, [1, 2, 3, 3, 2, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)

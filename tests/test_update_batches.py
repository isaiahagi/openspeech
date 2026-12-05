import unittest

from openspeech.training.quality import update_indices


class UpdateIndexTests(unittest.TestCase):
    def test_empty_inputs_are_a_value_error(self):
        # Without the guard these fail with a bare ZeroDivisionError.
        for size, group in ((0, 4), (4, 0)):
            with self.subTest(size=size, group=group), self.assertRaises(ValueError):
                next(update_indices(size, group, seed=1, start_update=0))


if __name__ == "__main__":
    unittest.main()

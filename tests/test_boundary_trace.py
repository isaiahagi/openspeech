import unittest

from openspeech.tokenizer.boundary_trace import locate_boundary


class BoundaryTraceTests(unittest.TestCase):
    def test_locates_boundary_when_clause_tokenization_changes_without_changing_ipa(self):
        sides = {"some air,": ["s", "ɛɹ"], "a sparrow": ["ɐ", "s"]}
        cut, method = locate_boundary("some air, a sparrow", len("some air,"), sides.__getitem__,
                                      ["s", "ɛ", "ɹ", "ɐ", "s"])
        self.assertEqual((cut, method), (3, "same_ipa_different_tokenization"))

    def test_does_not_guess_when_a_cut_is_inside_a_phone(self):
        sides = {"one,": ["a"], "two": ["b", "c"]}
        with self.assertRaisesRegex(ValueError, "inside a phone"):
            locate_boundary("one, two", 4, sides.__getitem__, ["ab", "c"])
        with self.assertRaisesRegex(ValueError, "pronunciation changes"):
            locate_boundary("one, two", 4, sides.__getitem__, ["a", "x", "c"])

import unittest

from openspeech.tokenizer import SILENCE, EnglishPhonemizer, Vocabulary
from openspeech.tokenizer.pauses import insert_silence, punctuation_boundaries
from scripts.audit_dev_pauses import aligned_pauses
from scripts.inference import prepare_input


class PunctuationPausesTests(unittest.TestCase):
    def test_insertions_preserve_full_context_phones(self):
        phonemize = EnglishPhonemizer(expand=True)
        text = "Before we go, check the map; then turn left."
        phones = phonemize(text)
        cuts = punctuation_boundaries(text, phonemize, phones)
        self.assertEqual(len(cuts), 2)
        with_pauses = insert_silence(phones, cuts)
        self.assertEqual(with_pauses.count(SILENCE), 2)
        self.assertEqual([phone for phone in with_pauses if phone != SILENCE], phones)
        vocab = Vocabulary(["<pad>", SILENCE, *sorted(set(phones))])
        bare = prepare_input(text, phonemize, vocab, len(phones) + 2)
        self.assertEqual(prepare_input(text, phonemize, vocab, len(bare), punctuation_pauses=True), bare)

    def test_changed_pronunciation_disables_insertions(self):
        responses = {"Read this,": ["r", "ɛ", "d"], "then go.": ["ɡ"]}
        self.assertEqual(punctuation_boundaries("Read this, then go.", responses.__getitem__,
                                                ["r", "i", "d", "ɡ"]), [])

    def test_only_utterance_boundary_for_dotted_title_and_decimal(self):
        self.assertEqual(punctuation_boundaries("Dr. Lee paid $37.50.", lambda _: ["a"], ["a"]), [])

    def test_alignments_ignore_leading_and_trailing_silence(self):
        phones = [SILENCE, "a", SILENCE, SILENCE, "b", SILENCE]
        self.assertEqual(aligned_pauses(phones, [3, 8, 2, 4, 7, 3]), {1: 6})

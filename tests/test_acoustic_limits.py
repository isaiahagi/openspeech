import unittest

import torch

from openspeech.config import ModelConfig
from openspeech.models import OpenSpeech
from openspeech.models.acoustic import LengthRegulator

TINY = ModelConfig(hidden=16, heads=2, encoder_layers=1, decoder_layers=1, ff_hidden=32,
                   predictor_hidden=16, dropout=0.0, max_phonemes=8, max_frames=40, max_phone_frames=10)


class InputLimitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = OpenSpeech(TINY, 5, 4).eval()
        self.phones = torch.tensor([[1, 2, 3]])

    def test_impossible_phone_lengths_are_rejected(self):
        # A length wider than the batch was silently accepted. Zero and negative lengths
        # already failed later, in the length regulator, with an unrelated message.
        for length in (0, -1, 4):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "Phone lengths"):
                self.model(self.phones, torch.tensor([length]))

    def test_too_many_phones_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "too long"):
            self.model(torch.ones(1, 9, dtype=torch.long), torch.tensor([9]))

class LengthRegulatorTests(unittest.TestCase):
    def test_each_phone_is_repeated_for_its_duration_and_padded(self):
        encoded = torch.arange(6, dtype=torch.float32).reshape(2, 3, 1)
        frames, pad = LengthRegulator()(encoded, torch.tensor([[2, 0, 1], [1, 0, 0]]), max_frames=10)
        self.assertEqual(frames[..., 0].tolist(), [[0, 0, 2], [3, 0, 0]])
        self.assertEqual(pad.tolist(), [[False, False, False], [False, True, True]])

    def test_empty_or_oversized_expansions_are_rejected(self):
        encoded = torch.zeros(1, 2, 1)
        for durations in ([[0, 0]], [[6, 5]]):
            with self.assertRaisesRegex(ValueError, "frame limits"):
                LengthRegulator()(encoded, torch.tensor(durations), max_frames=10)


if __name__ == "__main__":
    unittest.main()

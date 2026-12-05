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
        # A zero length would mask the whole sequence and silently produce NaNs.
        for length in (0, -1, 4):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "Phone lengths"):
                self.model(self.phones, torch.tensor([length]))

    def test_too_many_phones_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "too long"):
            self.model(torch.ones(1, 9, dtype=torch.long), torch.tensor([9]))


if __name__ == "__main__":
    unittest.main()

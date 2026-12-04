import math
import unittest

import torch

from openspeech.config import ModelConfig
from openspeech.models import OpenSpeech


class PauseLimitTests(unittest.TestCase):
    def test_cap_only_changes_internal_silence_in_each_utterance(self):
        model = OpenSpeech(ModelConfig(hidden=16, encoder_layers=1, decoder_layers=1,
                                       ff_hidden=32, predictor_hidden=16), 5, 8).eval()
        phones = torch.tensor([[1, 2, 1, 3, 1], [1, 2, 1, 0, 0]])
        lengths = torch.tensor([5, 3])
        with torch.inference_mode():
            model.duration.output.weight.zero_()
            model.duration.output.bias.fill_(math.log1p(20))
            before = model(phones, lengths)
            capped = model(phones, lengths, pause_limit=(1, 12))
            self.assertEqual(before["durations"].tolist(), [[20] * 5, [20, 20, 20, 0, 0]])
            self.assertEqual(capped["durations"].tolist(), [[20, 20, 12, 20, 20], [20, 20, 20, 0, 0]])
            torch.testing.assert_close(before["mel"][1, :60], capped["mel"][1, :60])
            with self.assertRaisesRegex(ValueError, "predicted durations"):
                model(phones, lengths, durations=before["durations"], pause_limit=(1, 12))

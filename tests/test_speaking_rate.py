import math
import unittest

import torch

from openspeech.config import ModelConfig
from openspeech.models import OpenSpeech


class SpeakingRateTests(unittest.TestCase):
    @torch.inference_mode()
    def test_rate_changes_duration_without_changing_default(self):
        config = ModelConfig(hidden=16, heads=2, encoder_layers=1, decoder_layers=1,
                             predictor_hidden=16, ff_hidden=32)
        model = OpenSpeech(config, 5, 8).eval()
        model.duration.output.weight.zero_()
        model.duration.output.bias.fill_(math.log1p(8))
        phones, lengths = torch.tensor([[1, 2, 1]]), torch.tensor([3])
        baseline = model(phones, lengths)
        self.assertTrue(torch.equal(baseline["mel"], model(phones, lengths, speaking_rate=1)["mel"]))
        self.assertEqual(model(phones, lengths, speaking_rate=0.8)["mel"].size(1), 30)
        self.assertEqual(model(phones, lengths, speaking_rate=1.25)["mel"].size(1), 18)
        with self.assertRaisesRegex(ValueError, "predicted durations"):
            model(phones, lengths, durations=baseline["durations"], speaking_rate=1.25)

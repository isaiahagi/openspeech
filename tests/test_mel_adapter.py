import unittest

import torch

from openspeech.vocoder.mel_adapter import FORMAT, MelAdapter, MelMoments, fit_moments


class MelAdapterTests(unittest.TestCase):
    def test_fit_streaming_moments_and_apply_bounded_gain(self):
        source = torch.tensor([[-4.0, -3.0], [-2.0, -2.0]])
        target = torch.tensor([[-3.0, -5.0], [-1.0, -1.0]])
        predictions, references = MelMoments(2), MelMoments(2)
        predictions.add(source[:1])
        predictions.add(source[1:])
        references.add(target)
        coefficients = fit_moments(predictions, references)
        self.assertEqual(coefficients["gain"], [1.0, 1.35])
        adapter = MelAdapter({"format": FORMAT, "checkpoint_sha256": "same", **coefficients}, 2, "same", 0.5)
        adjusted = adapter(source)
        torch.testing.assert_close(adjusted.mean(0), (source.mean(0) + target.mean(0)) / 2)
        self.assertEqual(adjusted.shape, source.shape)

    def test_rejects_mismatched_checkpoint_and_invalid_gain(self):
        info = {"format": FORMAT, "checkpoint_sha256": "one", "center": [0], "target": [0], "gain": [1]}
        with self.assertRaisesRegex(ValueError, "not compatible"):
            MelAdapter(info, 1, "two", 0.5)
        with self.assertRaisesRegex(ValueError, "coefficients"):
            MelAdapter(info | {"gain": [float("nan")]}, 1, "one", 0.5)

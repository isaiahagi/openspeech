import unittest

import torch

from openspeech.training.losses import loss_terms, total_loss


def example(frames: int, padded: int) -> tuple[dict, dict]:
    """One utterance of ``frames`` real frames inside a grid of ``padded`` frames."""
    generator = torch.Generator().manual_seed(0)
    real = lambda *shape: torch.randn(*shape, generator=generator)
    pad = torch.arange(padded) >= frames
    prediction = {"frame_pad": pad[None], "phone_pad": torch.tensor([[False, False]]),
                  "mel": torch.full((1, padded, 3), 99.0), "log_duration": torch.zeros(1, 2)}
    batch = {"mel": torch.zeros(1, padded, 3), "durations": torch.tensor([[1, frames - 1]]),
             "voiced": torch.ones(1, padded, dtype=torch.bool)}
    for key, target in (("log_pitch", "pitch"), ("log_energy", "energy"), ("voiced_logit", None)):
        prediction[key] = torch.full((1, padded), 99.0)
        prediction[key][0, :frames] = real(frames)
        if target:
            batch[target] = torch.zeros(1, padded)
    prediction["mel"][0, :frames] = real(frames, 3)
    return prediction, batch


class MaskedLossTests(unittest.TestCase):
    def test_padding_changes_neither_sums_nor_counts(self):
        short = loss_terms(*example(frames=4, padded=4))
        padded = loss_terms(*example(frames=4, padded=9))
        for name in short:
            with self.subTest(term=name):
                torch.testing.assert_close(padded[name][0], short[name][0])
                self.assertEqual(int(padded[name][1]), int(short[name][1]))

    def test_unvoiced_utterance_has_zero_pitch_loss_not_nan(self):
        prediction, batch = example(frames=3, padded=3)
        batch["voiced"] = torch.zeros_like(batch["voiced"])
        terms = loss_terms(prediction, batch)
        self.assertEqual(int(terms["pitch"][1]), 0)
        self.assertEqual(total_loss({"pitch": terms["pitch"]}).item(), 0.0)

    def test_weights_scale_each_averaged_term(self):
        terms = {"a": (torch.tensor(6.0), torch.tensor(3)), "b": (torch.tensor(8.0), torch.tensor(2))}
        self.assertEqual(total_loss(terms).item(), 6.0)
        self.assertEqual(total_loss(terms, {"a": 0.5, "b": 2.0}).item(), 9.0)


if __name__ == "__main__":
    unittest.main()

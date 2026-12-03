"""Tests of timing-grid and resumable training behavior."""

import unittest

import torch

from openspeech.audio.quality import conditioning_grid, warp_frames
from openspeech.config import ModelConfig
from openspeech.data.preprocessing import split_with_phone_coverage
from openspeech.models import OpenSpeech
from openspeech.training.losses import total_loss
from openspeech.training.quality import initialize_heads, update_indices


class QualityTests(unittest.TestCase):
    def test_validation_does_not_consume_only_example_of_a_phone(self):
        keys = ["reserved", "unique", "eligible", "train"]
        phones = {"reserved": ["a"], "unique": ["x"], "eligible": ["a"], "train": ["a"]}
        split = split_with_phone_coverage(keys, phones, {"reserved"}, 2)
        self.assertEqual(split, {"train": ["unique", "train"], "validation": ["reserved", "eligible"]})
        with self.assertRaisesRegex(ValueError, "missing from the training pool"):
            split_with_phone_coverage(keys, phones, {"unique"}, 1)

    def test_duplicate_transcripts_stay_in_the_same_split(self):
        keys = ["one", "duplicate", "other"]
        split = split_with_phone_coverage(
            keys, {key: ["a"] for key in keys}, {"one"}, 1,
            {"one": "Hello!", "duplicate": "hello.", "other": "other words"},
        )
        self.assertEqual(split, {"train": ["other"], "validation": ["duplicate", "one"]})

    def test_reference_conditioning_warp_has_no_phone_leakage(self):
        result = warp_frames(torch.tensor([1, 2, 100, 200]), torch.tensor([2, 2]), torch.tensor([3, 1]))
        self.assertEqual(result.tolist(), [1, 2, 2, 200])
        with self.assertRaisesRegex(ValueError, "no reference frames"):
            warp_frames(torch.tensor([True]), torch.tensor([0, 1]), torch.tensor([1, 1]))

    def test_ablation_grid_keeps_matching_frame_counts(self):
        model = OpenSpeech(ModelConfig(hidden=16, ff_hidden=32, predictor_hidden=16,
                                      encoder_layers=1, decoder_layers=1), 4, 2).eval()
        item = {"phones": torch.tensor([2, 3]), "durations": torch.tensor([1, 2]),
                "pitch": torch.zeros(3), "energy": torch.zeros(3), "voiced": torch.zeros(3, dtype=torch.bool)}
        modes = ["reference", "predicted_timing", "predicted_prosody", "free"]
        outputs, seconds = conditioning_grid(model, item, modes)
        self.assertEqual(set(seconds), set(modes))
        for result in outputs.values():
            self.assertEqual(result["mel"].size(1), result["durations"].sum().item())
        item["durations"] = torch.tensor([0, 3])
        outputs, _ = conditioning_grid(model, item, modes)
        self.assertNotIn("predicted_timing", outputs)

    def test_update_order_is_identical_after_resume(self):
        original = update_indices(9, 4, 1337, 0)
        self.assertEqual(sorted(sum([next(original) for _ in range(3)], [])), list(range(9)))
        next(original)
        resumed = update_indices(9, 4, 1337, 4)
        self.assertEqual([next(original) for _ in range(8)], [next(resumed) for _ in range(8)])

    def test_target_means_shift_outputs_without_changing_weights_count(self):
        model = OpenSpeech(ModelConfig(hidden=16, ff_hidden=32, predictor_hidden=16), 4, 2)
        item = {"phones": torch.tensor([2, 3]), "durations": torch.tensor([1, 2]),
                "mel": torch.tensor([[-3., -4.], [-5., -2.], [-1., -6.]]),
                "pitch": torch.tensor([0.25, 0., 0.75]), "energy": torch.tensor([-1., -2., -3.]),
                "voiced": torch.tensor([True, False, True])}
        count = sum(p.numel() for p in model.parameters())
        means = initialize_heads(model, [item])
        self.assertEqual(sum(p.numel() for p in model.parameters()), count)
        torch.testing.assert_close(model.mel_projection.bias, torch.tensor([-3., -4.]))
        self.assertEqual(means["log_f0"], 0.5)
        self.assertEqual(model.energy.output.bias.item(), -2.)
        terms = {"mel": (torch.tensor(6.), torch.tensor(3.)), "energy": (torch.tensor(4.), torch.tensor(2.))}
        self.assertAlmostEqual(total_loss(terms, {"mel": 1., "energy": 0.2}).item(), 2.4, places=5)


if __name__ == "__main__":
    unittest.main()

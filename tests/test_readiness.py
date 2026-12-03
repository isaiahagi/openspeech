"""CPU checks for acoustic training, alignment, and inference input handling."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from openspeech.config import AudioConfig, ModelConfig
from openspeech.data.alignment import aligned_durations
from openspeech.data.ctc import forced_path, phone_error_rate, phone_intervals, write_textgrid
from openspeech.data.dataset import collate_speech
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import load_checkpoint, save_checkpoint
from openspeech.training.losses import loss_terms, total_loss
from openspeech.tokenizer import PAD, SILENCE, EnglishPhonemizer, Vocabulary
from scripts.inference import prepare_input


class ReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_model_gradients_and_masks(self):
        cfg = ModelConfig()
        model = OpenSpeech(cfg, 50, 80)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 7_122_900)
        batch = collate_speech([
            {"phones": torch.tensor([2, 3, 4]), "durations": torch.tensor([3, 0, 2]),
             "mel": torch.randn(5, 80), "energy": torch.randn(5), "pitch": torch.randn(5),
             "voiced": torch.tensor([True, True, False, False, True])},
            {"phones": torch.tensor([3, 4]), "durations": torch.tensor([2, 1]),
             "mel": torch.randn(3, 80), "energy": torch.randn(3), "pitch": torch.randn(3),
             "voiced": torch.tensor([False, False, False])},
        ])
        conditioning = {key: batch[key] for key in ("durations", "pitch", "energy", "voiced")}
        pred = model(batch["phones"], batch["phone_lengths"], **conditioning)
        self.assertEqual(pred["mel"].shape, (2, 5, 80))
        self.assertEqual(pred["phone_pad"].tolist(), [[False, False, False], [False, False, True]])
        self.assertEqual(pred["frame_pad"].tolist(), [[False] * 5, [False] * 3 + [True] * 2])
        self.assertEqual(pred["mel"][1, 3:].count_nonzero().item(), 0)
        terms = loss_terms(pred, batch)
        self.assertEqual({name: count.item() for name, (_, count) in terms.items()},
                         {"mel": 640, "duration": 5, "pitch": 3, "energy": 8, "voicing": 8})
        loss = total_loss(terms)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        for module in (model.duration, model.pitch, model.energy, model.pitch_condition,
                       model.energy_condition, model.mel_projection):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)
        self.assertEqual(model.embedding.weight.grad[0].count_nonzero().item(), 0)
        with torch.inference_mode():
            model.eval()
            predicted = model(batch["phones"], batch["phone_lengths"])
            self.assertTrue((predicted["durations"][~predicted["phone_pad"]] >= 1).all())
            self.assertEqual(predicted["durations"][1, 2].item(), 0)
            self.assertEqual(predicted["mel"].size(1), predicted["durations"].sum(1).max().item())

    def test_checkpoint_round_trip_and_budget_validation(self):
        cfg = replace(ModelConfig(), hidden=16, ff_hidden=32, predictor_hidden=16)
        model = OpenSpeech(cfg, 4, 80)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            save_checkpoint(path, {"epoch": 1, "model": model.state_dict()})
            restored = OpenSpeech(cfg, 4, 80)
            restored.load_state_dict(load_checkpoint(path)["model"])
            for first, second in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(first, second))
            save_checkpoint(path, {"kind": "overfit", "updates": 0})
            with self.assertRaisesRegex(ValueError, "optimizer update"):
                load_checkpoint(path)
        with self.assertRaisesRegex(ValueError, "frame limits"):
            model(torch.tensor([[2, 3]]), torch.tensor([2]), durations=torch.tensor([[800, 801]]))

    def test_textgrid_round_trip_and_labeled_duration_conservation(self):
        emissions = np.full((13, 3), -9, dtype=np.float32)
        emissions[np.arange(13), [0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 2, 2, 0]] = 0
        path = forced_path(emissions, [1, 1, 2], blank=0)
        self.assertEqual(path.tolist(), [0, 1, 1, 2, 2, 2, 2, 3, 3, 4, 5, 5, 6])
        self.assertAlmostEqual(phone_error_rate([1, 1, 2], [1, 2]), 1 / 3)
        with self.assertRaisesRegex(ValueError, "required states"):
            forced_path(emissions[:2], [1, 1], blank=0)
        intervals = phone_intervals(path, ["a", "a", "b"], path == 2, 0.27)
        with tempfile.TemporaryDirectory() as temp:
            grid = Path(temp) / "real_format.TextGrid"
            write_textgrid(grid, intervals, 0.27, "phones")
            cfg = AudioConfig()
            samples = round(0.27 * cfg.sample_rate)
            frames = samples // cfg.hop_length
            phones, counts = aligned_durations(grid, "phones", ["a", "a", "b"], samples, frames, cfg)
            self.assertEqual(phones, ["a", SILENCE, "a", "b"])
            self.assertEqual(counts.sum(), frames)
            with self.assertRaisesRegex(ValueError, "interval tier"):
                aligned_durations(grid, "wrong", ["a", "a", "b"], samples, frames, cfg)
            with self.assertRaisesRegex(ValueError, "differ"):
                aligned_durations(grid, "phones", ["a", "b"], samples, frames, cfg)
            grid.write_text("not a TextGrid", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot parse TextGrid"):
                aligned_durations(grid, "phones", ["a", "a", "b"], samples, frames, cfg)

    def test_inference_input_validation_with_espeak(self):
        phonemize = EnglishPhonemizer()
        phones = phonemize("Hello.")
        self.assertEqual(phones, phonemize("Hello!"))
        vocabulary = Vocabulary([PAD, SILENCE, *sorted(set(phones))])
        self.assertEqual(prepare_input("Hello", phonemize, vocabulary, 20)[0], 1)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            prepare_input("  ", phonemize, vocabulary, 20)
        with self.assertRaisesRegex(ValueError, "phone limit"):
            prepare_input("Hello", phonemize, vocabulary, 2)
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare_input("Very good", phonemize, vocabulary, 20)


if __name__ == "__main__":
    unittest.main()

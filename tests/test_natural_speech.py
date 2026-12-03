"""Tests for 0.2.0 text expansion, bucketed batching, warm start and benchmark helpers."""

import unittest
from pathlib import Path

import numpy as np
import torch

from benchmarks.common import audio_stats, normalize_for_listening
from openspeech.config import ModelConfig
from openspeech.models import OpenSpeech
from openspeech.tokenizer.normalize import expand_text, year_words
from openspeech.training.migrate import migrate_state, verify_migration
from openspeech.training.quality import bucket_batches, bucket_updates, cosine_lr

SPLITS = Path("configs/splits")


class TextExpansionTests(unittest.TestCase):
    def test_years_currency_streets_and_phone_numbers(self):
        self.assertEqual(year_words(1998), "nineteen ninety-eight")
        self.assertEqual(year_words(2000), "two thousand")
        self.assertEqual(year_words(2005), "two thousand five")
        self.assertEqual(year_words(1905), "nineteen oh five")
        self.assertEqual(expand_text("In 2026, AI grew."), "In twenty twenty-six, AI grew.")
        self.assertEqual(expand_text("It costs $37.50 today"), "It costs 37 dollars and 50 cents today")
        self.assertEqual(expand_text("$1 or $0.05"), "1 dollar or 5 cents")
        self.assertEqual(expand_text("on Maple St. near"), "on Maple Street near")
        self.assertEqual(expand_text("call 555 0142"), "call five five five, zero one four two")

    def test_quantities_and_ambiguous_saints_are_left_to_espeak(self):
        for text in ("68,000 fans", "2,026 votes", "version 3.2026", "Bury St. Edmunds", "St. Louis"):
            self.assertEqual(expand_text(text), text)


class BucketingTests(unittest.TestCase):
    lengths = [50, 400, 120, 300, 90, 250, 610, 75, 180, 330, 45, 500]

    def test_batches_cover_every_clip_once_within_budget(self):
        batches = bucket_batches(self.lengths, 800, 1337, 0, pool=6)
        flat = sorted(i for batch in batches for i in batch)
        self.assertEqual(flat, list(range(len(self.lengths))))
        for batch in batches:
            self.assertLessEqual(max(self.lengths[i] for i in batch) * len(batch), 800)
        self.assertNotEqual(batches, bucket_batches(self.lengths, 800, 1337, 1, pool=6))

    def test_resumed_update_order_matches_uninterrupted(self):
        original = bucket_updates(self.lengths, 800, 2, 7, 0)
        prefix = [next(original) for _ in range(5)]
        resumed = bucket_updates(self.lengths, 800, 2, 7, 5)
        self.assertEqual([next(original) for _ in range(9)], [next(resumed) for _ in range(9)])
        self.assertEqual(len(prefix), 5)

    def test_cosine_schedule_endpoints(self):
        self.assertAlmostEqual(cosine_lr(1.0, 0, 10, 100, 0.1), 0.19)
        self.assertAlmostEqual(cosine_lr(1.0, 10, 10, 100, 0.1), 1.0)
        self.assertAlmostEqual(cosine_lr(1.0, 100, 10, 100, 0.1), 0.1)
        self.assertAlmostEqual(cosine_lr(1.0, 5000, 10, 100, 0.1), 0.1)


class MigrationTests(unittest.TestCase):
    def test_shared_phones_reproduce_source_bit_for_bit(self):
        torch.manual_seed(0)
        cfg = ModelConfig(hidden=16, ff_hidden=32, predictor_hidden=16, encoder_layers=1, decoder_layers=1)
        source_vocab = ["<pad>", "<sil>", "a", "b", "c", "d"]
        target_vocab = ["<pad>", "<sil>", "a", "b", "c", "e", "f"]
        source = OpenSpeech(cfg, len(source_vocab), 4)
        migrated, added = migrate_state(source.state_dict(), source_vocab, target_vocab)
        self.assertEqual(added, ["e", "f"])
        target = OpenSpeech(cfg, len(target_vocab), 4)
        target.load_state_dict(migrated)
        self.assertEqual(verify_migration(source, target, source_vocab, target_vocab), 0)
        self.assertTrue(torch.equal(migrated["embedding.weight"][0], torch.zeros(16)))


class BenchmarkHelperTests(unittest.TestCase):
    def test_audio_stats_find_silences_and_clipping(self):
        rate = 1000
        wave = np.concatenate([np.zeros(200), 0.5 * np.ones(300), np.zeros(400), np.ones(100), np.zeros(100)])
        stats = audio_stats(wave, rate)
        self.assertAlmostEqual(stats["leading_silence_s"], 0.2)
        self.assertAlmostEqual(stats["trailing_silence_s"], 0.1)
        self.assertAlmostEqual(stats["longest_pause_s"], 0.4)
        self.assertEqual(stats["internal_pauses"], 1)
        self.assertGreater(stats["clipped_fraction"], 0)

    def test_listening_normalization_targets_common_rms_without_clipping(self):
        quiet = 0.01 * np.sin(np.linspace(0, 200, 4000))
        loud = 0.9 * np.sin(np.linspace(0, 200, 4000))
        a, b = normalize_for_listening(quiet), normalize_for_listening(loud)
        self.assertAlmostEqual(float(np.sqrt(np.mean(a**2))), float(np.sqrt(np.mean(b**2))), places=4)
        self.assertLessEqual(float(np.abs(a).max()), 0.89 + 1e-6)


@unittest.skipUnless((SPLITS / "ljspeech-full-test.txt").is_file(), "frozen split lists not present")
class SplitIsolationTests(unittest.TestCase):
    def test_final_test_set_is_disjoint_from_dev_and_earlier_training(self):
        test = set((SPLITS / "ljspeech-full-test.txt").read_text().split())
        dev = set((SPLITS / "ljspeech-full-dev.txt").read_text().split())
        self.assertFalse(test & dev)
        fixed = {"LJ029-0180", "LJ040-0236", "LJ016-0230", "LJ015-0136", "LJ003-0271", "LJ007-0048", "LJ025-0004"}
        self.assertFalse(test & fixed)
        self.assertTrue({"LJ029-0180", "LJ040-0236", "LJ016-0230", "LJ015-0136"} <= dev)


if __name__ == "__main__":
    unittest.main()

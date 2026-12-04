import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from benchmarks.common import SynthesisRecorder, safe_label, validate_prompt_ids
from benchmarks.paired import METRICS, paired_deltas
from benchmarks.score_cache import SCORE_KEYS, cached_score, load_scores, score_input, write_scores


class BenchmarkLabelTests(unittest.TestCase):
    def test_label_stays_inside_benchmark(self):
        self.assertEqual(safe_label("openspeech-b6.000"), "openspeech-b6.000")
        for label in ("", "..", "../outside", "one/two", "one\\two", "C:audio", "x.", "NUL.wav"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                safe_label(label)

    def test_case_insensitive_prompt_collisions(self):
        with self.assertRaisesRegex(ValueError, "Duplicate prompt"):
            validate_prompt_ids([{"id": "Dev-01"}, {"id": "dev-01"}])


class RecorderTests(unittest.TestCase):
    def test_raw_wave_preserves_overshoot(self):
        prompt = {"id": "dev-01", "text": "Sample", "set": "dev", "category": "short"}
        with TemporaryDirectory() as work:
            recorder = SynthesisRecorder(Path(work), "test", {})
            with self.assertRaisesRegex(ValueError, "invalid audio"):
                recorder.add(prompt, np.ones((10, 2)), 22050, 0.1)
            wave = np.array([-1.25, 0, 1.1], dtype=np.float32)
            recorder.add(prompt, wave, 22050, 0.1)
            restored, _ = sf.read(recorder.root / "raw/dev-01.wav", dtype="float32")
            np.testing.assert_array_equal(restored, wave)


class ScoreCacheTests(unittest.TestCase):
    def test_cache_binds_wave_bytes_text_and_protocol(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            wave, cache = root / "sample.wav", root / "scores.json"
            wave.write_bytes(b"original")
            inputs = score_input({"text": "hello"}, wave)
            scores = {key: 0 for key in SCORE_KEYS} | {"asr_hypothesis": "hello"}
            write_scores(cache, {"version": 1}, {"one": {"inputs": inputs, "scores": scores}})
            entry = load_scores(cache, {"version": 1})["one"]
            self.assertEqual(cached_score(entry, inputs), scores)
            self.assertIsNone(cached_score(entry, score_input({"text": "bye"}, wave)))
            wave.write_bytes(b"replacement")
            self.assertIsNone(cached_score(entry, score_input({"text": "hello"}, wave)))
            self.assertEqual(load_scores(cache, {"version": 2}), {})
            cache.write_text("{", encoding="utf-8")
            self.assertEqual(load_scores(cache, {"version": 1}), {})


class PairedTests(unittest.TestCase):
    def test_paired_effect_and_prompt_identity(self):
        def row(key, edits, count):
            fields = {name: value for error_key, count_key in METRICS.values()
                      for name, value in ((error_key, edits), (count_key, count))}
            return {"id": key, "text": key, "set": "dev", "category": "short", **fields}

        baseline = [row("a", 1, 2), row("b", 3, 6)]
        candidate = [row("b", 0, 6), row("a", 0, 2)]
        wer = paired_deltas(baseline, candidate, draws=100, seed=42)["wer"]
        self.assertEqual(wer["delta"], -0.5)
        self.assertEqual(wer["interval_95"], [-0.5, -0.5])
        for item in baseline:
            item.update(seconds=5, synthesis_seconds=4)
        for item in candidate:
            item.update(seconds=10, synthesis_seconds=2)
        rtf = paired_deltas(baseline, candidate, draws=100, seed=42)["rtf"]
        self.assertEqual(rtf, {"baseline": 0.8, "candidate": 0.2, "speedup": 4.0})
        with self.assertRaisesRegex(ValueError, "identical prompt IDs"):
            paired_deltas(baseline, candidate[:1], draws=100, seed=42)
        candidate[0]["text"] = "different"
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            paired_deltas(baseline, candidate, draws=100, seed=42)

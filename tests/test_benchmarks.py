import csv
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from benchmarks.common import SynthesisRecorder, load_prompts, process_ram_mib, safe_label, validate_prompt_ids
from benchmarks.paired import METRICS, bootstrap_interval, paired_deltas
from benchmarks.score_cache import SCORE_KEYS, cached_score, load_scores, score_input, write_scores
from scripts import compare_benchmark, score_benchmark


class BenchmarkLabelTests(unittest.TestCase):
    def test_validate_prompt_file_even_when_duplicates_are_in_distinct_splits(self):
        prompt = {"id": "same", "set": "dev", "text": "Test input.", "category": "short"}
        with TemporaryDirectory() as work:
            path = Path(work) / "prompts.json"
            path.write_text(json.dumps({"prompts": [prompt, prompt | {"set": "final"}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate prompt"):
                load_prompts(path, ["dev"])
            path.write_text(json.dumps({"prompts": [prompt | {"text": "  "}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid prompt"):
                load_prompts(path, ["dev"])

    def test_label_stays_inside_benchmark(self):
        self.assertEqual(safe_label("openspeech-b6.000"), "openspeech-b6.000")
        for label in ("", "..", "../outside", "one/two", "one\\two", "C:audio", "x.", "NUL.wav"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                safe_label(label)

    def test_case_insensitive_prompt_collisions(self):
        with self.assertRaisesRegex(ValueError, "Duplicate prompt"):
            validate_prompt_ids([{"id": "Dev-01"}, {"id": "dev-01"}])


class RecorderTests(unittest.TestCase):
    def test_duplicate_recording_cannot_overwrite_the_original_wave(self):
        prompt = {"id": "dev-01", "text": "Sample", "set": "dev", "category": "short"}
        with TemporaryDirectory() as work:
            recorder = SynthesisRecorder(Path(work), "test", {})
            with self.assertRaisesRegex(ValueError, "without prompts"):
                recorder.finish(0.1)
            with self.assertRaisesRegex(ValueError, "stage timing"):
                recorder.add(prompt, np.ones(20), 22050, 0.1, stage_seconds={"model": float("nan")})
            recorder.add(prompt, np.full(20, 0.5), 22050, 0.1)
            with self.assertRaisesRegex(ValueError, "already recorded"):
                recorder.add(prompt | {"id": "DEV-01"}, np.zeros(20), 22050, 0.1)
            restored, _ = sf.read(recorder.root / "raw/dev-01.wav", dtype="float32")
            np.testing.assert_array_equal(restored, np.full(20, 0.5))

    def test_summary_preserves_tail_latency(self):
        prompt = {"id": "short", "text": "Sample", "set": "dev", "category": "short"}
        with TemporaryDirectory() as work:
            recorder = SynthesisRecorder(Path(work), "test", {})
            recorder.add(prompt, np.full(1000, 0.25), 1000, 0.1)
            recorder.add(prompt | {"id": "slow"}, np.full(1000, 0.25), 1000, 0.7)
            result = recorder.finish(0.1)
            self.assertAlmostEqual(result["aggregate_rtf"], 0.4)
            self.assertAlmostEqual(result["p95_rtf"], 0.67)
            self.assertAlmostEqual(result["p95_synthesis_seconds"], 0.67)

    def test_memory_reports_platform_high_water_units(self):
        windows = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0, peak_wset=64 * 1024**2))
        other = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=32 * 1024**2))
        self.assertEqual(process_ram_mib(windows), (64, "windows_peak_working_set"))
        for platform, peak in (("linux", 64 * 1024), ("darwin", 64 * 1024**2)):
            usage = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=peak))
            with patch("benchmarks.common.sys.platform", platform), patch("benchmarks.common.resource", usage):
                self.assertEqual(process_ram_mib(other), (64, "process_peak_rss"))
        with patch("benchmarks.common.resource", None):
            self.assertEqual(process_ram_mib(other), (32, "current_rss_fallback"))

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
    def test_failed_phone_pass_preserves_word_scores_for_retry(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            recorder = SynthesisRecorder(root, "test", {})
            recorder.add({"id": "one", "text": "one", "set": "dev", "category": "short"},
                         np.full(400, 0.2), 16000, 0.05)
            recorder.finish(0.1)
            words = SimpleNamespace(score=lambda wave, text: ("one", 0, 1), normalize=str.lower)
            with (
                patch("sys.argv", ["score_benchmark", str(root), "--threads", "1"]),
                patch.object(score_benchmark, "WordRecognizer", return_value=words),
                patch.object(score_benchmark, "EnglishPhonemizer", return_value=lambda text: ["w"]),
                patch.object(score_benchmark, "CTCAligner", side_effect=RuntimeError("offline")),
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(RuntimeError, "offline"),
            ):
                score_benchmark.main()
            self.assertTrue((recorder.root / "word-scores.json").is_file())
            self.assertFalse((recorder.root / "scores.json").exists())
            phones = SimpleNamespace(vocabulary={"w": 1}, greedy_phones=lambda _: [1], emissions=lambda wave: wave)
            with (
                patch("sys.argv", ["score_benchmark", str(root), "--threads", "1"]),
                patch.object(score_benchmark, "WordRecognizer", side_effect=AssertionError("loaded ASR again")),
                patch.object(score_benchmark, "EnglishPhonemizer", return_value=lambda text: ["w"]),
                patch.object(score_benchmark, "CTCAligner", return_value=phones),
                redirect_stdout(StringIO()),
            ):
                score_benchmark.main()
            self.assertTrue((recorder.root / "scores.json").is_file())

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

    def test_cached_scoring_writes_reports_without_loading_recognizers(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            recorder = SynthesisRecorder(root, "test", {})
            prompt = {"id": "dev-01", "text": "Some words", "set": "dev", "category": "short"}
            recorder.add(prompt, np.full(400, 0.2), 16000, 0.05)
            recorder.finish(0.1)
            scores = {"asr_hypothesis": "Some", "word_count": 2, "word_edits": 1, "char_count": 10,
                      "char_edits": 6, "phone_count": 8, "phone_edits": 3}
            inputs = score_input(prompt, recorder.root / "raw/dev-01.wav")
            write_scores(recorder.root / "scores.json", score_benchmark.PROTOCOL,
                         {"dev-01": {"inputs": inputs, "scores": scores}})
            with (
                patch("sys.argv", ["score_benchmark", str(root), "--threads", "1"]),
                patch.object(score_benchmark, "WordRecognizer", side_effect=AssertionError("loaded ASR")),
                patch.object(score_benchmark, "CTCAligner", side_effect=AssertionError("loaded CTC")),
                redirect_stdout(StringIO()),
            ):
                score_benchmark.main()
            with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
                summary = next(csv.DictReader(stream))
                self.assertEqual(float(summary["wer"]), 0.5)
                self.assertEqual(float(summary["aggregate_rtf"]), 2.0)
            with (
                patch("sys.argv", ["score_benchmark", str(root), "--threads", "1", "--words-only"]),
                patch.object(score_benchmark, "WordRecognizer", side_effect=AssertionError("loaded ASR")),
                patch.object(score_benchmark, "CTCAligner", side_effect=AssertionError("loaded CTC")),
                redirect_stdout(StringIO()),
            ):
                score_benchmark.main()
            with (root / "word-summary.csv").open(newline="", encoding="utf-8") as stream:
                summary = next(csv.DictReader(stream))
                self.assertEqual(float(summary["wer"]), 0.5)
                self.assertEqual(summary["per"], "")


class ScoreSummaryTests(unittest.TestCase):
    def test_a_system_without_a_memory_measurement_is_still_summarized(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            recorder = SynthesisRecorder(root, "imported", {})
            prompt = {"id": "dev-01", "text": "Some words", "set": "dev", "category": "short"}
            recorder.add(prompt, np.full(400, 0.2), 16000, 0.05)
            summary = recorder.finish(0.1)
            del summary["peak_process_ram_mib"]
            (recorder.root / "synthesis.json").write_text(json.dumps(summary), encoding="utf-8")
            scores = {key: 1 for key in SCORE_KEYS} | {"asr_hypothesis": "Some"}
            write_scores(recorder.root / "scores.json", score_benchmark.PROTOCOL,
                         {"dev-01": {"inputs": score_input(prompt, recorder.root / "raw/dev-01.wav"),
                                     "scores": scores}})
            printed = StringIO()
            with patch("sys.argv", ["score_benchmark", str(root), "--threads", "1"]), redirect_stdout(printed):
                score_benchmark.main()
        self.assertIn("RAM n/a", printed.getvalue())


class PairedTests(unittest.TestCase):
    def test_category_comparison_keeps_single_prompt_uncertainty_unknown(self):
        row = {"id": "one", "text": "one", "set": "dev", "category": "numbers",
               "word_edits": 0, "word_count": 1, "char_edits": 0, "char_count": 3}
        category = compare_benchmark.compare_categories(
            [row], [row | {"word_edits": 1}], draws=20, seed=1337)["numbers"]
        self.assertEqual(category["prompts"], 1)
        self.assertEqual(category["metrics"]["wer"]["delta"], 1)
        self.assertIsNone(category["metrics"]["wer"]["interval_95"])

    def test_bootstrap_batches_match_single_matrix_including_zero_word_rows(self):
        counts = np.array([2, 5, 0, 0, 7, 1])
        changes = np.array([1, -2, 0, 0, 2, 0])
        expected = bootstrap_interval(changes, counts, draws=1003, seed=27)
        with patch("benchmarks.paired.MAX_DRAW_CELLS", 13):
            self.assertEqual(bootstrap_interval(changes, counts, draws=1003, seed=27), expected)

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

class PromptFileTests(unittest.TestCase):
    def test_incomplete_or_unselected_prompt_files_are_rejected(self):
        good = {"id": "a", "text": "hi", "set": "dev", "category": "short"}
        broken = [[], {"prompts": []}, {"prompts": ["text"]}, {"prompts": [good | {"set": "train"}]},
                  {"prompts": [good | {"text": " "}]}, {"prompts": [{"id": "a", "set": "dev"}]}]
        with TemporaryDirectory() as work:
            path = Path(work) / "prompts.json"
            for payload in broken:
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(payload=str(payload)[:50]), self.assertRaises(ValueError):
                    load_prompts(path, ["dev"])
            path.write_text(json.dumps({"prompts": [good]}), encoding="utf-8")
            self.assertEqual(load_prompts(path, ["dev"]), [good])
            with self.assertRaisesRegex(ValueError, "No prompts in sets"):
                load_prompts(path, ["final"])

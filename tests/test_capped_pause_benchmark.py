import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.common import load_prompts
from scripts import run_capped_pause_benchmark as benchmark

PROMPTS = Path("configs/capped_pause_replication.json")


class CappedPauseBenchmarkTests(unittest.TestCase):
    def test_fresh_suite_contains_questions_long_enough_to_exercise_guard(self):
        questions = benchmark.questions_and_narration(PROMPTS)
        prompts = load_prompts(PROMPTS, ["dev"])
        self.assertEqual(len(questions), 6)
        self.assertEqual(sum(row["category"] == "narration" for row in prompts), 10)
        long_questions = [row for row in prompts if row["id"] in questions and len(row["text"].split()) >= 20]
        self.assertGreaterEqual(len(long_questions), 4)
        for row in long_questions:
            left, right = row["text"].split(",", maxsplit=1)
            self.assertGreaterEqual(min(len(left.split()), len(right.split())), 6)

    def test_audio_guard_runs_before_expensive_recognition(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(benchmark, "run") as run,
            patch.object(benchmark, "compare_audio", return_value={"identical": False}),
        ):
            output = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Question audio changed"):
                benchmark.benchmark(Path("candidate.pt"), PROMPTS, output, 2)
            self.assertEqual([call.args[0] for call in run.call_args_list], ["scripts.synthesize_prompts"] * 2)
            self.assertFalse(json.loads((output / "questions.json").read_text(encoding="utf-8"))["identical"])

    def test_matching_questions_continue_to_paired_category_and_prompt_reports(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(benchmark, "run") as run,
            patch.object(benchmark, "compare_audio", return_value={"identical": True}) as compare_audio,
        ):
            output = Path(directory)
            folder = output / "capped"
            folder.mkdir()
            (folder / "synthesis.json").write_text(
                json.dumps({"pause_cap_frames": 12, "applied_pause_frames": {"cp-n01": 12}}), encoding="utf-8")
            benchmark.benchmark(Path("candidate.pt"), PROMPTS, output, 2)
            self.assertEqual(compare_audio.call_args.args[3], benchmark.questions_and_narration(PROMPTS))
            self.assertIn("--capped-narration-pause", run.call_args_list[1].args)
            self.assertEqual(run.call_args_list[2].args[0], "scripts.score_benchmark")
            self.assertIn("--by-category", run.call_args.args)
            self.assertIn("--by-prompt", run.call_args.args)

    def test_rejects_noops_question_insertions_and_over_cap_durations(self):
        for frames, message in (({}, "at least one"), ({"cp-q01": 12}, "protected question"),
                                ({"cp-n01": 13}, "frame range")):
            with self.subTest(frames=frames), self.assertRaisesRegex(ValueError, message):
                benchmark.verify_pause_frames({"pause_cap_frames": 12, "applied_pause_frames": frames}, ["cp-q01"])

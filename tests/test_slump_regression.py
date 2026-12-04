import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.common import load_prompts
from benchmarks.regression import check_word_budget
from scripts.check_slump_regression import check_report
from scripts.compare_benchmark import compare_prompts

RULES = Path("configs/slump_regression.json")
COUNTS = (16, 13, 12, 13, 17, 17, 11, 17, 12, 16, 27, 16)
BASELINE = {"ab-02": 2, "ab-03": 1, "ab-07": 2, "ab-11": 3}


class SlumpRegressionTests(unittest.TestCase):
    def setUp(self):
        self.rules = json.loads(RULES.read_text(encoding="utf-8"))
        self.prompts = load_prompts(Path(self.rules["prompts"]), [self.rules["set"]])
        self.rows = [item | {"word_count": count, "word_edits": BASELINE.get(item["id"], 0)}
                     for item, count in zip(self.prompts, COUNTS, strict=True)]

    def test_selected_checkpoint_establishes_an_eight_edit_budget(self):
        report = check_word_budget(self.rows, self.prompts, self.rules)
        self.assertTrue(report["passed"])
        self.assertEqual((report["word_edits"], report["word_count"]), (8, 187))
        self.assertEqual(report["focus"]["ab-02"]["word_edits"], 2)
        self.assertEqual(report["focus"]["ab-11"]["word_edits"], 3)

    def test_losing_the_question_or_narration_is_not_hidden_by_total_wer(self):
        for focus in ("ab-02", "ab-11"):
            with self.subTest(focus=focus):
                rows = [row | {"word_edits": row["word_edits"] + (row["id"] == focus) - (row["id"] == "ab-07")}
                        for row in self.rows]
                report = check_word_budget(rows, self.prompts, self.rules)
                self.assertEqual(report["word_edits"], 8)
                self.assertFalse(report["focus"][focus]["passed"])
                self.assertFalse(report["passed"])

    def test_total_budget_catches_regressions_outside_focus(self):
        self.rows[0]["word_edits"] = 1
        report = check_word_budget(self.rows, self.prompts, self.rules)
        self.assertTrue(all(item["passed"] for item in report["focus"].values()))
        self.assertFalse(report["passed"])

    def test_rejects_prompt_substitution_and_missing_rows(self):
        with self.assertRaisesRegex(ValueError, "missing="):
            check_word_budget(self.rows[:-1], self.prompts, self.rules)
        self.rows[1]["text"] = "An easier question?"
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            check_word_budget(self.rows, self.prompts, self.rules)

    def test_denominator_guard_catches_shift_between_focus_and_other_prompt(self):
        self.rows[0]["word_count"] -= 1
        self.rows[1]["word_count"] += 1
        with self.assertRaisesRegex(ValueError, "ab-02: normalized"):
            check_word_budget(self.rows, self.prompts, self.rules)

    def test_report_requires_the_pinned_scorer_and_selected_system(self):
        with TemporaryDirectory() as work:
            results = Path(work) / "word-results.csv"
            with results.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, [*self.rows[0], "system"])
                writer.writeheader()
                writer.writerows(row | {"system": "candidate"} for row in self.rows)
            summary = results.with_suffix(".json")
            summary.write_text(json.dumps({"scoring_protocol": {"version": 1, "words": "other"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "protocol"):
                check_report(results, "candidate", self.rules)
            summary.write_text(json.dumps({"scoring_protocol": self.rules["word_protocol"]}), encoding="utf-8")
            self.assertTrue(check_report(results, "candidate", self.rules)["passed"])
            with self.assertRaisesRegex(ValueError, "missing="):
                check_report(results, "different", self.rules)

    def test_prompt_report_exposes_where_equal_totals_hide_a_regression(self):
        candidate = [row | {"word_edits": row["word_edits"] + (row["id"] == "ab-11") - (row["id"] == "ab-02")}
                     for row in reversed(self.rows)]
        report = compare_prompts(self.rows, candidate)
        self.assertEqual((report[0]["id"], report[0]["word_edit_delta"]), ("ab-11", 1))
        self.assertEqual((report[-1]["id"], report[-1]["word_edit_delta"]), ("ab-02", -1))
        self.assertEqual(sum(row["word_edit_delta"] for row in report), 0)

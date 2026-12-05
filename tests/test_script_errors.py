"""Command-line mistakes should produce a short message, not a traceback."""

import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


class ScriptTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def file(self, name: str, content: str = "x") -> Path:
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def assert_cli_error(self, main, argv: list, message: str) -> None:
        errors = StringIO()
        with patch.object(sys, "argv", ["script", *map(str, argv)]), redirect_stderr(errors), \
                redirect_stdout(StringIO()), self.assertRaises(SystemExit) as stopped:
            main()
        self.assertEqual(stopped.exception.code, 2, errors.getvalue())
        self.assertIn(message, errors.getvalue())


class InferenceArgumentTests(ScriptTestCase):
    def test_adapter_mistakes_stop_before_any_model_loads(self):
        from scripts import inference

        common = ["--text", "hi", "--output", self.root / "out.wav", "--checkpoint", self.file("a.pt"),
                  "--vocoder-checkpoint", self.file("g"), "--vocoder-config", self.file("c.json")]
        self.assert_cli_error(inference.main, [*common, "--adapter-strength", "2"], "--adapter-strength")
        for flag in ("--mel-adapter", "--mel-postfilter"):
            self.assert_cli_error(inference.main, [*common, flag, self.root / "absent"], "missing")

    def test_a_damaged_checkpoint_is_reported_without_a_traceback(self):
        from scripts import inference

        self.assert_cli_error(inference.main, [
            "--text", "hi", "--output", self.root / "out.wav", "--checkpoint", self.file("bad.pt"),
            "--vocoder-checkpoint", self.file("g"), "--vocoder-config", self.file("c.json")], "bad.pt")

class SynthesizePromptsArgumentTests(ScriptTestCase):
    def arguments(self) -> list:
        return ["--checkpoint", self.file("a.pt"), "--system", "candidate", "--output", self.root / "bench",
                "--vocoder", self.file("g"), "--vocoder-config", self.file("c.json"),
                "--prompts", self.file("p.json")]

    def test_threads_and_missing_files_are_checked_first(self):
        from scripts import synthesize_prompts

        self.assert_cli_error(synthesize_prompts.main, [*self.arguments(), "--threads", "0"], "--threads")
        arguments = self.arguments()
        arguments[arguments.index("--vocoder") + 1] = self.root / "absent"
        self.assert_cli_error(synthesize_prompts.main, arguments, "Missing vocoder weights")

    def test_a_bad_or_used_system_label_is_rejected_before_synthesis(self):
        from scripts import synthesize_prompts

        arguments = self.arguments()
        (self.root / "bench" / "candidate").mkdir(parents=True)
        self.assert_cli_error(synthesize_prompts.main, arguments, "new benchmark directory")
        arguments[arguments.index("--system") + 1] = "../escape"
        self.assert_cli_error(synthesize_prompts.main, arguments, "Invalid benchmark label")

class ExportArgumentTests(ScriptTestCase):
    def test_a_missing_source_checkpoint_is_reported(self):
        from scripts import export_inference_checkpoint

        self.assert_cli_error(export_inference_checkpoint.main,
                              [self.root / "absent.pt", self.root / "out.pt"], "absent.pt")
        self.assertFalse((self.root / "out.pt").exists())

class CompareBenchmarkTests(ScriptTestCase):
    def test_missing_or_unrelated_csv_is_reported(self):
        from scripts import compare_benchmark

        options = ["--baseline", "a", "--candidates", "b"]
        self.assert_cli_error(compare_benchmark.main, [self.root / "absent.csv", *options], "Cannot read results")
        self.assert_cli_error(compare_benchmark.main, [self.file("other.csv", "x,y\n1,2\n"), *options],
                              "missing column")

    def test_report_folders_are_created(self):
        from scripts import compare_benchmark

        header = "system,id,set,category,text,word_edits,word_count,char_edits,char_count\n"
        rows = "".join(f"{system},one,dev,short,hi,0,1,0,2\n" for system in ("a", "b"))
        output = self.root / "reports" / "nested" / "paired.json"
        argv = ["compare", str(self.file("results.csv", header + rows)), "--baseline", "a",
                "--candidates", "b", "--sets", "dev", "--draws", "10", "--output", str(output)]
        with patch.object(sys, "argv", argv):
            compare_benchmark.main()
        self.assertTrue(output.is_file())


class ListeningABCommandTests(ScriptTestCase):
    def test_a_missing_kit_or_benchmark_is_reported(self):
        from scripts import listening_ab

        self.assert_cli_error(listening_ab.main, ["score", self.root / "absent"], "key.json")
        self.assert_cli_error(listening_ab.main, ["build", self.root / "absent", "--output", self.root / "kit",
                                                  "--systems", "a", "b"], "synthesis.json")


class PromptLeakageCommandTests(ScriptTestCase):
    def test_a_missing_dataset_is_reported(self):
        from scripts import check_prompt_leakage

        prompts = self.file("p.json", '{"prompts": [{"id": "a", "text": "hi", "set": "dev", "category": "x"}]}')
        self.assert_cli_error(check_prompt_leakage.main,
                              ["--prompts", prompts, "--dataset", self.root / "absent"], "metadata.csv")


class CompetitorCommandTests(ScriptTestCase):
    def test_missing_weights_point_to_the_setup_notes(self):
        from benchmarks import synth_competitor

        with patch.object(synth_competitor, "ROOT", self.root):
            for system in ("piper-ljspeech-medium", "kokoro-af_heart"):
                self.assert_cli_error(synth_competitor.main, ["--system", system, "--output", self.root / "b"],
                                      "benchmarks/README.md")


    def test_thread_count_must_be_positive(self):
        from benchmarks import synth_competitor

        self.assert_cli_error(synth_competitor.main, ["--system", "piper-ljspeech-medium", "--output",
                                                      self.root / "b", "--threads", "0"], "--threads")


class PreprocessCommandTests(ScriptTestCase):
    def test_a_missing_validation_list_is_reported(self):
        from scripts import preprocess

        self.assert_cli_error(preprocess.main, ["--dataset", self.root, "--alignments", self.root,
                                                "--output", self.root / "cache",
                                                "--validation-ids", self.root / "ids.txt"], "ids.txt")


class TrainCommandTests(ScriptTestCase):
    def test_bad_config_and_missing_cache_are_reported(self):
        from scripts import train

        self.assert_cli_error(train.main, ["--cache", self.root, "--config", self.file("c.yaml", "- x")],
                              "expected exactly the sections")
        config = Path(__file__).resolve().parents[1] / "configs" / "openspeech_0.1.yaml"
        self.assert_cli_error(train.main, ["--cache", self.root / "absent", "--config", config,
                                           "--output", self.root / "a.pt", "--log-dir", self.root / "logs"],
                              "manifest.json")


class FetchSubsetCommandTests(ScriptTestCase):
    def test_bounds_and_existing_output_are_reported_without_downloading(self):
        from scripts import fetch_ljspeech_subset

        with patch.object(fetch_ljspeech_subset, "urlopen", side_effect=AssertionError("downloaded")):
            self.assert_cli_error(fetch_ljspeech_subset.main, ["--count", "0"], "at most")
            self.assert_cli_error(fetch_ljspeech_subset.main, ["--output", self.root], "already exists")


class FetchVocoderCommandTests(ScriptTestCase):
    def test_a_network_failure_names_the_file_and_leaves_nothing_behind(self):
        from urllib.error import URLError

        from scripts import fetch_hifigan

        with patch.object(fetch_hifigan, "urlopen", side_effect=URLError("offline")):
            self.assert_cli_error(fetch_hifigan.main, ["--output", self.root], "Could not fetch generator_v2")
        self.assertEqual(list(self.root.iterdir()), [])


class ReconstructCommandTests(ScriptTestCase):
    def test_missing_inputs_are_named_before_audio_processing(self):
        from scripts import reconstruct_reference

        options = ["--vocoder-checkpoint", self.file("g"), "--vocoder-config", self.file("c.json")]
        self.assert_cli_error(reconstruct_reference.main, [self.root / "absent.wav", *options],
                              "Missing reference audio")


class TrainingThroughputTests(ScriptTestCase):
    def test_too_few_timed_batches_are_rejected(self):
        from types import SimpleNamespace

        import torch

        from openspeech.config import load_config
        from scripts import benchmark_training

        self.assert_cli_error(benchmark_training.main, ["--cache", self.root, "--output", self.root / "o.json",
                                                        "--updates", "0"], "--updates")
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "openspeech_0.1.yaml")
        train_set = SimpleNamespace(vocabulary=SimpleNamespace(symbols=["<pad>", "<sil>"]))
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with self.assertRaisesRegex(ValueError, "at least 3 batches"):
            benchmark_training.run(train_set, [100, 100], config, threads, "bucket", 1000, 4)

class PlaygroundArgumentTests(ScriptTestCase):
    def test_impossible_settings_are_rejected_at_startup(self):
        from playground import server

        for flag, value in (("--threads", "0"), ("--min-free-mib", "-1"), ("--idle-unload-minutes", "0"),
                            ("--port", "70000")):
            with self.subTest(flag=flag):
                self.assert_cli_error(server.main, [flag, value], flag)

    def test_a_busy_port_is_reported(self):
        import socket

        from playground import server

        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            argv = ["--port", busy.getsockname()[1], "--checkpoint", self.file("a.pt"),
                    "--vocoder", self.file("g"), "--vocoder-config", self.file("c.json")]
            with patch.object(server.psutil, "Process"):  # do not lower this test run's priority
                self.assert_cli_error(server.main, argv, "already running")


if __name__ == "__main__":
    unittest.main()

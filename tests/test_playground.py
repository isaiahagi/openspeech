"""Playground safety checks that need no model weights."""

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from playground import server


class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=server.ROOT / "checkpoints")) if (server.ROOT / "checkpoints").is_dir() \
            else Path(tempfile.mkdtemp(dir=server.ROOT))
        (self.root / "run").mkdir()
        (self.root / "run" / "step-00010.pt").write_bytes(b"x")
        (self.root / "run" / "selected.json").write_text(
            '{"selected": "%s"}' % (self.root / "run" / "step-00010.pt").relative_to(server.ROOT).as_posix())
        self.engine = server.Engine(argparse.Namespace(checkpoint_root=self.root.resolve(), min_free_mib=1024))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.root)

    def test_discovers_new_checkpoints_and_selection(self):
        items = self.engine.checkpoints()
        self.assertEqual([(i["name"], i["selected"]) for i in items], [("step-00010", True)])
        (self.root / "run" / "step-00020.pt").write_bytes(b"x")
        self.assertEqual(len(self.engine.checkpoints()), 2)  # no restart needed

    def test_rejects_paths_outside_checkpoint_root(self):
        for bad in ("README.md", "../README.md", str(self.root.relative_to(server.ROOT) / "run" / "missing.pt")):
            with self.assertRaises(ValueError):
                self.engine.resolve(bad)
        self.engine.resolve((self.root / "run" / "step-00010.pt").relative_to(server.ROOT).as_posix())

    def test_memory_gate(self):
        with mock.patch.object(server, "available_mib", return_value=1500):
            with self.assertRaises(server.MemoryTooLow):
                self.engine.require(server.LOAD_ESTIMATE_MIB, "load")
            self.engine.require(server.GENERATE_ESTIMATE_MIB, "generate")

    def test_malformed_selection_files_are_ignored(self):
        marker = self.root / "run" / "selected.json"
        for content in ("[1]", '{"selected": 5}', "null", "{", '{"other": 1}'):
            marker.write_text(content, encoding="utf-8")
            with self.subTest(content=content):
                self.assertEqual(self.engine.selected_paths(), set())
                self.assertEqual(server.default_checkpoint(self.root), (self.root / "latest.pt").resolve())


class ScanRaceTests(unittest.TestCase):
    def test_a_checkpoint_removed_during_the_scan_is_skipped(self):
        gone = server.ROOT / "checkpoints" / "run" / "removed-meanwhile.pt"
        root = mock.Mock(rglob=lambda pattern: [gone] if pattern == "*.pt" else [])
        self.assertEqual(server.Engine(argparse.Namespace(checkpoint_root=root)).checkpoints(), [])


class ConcurrentUnloadTests(unittest.TestCase):
    def test_an_unload_while_the_wav_is_encoded_does_not_break_the_response(self):
        engine = server.Engine(argparse.Namespace(min_free_mib=0))
        engine.model = lambda ids, lengths: {"mel": torch.zeros(1, 4, 80)}
        engine.vocoder = SimpleNamespace(synthesize=lambda mel: torch.zeros(1024))
        engine.audio = SimpleNamespace(sample_rate=22050)
        engine.config = SimpleNamespace(max_phonemes=16)
        engine.info = {"path": "checkpoints/run/step.pt"}
        write = server.sf.write

        def unload_then_write(*args, **kwargs):
            engine._unload("manual")
            write(*args, **kwargs)

        with mock.patch.object(server.sf, "write", unload_then_write), \
                mock.patch("scripts.inference.prepare_input", return_value=[1, 2, 1]):
            audio, meta = engine.synthesize("hello")
        self.assertEqual((audio[:4], meta["checkpoint"]), (b"RIFF", "checkpoints/run/step.pt"))


class OutsideRepositoryTests(unittest.TestCase):
    def test_a_checkpoint_root_outside_the_repository_works(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "run").mkdir()
            checkpoint = root / "run" / "step-00001.pt"
            checkpoint.write_bytes(b"x")
            engine = server.Engine(argparse.Namespace(
                checkpoint_root=root, default_checkpoint_path=checkpoint, min_free_mib=0,
                threads=1, idle_unload_minutes=5))
            listed = engine.checkpoints()[0]["path"]
            self.assertEqual(engine.resolve(listed), checkpoint)
            self.assertEqual(engine.status()["default_checkpoint"], listed)


if __name__ == "__main__":
    unittest.main()

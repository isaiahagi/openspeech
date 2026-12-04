import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from openspeech.config import AudioConfig, Config, DataConfig, ModelConfig, TrainingConfig
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import load_checkpoint, save_checkpoint
from scripts.export_inference_checkpoint import export


class CheckpointExportTests(unittest.TestCase):
    def test_export_is_portable_and_preserves_source(self):
        config = Config(audio=AudioConfig(), model=ModelConfig(hidden=16, heads=2, encoder_layers=1,
                                                               decoder_layers=1, ff_hidden=32,
                                                               predictor_hidden=16),
                        data=DataConfig(), training=TrainingConfig())
        vocabulary = ["<pad>", "<sil>", "a", "b"]
        model = OpenSpeech(config.model, len(vocabulary), config.audio.n_mels)
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / "training.pt", Path(directory) / "inference.pt"
            save_checkpoint(source, {"kind": "quality", "updates": 1, "model": model.state_dict(),
                                     "config": config.to_dict(), "vocabulary": vocabulary,
                                     "optimizer": {}, "training_ids": ["train-sample"],
                                     "initialized_from": {"checkpoint": str(source), "updates": 9}})
            original = source.read_bytes()
            with self.assertRaisesRegex(ValueError, "different"):
                export(source, source, overwrite=True)
            export(source, output)
            slim = load_checkpoint(output)
            self.assertTrue(slim["inference_only"])
            self.assertEqual(slim["initialized_from"], {"updates": 9})
            self.assertNotIn("path", slim["exported_from"])
            self.assertNotIn("optimizer", slim)
            self.assertNotIn("training_ids", slim)
            self.assertEqual(source.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                export(source, output)

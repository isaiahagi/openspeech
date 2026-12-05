import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from openspeech.vocoder.mel_postfilter import FORMAT, MelPostfilter


class MelPostfilterTests(unittest.TestCase):
    def test_identity_init_bounded_correction_and_checkpoint_match(self):
        mel = torch.full((7, 4), -5.0)
        model = MelPostfilter(4)
        self.assertTrue(torch.equal(model(mel), mel))
        with torch.no_grad():
            model.correction.bias.fill_(100)
        torch.testing.assert_close(model(mel), mel + 1.25)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"format": FORMAT, "bins": 4, "checkpoint_sha256": "same",
                        "model": model.state_dict()}, path)
            loaded = MelPostfilter.load(path, 4, "same")
            torch.testing.assert_close(loaded(mel), model(mel))
            with self.assertRaisesRegex(ValueError, "not compatible"):
                MelPostfilter.load(path, 4, "different")
            header = {"format": FORMAT, "bins": 4, "checkpoint_sha256": "same"}
            for broken in (header, header | {"model": 3}, header | {"model": MelPostfilter(5).state_dict()}):
                torch.save(broken, path)
                with self.assertRaisesRegex(ValueError, "weights"):
                    MelPostfilter.load(path, 4, "same")

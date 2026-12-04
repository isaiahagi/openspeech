import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from openspeech.config import AudioConfig
from openspeech.vocoder.hifigan import GENERATOR_ARCHITECTURE, MEL_KEYS, HiFiGAN, HiFiGANGenerator


class VocoderTests(unittest.TestCase):
    def test_v2_loads_and_preserves_hop(self):
        audio = AudioConfig()
        config = {MEL_KEYS[key]: value for key, value in audio.mel_signature().items()}
        config.update(GENERATOR_ARCHITECTURE, upsample_initial_channel=128)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with TemporaryDirectory() as work:
                checkpoint = Path(work) / "generator"
                config_path = Path(work) / "config.json"
                config_path.write_text(json.dumps(config), encoding="utf-8")
                torch.save({"generator": HiFiGANGenerator(config).state_dict()}, checkpoint)
                vocoder = HiFiGAN(checkpoint, config_path, audio)
                wave = vocoder.synthesize(torch.zeros(3, audio.n_mels))
                self.assertEqual(vocoder.variant, "V2")
                self.assertEqual(wave.shape, (3 * audio.hop_length,))
                self.assertTrue(torch.isfinite(wave).all())
                config_path.write_text(json.dumps(config | {"upsample_initial_channel": 256}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "V1 or V2"):
                    HiFiGAN(checkpoint, config_path, audio)
        finally:
            torch.set_num_threads(previous_threads)

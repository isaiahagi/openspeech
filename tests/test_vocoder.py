import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from openspeech.config import AudioConfig
from openspeech.vocoder.hifigan import GENERATOR_ARCHITECTURE, MEL_KEYS, V3_ARCHITECTURE, HiFiGAN, HiFiGANGenerator


class VocoderTests(unittest.TestCase):
    def check_generator(self, architecture, channels, variant):
        audio = AudioConfig()
        config = {MEL_KEYS[key]: value for key, value in audio.mel_signature().items()}
        config.update(architecture, upsample_initial_channel=channels)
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
                self.assertEqual(vocoder.variant, variant)
                self.assertEqual(wave.shape, (3 * audio.hop_length,))
                self.assertTrue(torch.isfinite(wave).all())
                config_path.write_text(json.dumps(config | {"upsample_initial_channel": 64}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "V1, V2 or V3"):
                    HiFiGAN(checkpoint, config_path, audio)
        finally:
            torch.set_num_threads(previous_threads)

    def test_v2_loads_and_preserves_hop(self):
        self.check_generator(GENERATOR_ARCHITECTURE, 128, "V2")

    def test_v3_loads_and_preserves_hop(self):
        self.check_generator(V3_ARCHITECTURE, 256, "V3")

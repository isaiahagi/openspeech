import tempfile
import unittest
from pathlib import Path

import yaml

from openspeech.config import AudioConfig, ModelConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


class LoadConfigTests(unittest.TestCase):
    def load(self, text: str):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text(text, encoding="utf-8")
            return load_config(path)

    def valid(self) -> dict:
        return yaml.safe_load((ROOT / "configs/openspeech_0.1.yaml").read_text(encoding="utf-8"))

    def test_missing_extra_or_scalar_sections_are_value_errors(self):
        missing = self.valid()
        del missing["audio"]
        scalar = self.valid() | {"model": 3}
        for broken in ("", "- a list", yaml.safe_dump(missing),
                       yaml.safe_dump(self.valid() | {"extra": {}}), yaml.safe_dump(scalar)):
            with self.subTest(broken=broken[:30]), self.assertRaises(ValueError):
                self.load(broken)

    def test_unknown_setting_names_the_section(self):
        values = self.valid()
        values["training"]["learning_rat"] = 1
        with self.assertRaisesRegex(ValueError, "'training'"):
            self.load(yaml.safe_dump(values))


class ShippedConfigTests(unittest.TestCase):
    def test_every_config_in_the_repository_loads(self):
        paths = sorted((ROOT / "configs").glob("*.yaml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(config=path.name):
                self.assertEqual(load_config(path).audio.sample_rate, 22050)

    def test_out_of_range_values_are_rejected(self):
        for kwargs in ({"sample_rate": 16000}, {"hop_length": 0}, {"fmax": 20000.0}, {"silence_rms": 0.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AudioConfig(**kwargs)
        for kwargs in ({"hidden": 255}, {"heads": 0}, {"dropout": 1.0}, {"max_phone_frames": 99999}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ModelConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()

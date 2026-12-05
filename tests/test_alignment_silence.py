import tempfile
import unittest
from pathlib import Path

from openspeech.config import AudioConfig
from openspeech.data.alignment import aligned_durations
from openspeech.data.ctc import write_textgrid

AUDIO = AudioConfig()
FRAMES = 40
SAMPLES = FRAMES * AUDIO.hop_length
SECONDS = SAMPLES / AUDIO.sample_rate


class SilenceHandlingTests(unittest.TestCase):
    def durations(self, intervals: list, expected: list):
        with tempfile.TemporaryDirectory() as folder:
            grid = Path(folder) / "clip.TextGrid"
            write_textgrid(grid, intervals, SECONDS, "phones")
            return aligned_durations(grid, "phones", expected, SAMPLES, FRAMES, AUDIO)

    def test_unlabeled_gaps_and_silence_aliases_become_silence(self):
        quarter = SECONDS / 4
        phones, counts = self.durations(
            [(quarter, 2 * quarter, "a"), (2 * quarter, 3 * quarter, "sp"), (3 * quarter, SECONDS, "b")],
            ["a", "b"])
        self.assertEqual(phones, ["<sil>", "a", "<sil>", "b"])
        self.assertEqual(counts.tolist(), [10, 10, 10, 10])

    def test_silence_shorter_than_a_frame_is_dropped(self):
        half = SECONDS / 2
        phones, counts = self.durations(
            [(0.0, half, "a"), (half, half + 0.002, "sil"), (half + 0.002, SECONDS, "b")], ["a", "b"])
        self.assertEqual(phones, ["a", "b"])
        self.assertEqual(counts.tolist(), [20, 20])


if __name__ == "__main__":
    unittest.main()

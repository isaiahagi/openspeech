import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from benchmarks.common import SynthesisRecorder
from scripts import make_listening_test


class ListeningKitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        recorder = SynthesisRecorder(self.root / "bench", "voice", {})
        recorder.add({"id": "show-1", "text": "Hello </script>", "set": "showcase", "category": "short"},
                     np.full(2205, 0.2), 22050, 0.1)
        recorder.finish(0.1)

    def build(self, *extra: str) -> Path:
        output = self.root / "kit-out"
        argv = ["make_listening_test", str(self.root / "bench"), "--output", str(output), *extra]
        with patch("sys.argv", argv), redirect_stdout(StringIO()):
            make_listening_test.main()
        return output

    def test_anchor_metadata_may_have_a_byte_order_mark_and_blank_lines(self):
        anchors = self.root / "LJSpeech"
        (anchors / "wavs").mkdir(parents=True)
        for clip in make_listening_test.ANCHORS:
            sf.write(anchors / "wavs" / f"{clip}.wav", np.full(2205, 0.1), 22050)
        rows = "".join(f"{clip}|raw|spoken {clip}\n\n" for clip in make_listening_test.ANCHORS)
        (anchors / "metadata.csv").write_text(rows, encoding="utf-8-sig")
        output = self.build("--systems", "voice", "--anchors", str(anchors))
        key = json.loads((output / "key.json").read_text(encoding="utf-8"))
        self.assertEqual(len(key["clips"]), 1 + len(make_listening_test.ANCHORS))


    def test_an_unknown_system_is_named(self):
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            self.build("--systems", "typo")
        self.assertIn("typo: no synthesis.json", errors.getvalue())
        self.assertFalse((self.root / "kit-out").exists())


    def test_each_rating_scale_is_a_labelled_group(self):
        page = (self.build("--systems", "voice") / "kit" / "index.html").read_text(encoding="utf-8")
        self.assertIn('<fieldset class="row"><legend', page)
        self.assertNotIn("Hello </script>", page)  # prompt text cannot close the script element


if __name__ == "__main__":
    unittest.main()

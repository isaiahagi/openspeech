import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from scripts import fetch_hifigan


class DownloadVerificationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "generator"
        self.digest = hashlib.sha256(b"weights").hexdigest()

    def fetch(self, payload: bytes):
        with patch.object(fetch_hifigan, "urlopen", return_value=BytesIO(payload)) as opened:
            fetch_hifigan.fetch(self.path, "file-id", self.digest)
        return opened

    def test_only_bytes_matching_the_pinned_hash_are_published(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.fetch(b"tampered")
        self.assertEqual(list(self.path.parent.iterdir()), [])
        self.fetch(b"weights")
        self.assertEqual(self.path.read_bytes(), b"weights")

    def test_existing_files_are_verified_and_never_overwritten(self):
        self.path.write_bytes(b"weights")
        self.assertEqual(self.fetch(b"unused").call_count, 0)
        self.path.write_bytes(b"something else")
        with self.assertRaisesRegex(ValueError, "wrong SHA-256"):
            self.fetch(b"weights")
        self.assertEqual(self.path.read_bytes(), b"something else")

    def test_pinned_hashes_are_complete(self):
        for name, (_, digest) in fetch_hifigan.ARTIFACTS.items():
            with self.subTest(name=name):
                self.assertRegex(digest, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()

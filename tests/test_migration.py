import unittest

import torch

from openspeech.config import ModelConfig
from openspeech.models import OpenSpeech
from openspeech.training.migrate import migrate_state, verify_migration

TINY = ModelConfig(hidden=16, heads=2, encoder_layers=1, decoder_layers=1, ff_hidden=32, predictor_hidden=16)


class MigrationGuardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocabulary = ["<pad>", "<sil>", "a", "b", "c"]
        self.source = OpenSpeech(TINY, len(self.vocabulary), 4)

    def test_new_symbols_start_at_the_mean_learned_phone(self):
        weights = self.source.state_dict()["embedding.weight"]
        migrated, added = migrate_state(self.source.state_dict(), self.vocabulary, self.vocabulary + ["z"])
        self.assertEqual(added, ["z"])
        torch.testing.assert_close(migrated["embedding.weight"][-1], weights[2:].mean(dim=0))

    def test_a_scrambled_row_fails_verification(self):
        target = OpenSpeech(TINY, len(self.vocabulary), 4)
        state = self.source.state_dict()
        state["embedding.weight"] = state["embedding.weight"].clone()
        state["embedding.weight"][2] += 5
        target.load_state_dict(state)
        with self.assertRaisesRegex(ValueError, "Migrated model changed"):
            verify_migration(self.source, target, self.vocabulary, self.vocabulary)

    def test_verification_needs_enough_shared_symbols(self):
        with self.assertRaisesRegex(ValueError, "Too few"):
            verify_migration(self.source, self.source, self.vocabulary, ["<pad>", "<sil>", "x"])


if __name__ == "__main__":
    unittest.main()

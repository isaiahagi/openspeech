import unittest

from scripts.score_listening import bootstrap, read_ratings


class ListeningTests(unittest.TestCase):
    def test_each_listener_must_rate_each_clip_once(self):
        key = {"clips": {"a": {}, "b": {}}, "dimensions": ["clarity"]}
        rating = {"token": "a", "clarity": 4}
        other = {"token": "b", "clarity": 3}
        self.assertEqual(read_ratings({"ratings": [rating, other]}, key),
                         {"a": {"clarity": 4}, "b": {"clarity": 3}})
        for rows in ([rating], [rating, rating], [rating, other | {"clarity": 3.5}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read_ratings({"ratings": rows}, key)

    def test_listener_bootstrap_needs_more_than_one_person(self):
        self.assertIsNone(bootstrap([5.0], seed=2026))
        self.assertEqual(bootstrap([4.0, 4.0], seed=2026), [4.0, 4.0])

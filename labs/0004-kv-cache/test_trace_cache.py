import unittest

from trace_cache import STATES, attend, cache_bytes, cached_attention, replay_attention


class AttentionTests(unittest.TestCase):
    def test_paths_match_the_worked_example(self):
        for run in (replay_attention, cached_attention):
            with self.subTest(path=run.__name__):
                trace = run(STATES)
                self.assertEqual(len(trace.outputs), 4)
                for actual, expected in zip(trace.outputs, (2, 6, 4, 6)):
                    self.assertAlmostEqual(actual, expected)

    def test_only_cached_projections_are_linear(self):
        replay = replay_attention(STATES)
        cached = cached_attention(STATES)
        self.assertEqual((replay.projected_pairs, cached.projected_pairs), (10, 4))
        self.assertEqual((replay.scored_positions, cached.scored_positions), (10, 10))

    def test_causal_attention_includes_current_token_and_excludes_future(self):
        for run in (replay_attention, cached_attention):
            with self.subTest(path=run.__name__):
                self.assertEqual(run(STATES[:1]).outputs, [2])
                self.assertEqual(run(STATES[:2]).outputs, run(STATES).outputs[:2])

    def test_new_sequence_starts_empty(self):
        cached_attention(STATES)
        self.assertEqual(cached_attention(()).scored_positions, 0)
        trace = cached_attention(((1, 0, 99),))
        self.assertEqual((trace.outputs, trace.projected_pairs, trace.scored_positions), ([99], 1, 1))

    def test_softmax_stays_finite_for_large_scores(self):
        self.assertAlmostEqual(attend(1, [(1000, 2), (1000, 8)]), 5)

    def test_stories_cache_size(self):
        self.assertEqual(cache_bytes(6, 6, 48, 256, 4), 3_538_944)


if __name__ == "__main__":
    unittest.main()

import unittest

from topk_rho_hurdle_policy import propose


class ProposalTests(unittest.TestCase):
    def test_invalid_features_route_to_baseline_without_model_access(self):
        for features in [[1, 0, 0, float('nan'), 1, 0, 3], [1, 0, 0, float('inf'), 1, 0, 3],
                         ['bad']*7, [1, 2], None, [0, 0, 0, 0, 1, 0, 3]]:
            self.assertFalse(propose({}, features)['use_model'])

    def test_small_and_unknown_blocks_route_to_baseline(self):
        bundle = dict(thresholds={0: .5})
        self.assertEqual(propose(bundle, [2, 0, .5, .5, .9, .1, 3])['reason'], 'small_block')
        for rate in [3, .5]:
            self.assertEqual(propose(bundle, [100, rate, .5, .5, .9, .1, 3])['reason'], 'unknown_rate')


if __name__ == '__main__':
    unittest.main()

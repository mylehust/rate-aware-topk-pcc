import unittest

from topk_rho_search import guarded_search, psnr_delta, psnr_hit, search


class SearchTests(unittest.TestCase):
    def test_exact_prediction_uses_one_call(self):
        result = search(lambda k: (40 + (k-300)/100, 40 - (k-300)/100), 100, 2000, 3.)
        self.assertEqual(result['evals'], 1)
        self.assertTrue(result['first_accepted'])
        self.assertFalse(result['fallback'])

    def test_wrong_prediction_refines_in_both_directions(self):
        for start in [1., 9.]:
            result = search(lambda k: (40 + (k-300)/100, 40 - (k-300)/100), 100, 2000, start)
            self.assertTrue(result['fallback'])
            self.assertLessEqual(abs(result['gap']), .025)
            self.assertGreaterEqual(result['psnr_sym'], 39.9875)

    def test_cap_accepts_boundary_and_wrong_cap_falls_back(self):
        at_cap = search(lambda k: (30 + k/1000, 40.), 100, 2000, 10.)
        self.assertEqual(at_cap['evals'], 1)
        self.assertTrue(at_cap['first_accepted'])
        wrong = search(lambda k: (40 + (k-300)/100, 40 - (k-300)/100), 100, 2000, 10.)
        self.assertTrue(wrong['fallback'])
        self.assertFalse(wrong['first_accepted'])

    def test_candidate_limit_terminates_without_repeated_evaluations(self):
        calls = []
        def metric(k):
            calls.append(k)
            return 30., 40.
        result = search(metric, 100, 150)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertLessEqual(max(calls), 150)
        self.assertEqual(result['evals'], len(calls))

    def test_rho1_accepted_skips_model_entirely(self):
        def should_not_run():
            raise AssertionError('Model should not run')
        result = guarded_search(lambda k: (40., 40.), 100, 2000, should_not_run)
        self.assertEqual(result['evals'], 1)
        self.assertEqual(result['reason'], 'rho1_accepted')

    def test_bounded_search_cost_and_fallback_quality(self):
        import math
        # Include nonmonotonic curves, poor proposals, and candidate saturation.
        for candidates in [50, 150, 2000]:
            for target in [.2, 1.1, 2.3, 5.1, 10, 15]:
                for start in [.1, .95, 1.05, 3., 10.]:
                    for ripple in [0., .4]:
                        def metric(k):
                            offset = k/100-target+ripple*math.sin(k/37)
                            return 40+offset, 40-offset
                        base = search(metric, 100, candidates)
                        actual_calls = []
                        def tracked(k):
                            actual_calls.append(k)
                            return metric(k)
                        result = guarded_search(tracked, 100, candidates,
                                                lambda: dict(use_model=True, rho=start))
                        self.assertLessEqual(result['evals'], base['evals']+1)
                        self.assertEqual(result['evals'], len(actual_calls))
                        self.assertEqual(len(actual_calls), len(set(actual_calls)))
                        if result['fallback']:
                            self.assertGreaterEqual(result['psnr_sym'], base['psnr_sym'])

    def test_invalid_prediction_and_gate_use_baseline(self):
        metric = lambda k: (40+(k-300)/100, 40-(k-300)/100)
        base = search(metric, 100, 2000)
        for proposal in [dict(use_model=False, reason='invalid_features'),
                         dict(use_model=True, rho=float('nan'))]:
            result = guarded_search(metric, 100, 2000, lambda: proposal)
            self.assertEqual(result['evals'], base['evals'])
            self.assertEqual(result['k'], base['k'])

    def test_snap_is_two_sided(self):
        metric = lambda k: (40+(k-300)/100, 40-(k-300)/100)
        for rho, expected in [(.95, True), (1.05, True), (3., False)]:
            result = guarded_search(metric, 100, 2000, lambda: dict(use_model=True, rho=rho))
            self.assertEqual(result['snapped'], expected)

    def test_empty_block_does_not_run_model_or_metric(self):
        def fail(*args):
            raise AssertionError('Empty blocks should be skipped')
        self.assertEqual(guarded_search(fail, 0, 0, fail)['evals'], 0)

    def test_exact_reconstruction_has_zero_gap_and_is_a_hit(self):
        metric = lambda k: (float('inf'), float('inf'))
        base = search(metric, 100, 2000)
        self.assertEqual(base['evals'], 1)
        self.assertEqual(base['gap'], 0.)
        result = guarded_search(metric, 100, 2000, lambda: self.fail('No inference expected'))
        self.assertEqual(result['evals'], 1)
        self.assertTrue(psnr_hit(result['psnr_sym'], base['psnr_sym']))
        self.assertEqual(psnr_delta(result['psnr_sym'], base['psnr_sym']), 0.)


if __name__ == '__main__':
    unittest.main()

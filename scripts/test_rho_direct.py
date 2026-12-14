import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from rho_direct import FEATURES, features_from_scores, predict_rho, validate_bundle


class Regressor:
    n_jobs = -1
    def predict(self, x):
        return np.array([np.log(2.5)])


class Classifier:
    n_jobs = -1
    classes_ = np.array([False, True])
    def predict_proba(self, x):
        return np.array([[.2, .8]])


class DirectRhoTests(unittest.TestCase):
    def setUp(self):
        self.bundle = dict(features=FEATURES, regressor=Regressor(), classifier=Classifier(), thresholds={2: .9})
        self.values = features_from_scores([.2, .5, .9], 100, 2)

    def test_bundle_threshold_routes_to_log_regressor(self):
        result = predict_rho(self.bundle, self.values, 100, 2000)
        self.assertEqual(result['branch'], 'regressor')
        self.assertEqual(result['k'], 250)

    def test_cap_branch_does_not_call_regressor(self):
        def fail(x):
            self.fail('Cap must bypass regressor')
        self.bundle['regressor'] = SimpleNamespace(predict=fail)
        result = predict_rho(self.bundle, self.values, 100, 2000, cap_threshold=.5)
        self.assertEqual(result['k'], 1000)

    def test_regressor_mode_does_not_call_classifier(self):
        self.bundle['classifier'] = None
        self.assertEqual(predict_rho(self.bundle, self.values, 100, 2000, mode='regressor')['k'], 250)

    def test_clipping_and_invalid_inputs_never_search(self):
        result = predict_rho(self.bundle, self.values, 100, 50, cap_threshold=.5)
        self.assertEqual(result['k'], 50)
        invalid = np.full(7, np.nan)
        result = predict_rho(self.bundle, invalid, 100, 2000)
        self.assertEqual(result['k'], 100)
        self.assertEqual(result['branch'], 'invalid_features_rho1')
        self.assertEqual(predict_rho(self.bundle, invalid, 0, 0)['k'], 0)

    def test_inference_workers_do_not_change_model_parameters(self):
        validate_bundle(self.bundle)
        self.assertEqual(self.bundle['classifier'].n_jobs, 1)
        self.assertEqual(self.bundle['regressor'].n_jobs, 1)


if __name__ == '__main__':
    unittest.main()

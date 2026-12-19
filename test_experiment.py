"""Small independent checks of the scratch estimator and preprocessing."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from experiment import (DATA, SEED, ScratchMultinomialNB,
                        load_sms_data, normalize_sms_text, canonicalize_text)


class ScratchTests(unittest.TestCase):
    def test_hand_calculation(self):
        X = csr_matrix([[2, 0], [1, 0], [0, 3], [0, 2]])
        y = np.array([0, 0, 1, 1])
        model = ScratchMultinomialNB(1.0).fit(X, y)
        np.testing.assert_allclose(np.exp(model.feature_log_prob_),
                                   [[4/5, 1/5], [1/7, 6/7]])
        probs = model.predict_proba(csr_matrix([[1, 0], [0, 1], [0, 0]]))
        np.testing.assert_allclose(probs[0], [28/33, 5/33])
        np.testing.assert_allclose(probs[2], [.5, .5])
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(csr_matrix([[1, 0], [0, 1]])), [0, 1])

    def test_sklearn_parity_on_fractional_features(self):
        X = csr_matrix([[.7, .2, 0], [.1, 0, .4], [0, .5, .7], [0, .8, .9], [1, 0, 0]])
        y = np.array([0, 0, 1, 1, 0])
        for alpha in [.1, .5, 1, 2]:
            a, b = ScratchMultinomialNB(alpha).fit(X, y), MultinomialNB(alpha=alpha).fit(X, y)
            np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X), atol=1e-12)
            np.testing.assert_array_equal(a.predict(X), b.predict(X))

    def test_normalization(self):
        self.assertEqual(canonicalize_text("  Ａ BC   DEF\t"), "a bc def")
        text = normalize_sms_text("See https://example.com call 1234567890 for 5")
        self.assertIn("urltoken", text)
        self.assertIn("phonetoken", text)
        self.assertIn("numtoken", text)

    def test_dataset_and_split(self):
        raw, clean, conflicts = load_sms_data(DATA)
        self.assertEqual(len(raw), 5574)
        self.assertEqual(len(clean), 5159)
        self.assertEqual(conflicts, 0)
        train, test = train_test_split(clean, test_size=.2, random_state=SEED, stratify=clean.y)
        self.assertEqual(len(train), 4127)
        self.assertEqual(len(test), 1032)
        self.assertEqual(int(test.y.sum()), 128)
        self.assertFalse(set(train.key).intersection(test.key))


if __name__ == "__main__":
    unittest.main()

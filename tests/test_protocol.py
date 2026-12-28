"""Only generated arrays are used in these tests."""

import unittest
from types import SimpleNamespace

import numpy as np

from direct_arcspd import consensus, kernel, representation
from direct_arcspd.prediction import inner, splits
from direct_arcspd.sampling import conditions, indices, windows
from experiments.identification import accuracy
from experiments.predict import predict
from experiments.statistics import family, scores


class Protocol(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.data = SimpleNamespace(
            name="hcp",
            n=40,
            y=self.rng.normal(size=(40, 3)),
            groups=np.repeat(np.arange(20), 2),
            cov=self.rng.normal(size=(40, 2)),
        )

    def test_views(self):
        x = self.rng.normal(size=(4, 1200, 6))
        for scale, n in [(None, 40), (256, 12), (1200, 4)]:
            m, w = consensus(x, scale=scale)
            self.assertEqual(len(w), n)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertGreater(np.linalg.eigvalsh(m).min(), 0)
        self.assertEqual(sorted(set(n for _, n in windows(300))), [64, 128, 192, 300])
        for ext in (True, False):
            self.assertEqual(sum(map(len, conditions(ext).values())), 18)

    def test_mask(self):
        x = self.rng.normal(size=(1200, 8))
        for key in ("random_2", "short_0", "block_1", "down_0"):
            y = x.copy()
            y[np.setdiff1d(np.arange(len(x)), indices(len(x), key))] = 1000
            np.testing.assert_array_equal(
                representation(x, label=key), representation(y, label=key)
            )
        self.assertEqual(accuracy(np.eye(6)), 1)

    def test_nested(self):
        d = self.data
        for _, _, i, j in splits(d):
            for a, b in [(i, j), *inner(d, i, 5)]:
                self.assertFalse(set(d.groups[a]) & set(d.groups[b]))
        X = {"full": self.rng.normal(size=(40, 10)).astype("f")}
        X["repeat"] = X["full"].copy()
        np.testing.assert_allclose(np.diag(kernel(X["full"])), 1, atol=1e-6)
        for m in ("Full", "FC", "RBF", "Linear", "Tangent", "CorrKRR"):
            p, _ = predict(d, X, m, repeats=1)
            np.testing.assert_allclose(p[:, 0], p[:, 1], atol=1e-4)
        a = scores(d.y, np.tile(p, (5, 1, 1, 1)), {"a": [0], "b": [1]}, family(d))
        np.testing.assert_allclose(a[:, 0], a[:, 1], atol=1e-4)


if __name__ == "__main__":
    unittest.main()

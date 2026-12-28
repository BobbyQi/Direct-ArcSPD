"""Synthetic smoke test. No study observations or performance estimates."""

import numpy as np

from direct_arcspd import fit_krr, fit_svc, kernel, representation


def main():
    rng = np.random.default_rng(17)
    x = np.stack([representation(rng.normal(size=(2, 300, 12))) for _ in range(12)])
    k = kernel(x[:10])
    q = kernel(x[10:], x[:10])
    y = rng.normal(size=10)
    pred = fit_krr(k, y, 1.0)(q)
    labels = fit_svc(k, np.arange(10) % 2, 1.0).predict(q)
    assert x.shape == (12, 78) and np.isfinite(pred).all()
    print("Synthetic profiles", x.shape, "KRR", pred.ravel(), "SVC", labels)


if __name__ == "__main__":
    main()

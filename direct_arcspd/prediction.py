"""Training-only covariate adjustment and nested parameter selection."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import kernel, tangent, transform

ALPHA = np.logspace(-3, 3, 13)
GAMMA = 2.0 ** np.arange(-6, 5)
C_VALUES = np.logspace(-2, 2, 5)


def strata(site, y, k):
    result = []
    for s, t in zip(site, y):
        counts = np.unique(y[site == s], return_counts=True)[1]
        result.append(f"{s}|{int(2 - t)}" if min(counts) >= k else str(s))
    return np.array(result)


def splits(data, repeats=5, loso=False):
    y, g = data.y, data.groups
    if loso:
        for f, s in enumerate(np.unique(g), 1):
            yield 1, f, np.flatnonzero(g != s), np.flatnonzero(g == s)
        return
    if data.name == "hcp":
        for r in range(301, 301 + repeats):
            for f, (i, j) in enumerate(
                GroupKFold(5, shuffle=True, random_state=2027 + r).split(y, groups=g), 1
            ):
                yield r, f, i, j
        return
    if data.name == "lemon":
        gen = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=2027).split(y)
    else:
        s = strata(g, y[:, 0], 5) if data.name == "abide" else g
        gen = RepeatedStratifiedKFold(
            n_splits=5, n_repeats=repeats, random_state=2027
        ).split(y, s)
    for a, (i, j) in enumerate(gen):
        yield a // 5 + 1, a % 5 + 1, i, j


def inner(data, i, seed):
    g = data.groups[i]
    opts = dict(n_splits=4, shuffle=True, random_state=seed)
    if data.name == "hcp":
        gen = GroupKFold(**opts).split(i, groups=g)
    elif data.name == "lemon":
        gen = KFold(**opts).split(i)
    else:
        gen = StratifiedKFold(**opts).split(
            i, strata(g, data.y[i, 0], 4) if data.name == "abide" else g
        )
    return [(i[a], i[b]) for a, b in gen]


def fit_krr(K, y, alpha, cov=None, torch_solver=False):
    """Fit a precomputed training Gram matrix. Return a callable for query-by-training kernels."""
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    x = np.ones((len(y), 1)) if cov is None else np.c_[np.ones(len(y)), cov]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    res = y - x @ beta
    if torch_solver:
        import torch

        e, u = torch.linalg.eigh(torch.tensor(K[None], dtype=torch.float32))
        proj = torch.einsum("kji,jt->kit", u, torch.tensor(res, dtype=torch.float32))
        # Keep the original batched solver and select one column per task.
        grid = np.unique(np.r_[ALPHA, np.atleast_1d(alpha)])
        opts = np.searchsorted(grid, np.broadcast_to(alpha, y.shape[1]))
        co = proj[:, None] / (
            e.clamp_min(0)[:, None, :, None]
            + torch.tensor(grid, dtype=torch.float32)[None, :, None, None]
        )
        dual = torch.einsum("kij,kajt->kait", u, co)
    else:
        e, u = np.linalg.eigh(K)
        dual = u @ ((u.T @ res) / (np.maximum(e, 0)[:, None] + np.asarray(alpha)))

    def predict(cross, query_cov=None):
        q = (
            np.ones((len(cross), 1))
            if cov is None
            else np.c_[np.ones(len(cross)), query_cov]
        )
        if q.shape[1] != beta.shape[0]:
            raise ValueError("Provide matching test covariates")
        if torch_solver:
            import torch

            vals = torch.einsum(
                "kqi,kait->kaqt", torch.tensor(cross[None], dtype=torch.float32), dual
            ).numpy()[0]
            return q @ beta + vals[opts, :, np.arange(y.shape[1])].T
        return q @ beta + cross @ dual

    return predict


def fit_svc(K, y, C):
    """Return a balanced SVC. Pass a query-by-training kernel to decision_function."""
    return SVC(kernel="precomputed", class_weight="balanced", C=float(C)).fit(K, y)


def classifier(data, K, i, folds):
    def fit(j, c):
        if K is None:
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=float(c), class_weight="balanced", max_iter=5000, solver="lbfgs"
                ),
            ).fit(data.cov[j], data.y[j, 0])
        return fit_svc(K[np.ix_(j, j)], data.y[j, 0], c)

    scores = []
    for a, b in folds:
        if len(np.unique(data.y[b])) < 2:
            continue
        query = data.cov[b] if K is None else K[np.ix_(b, a)]
        scores.append(
            [
                roc_auc_score(data.y[b, 0], fit(a, c).decision_function(query))
                for c in C_VALUES
            ]
        )
    if not scores:
        raise ValueError("No inner split contains both classes")
    c = C_VALUES[np.argmax(np.mean(scores, 0))]
    return fit(i, c), c


def select(data, K, i, folds, cov, kind="arc", mats=None, logs=None):
    """Minimize pooled validation MAE separately per target. K contains linear similarities for RBF."""
    grid = GAMMA if kind == "rbf" else [None]
    err = np.zeros((len(grid), len(ALPHA), data.y.shape[1]))
    y = data.y
    d = np.ones((len(y), 1)) if cov is None else np.c_[np.ones(len(y)), cov]
    for a, b in folds:
        beta = np.linalg.lstsq(d[a], y[a], rcond=None)[0]
        residual = y[a] - d[a] @ beta
        truth = y[b] - d[b] @ beta
        if mats is not None:
            u = tangent(mats[np.r_[a, b]], logs[a])
            km = kernel(u)
            train, cross = km[: len(a), : len(a)], km[len(a) :, : len(a)]
        else:
            train, cross = K[np.ix_(a, a)], K[np.ix_(b, a)]
        for h, g in enumerate(grid):
            A, B = train, cross
            if g is not None:
                A, B = transform(A, kind, g), transform(B, kind, g)
                np.fill_diagonal(A, 1.0)
            if data.name == "hcp" and mats is None and kind != "corr":
                import torch

                e, u = torch.linalg.eigh(torch.tensor(A, dtype=torch.float32))
                proj = u.T @ torch.tensor(residual, dtype=torch.float32)
                co = proj[None] / (
                    e.clamp_min(0)[None, :, None]
                    + torch.tensor(ALPHA, dtype=torch.float32)[:, None, None]
                )
                est = (torch.tensor(B, dtype=torch.float32) @ (u @ co)).numpy()
            else:
                e, u = np.linalg.eigh(A)
                co = (u.T @ residual)[None] / (
                    np.maximum(e, 0)[None, :, None] + ALPHA[:, None, None]
                )
                est = B @ (u @ co)
            err[h] += np.abs(est - truth).sum(1)
    h, k = np.unravel_index(err.reshape(-1, y.shape[1]).argmin(0), err.shape[:2])
    return ALPHA[k], GAMMA[h] if kind == "rbf" else None

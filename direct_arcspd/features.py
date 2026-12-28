"""OAS connectivity, log geometry and subject kernels."""

import numpy as np
from sklearn.covariance import oas

from .sampling import indices, windows


def normalize(x, dtype=np.float64):
    """Center and length-normalize each profile separately."""
    z = np.array(x, dtype=dtype, copy=True)
    z -= z.mean(-1, keepdims=True)
    return z / np.linalg.norm(z, axis=-1, keepdims=True).clip(1e-12)


def correlation(m):
    d = np.sqrt(np.diag(m).clip(1e-12))
    a = m / np.outer(d, d)
    return (a + a.T) * 0.5


def estimate(x, dtype=np.float32):
    """Time by region array to OAS correlation."""
    x = x.astype(float, copy=True)
    x -= x.mean(0)
    s = x.std(0, ddof=1)
    if np.any(s < 1e-8):
        raise ValueError("Near-constant regional series")
    return correlation(oas(x / s, assume_centered=True)[0]).astype(dtype)


def stabilize_spd(m):
    """Symmetrize and bound eigenvalues before inversion."""
    a = np.asarray(m, dtype=np.float64)
    a = (a + a.T) * 0.5
    e, u = np.linalg.eigh(a)
    floor = 1e-7 * max(e[-1], 1.0)
    if e[0] < floor:
        a = (u * np.maximum(e, floor)) @ u.T
        a = (a + a.T) * 0.5
    return a


def vector(m, log=True):
    """Upper triangle in row-major order, off-diagonals scaled by sqrt(2)."""
    if log:
        e, u = np.linalg.eigh((m.astype(float) + m.T.astype(float)) * 0.5)
        e = np.maximum(e, 1e-7 * max(e[-1], 1.0))
        m = (u * np.log(e)) @ u.T
    i, j = np.triu_indices(len(m))
    v = m[i, j].copy()
    v[i != j] *= np.sqrt(2)
    return v.astype("f")


def matrix(x):
    n = int(np.sqrt(2 * len(x)))
    i, j = np.triu_indices(n)
    m = np.empty((n, n))
    m[i, j] = m[j, i] = x / np.where(i == j, 1, np.sqrt(2))
    return m


def weights(m, n, T, mode):
    if mode == "Uniform":
        return np.full(len(m), 1 / len(m))
    if mode not in ("Full", "Length", "Agreement"):
        raise ValueError(mode)
    i, j = np.triu_indices(m.shape[1], 1)
    p = normalize(np.arctanh(m[:, i, j].clip(-0.999999, 0.999999)))
    c = p.mean(0)
    c /= max(np.linalg.norm(c), 1e-12)
    a = np.zeros(len(m))
    if mode != "Length":
        a += 2 * (p @ c)
    if mode != "Agreement":
        a += np.log(np.sqrt(np.array(n, float) / T) + 1e-12)
    w = np.exp(a - a.max())
    return 0.5 / len(w) + 0.5 * w / w.sum()


def consensus(
    runs, dataset="hcp", label="full", subject=0, mode="Full", scale=None,
    *, single_view_weights=False,
):
    """Input [runs, frames, regions] or [frames, regions]. Return matrix and weights."""
    x = np.asarray(runs)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite 2D or 3D time series")
    T = x.shape[1]
    if dataset == "lemon" and T != 652:
        raise ValueError("Expected 652 LEMON frames")
    views = []
    counts = []
    for r, run in enumerate(x):
        ix = indices(T, label, subject, r)
        for start, length in windows(T, dataset, scale):
            keep = ix[(ix >= start) & (ix < start + length)]
            if len(keep) < 2:
                continue
            views.append(estimate(run[keep]))
            counts.append(len(keep))
    if not views:
        raise ValueError("No valid windows")
    m = np.stack(views)
    w = weights(m, counts, T, mode)
    # The four-run single-view reference in Figure 5A used float32 weights.
    if dataset == "abide" or single_view_weights:
        w = w.astype("f")
    a = np.einsum("v,vij->ij", w, m, optimize=True).astype(float)
    return (a + a.T) * 0.5, w


def representation(runs, dataset="hcp", label="full", subject=0, variant="Full"):
    """Return one D*(D+1)/2 feature vector, or Fisher edges for CorrKRR."""
    if variant == "CorrKRR":
        mats = [
            np.corrcoef(x[indices(len(x), label, subject, r)].T)
            for r, x in enumerate(runs)
        ]
        a = np.mean(mats, 0)
        return np.arctanh(
            a[np.triu_indices(len(a), 1)].clip(-0.999999, 0.999999)
        ).astype("f")
    scale = {"SS256": 256, "SS1200": 1200}.get(variant)
    mode = variant if variant in ("Uniform", "Length", "Agreement") else "Full"
    if variant not in ("Full", "Raw", "CorrLog", mode) and not scale:
        raise ValueError(variant)
    a, _ = consensus(runs, dataset, label, subject, mode, scale)
    return vector(
        a if variant == "CorrLog" else correlation(np.linalg.inv(stabilize_spd(a))),
        variant != "Raw",
    )


def kernel(x, y=None, kind="arc", gamma=None):
    """Pairwise kernel on row-centered unit vectors. Input arrays contain subjects in rows."""
    a = normalize(x, x.dtype if x.dtype.kind == "f" else float)
    b = a.copy() if y is None else normalize(y, a.dtype)
    return transform(a @ b.T, kind, gamma)


def transform(k, kind="arc", gamma=None):
    k = k.clip(-1, 1)
    if kind == "linear":
        return k
    if kind == "rbf":
        return np.exp(-gamma * (2 - 2 * k.astype(float)))
    if kind != "arc":
        raise ValueError(kind)
    t = np.arccos(k)
    return (np.sqrt((1 - k * k).clip(0)) + (np.pi - t) * k) / np.pi


def restore(v):
    e, u = np.linalg.eigh(matrix(v))
    return correlation((u * np.exp(-e)) @ u.T).astype("f")


def tangent(mats, fit_logs):
    """Whiten with the training log-Euclidean center, then map to log coordinates."""
    e, u = np.linalg.eigh(matrix(fit_logs.mean(0, dtype=float)))
    w = ((u * np.exp(-0.5 * e)) @ u.T).astype("f")
    z = w @ mats @ w
    e, u = np.linalg.eigh((z + z.swapaxes(1, 2)) * 0.5)
    m = (u * np.log(e.clip(1e-7))[:, None, :]) @ u.swapaxes(1, 2)
    i, j = np.triu_indices(w.shape[0])
    v = m[:, i, j]
    v[:, i != j] *= np.sqrt(2.0)
    return v

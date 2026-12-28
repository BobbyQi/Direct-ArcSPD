"""Original-axis masks and within-segment sampling."""

import numpy as np


def windows(T, dataset="hcp", scale=None):
    """Yield zero-based (start, length) pairs on the available time axis."""
    if dataset == "hcp":
        for n in (256, 512, 768, 1200):
            if scale is not None and n != scale:
                continue
            for s in [0] if n == 1200 else [0, (1200 - n) // 2, 1200 - n]:
                yield round(s * T / 1200), round(n * T / 1200)
    elif dataset in ("abide", "lemon"):
        for n in (
            [139, 278, 417, 652]
            if dataset == "lemon"
            else [max(4, round(T * f)) for f in (0.25, 0.5, 0.75, 1)]
        ):
            for s in np.unique(np.rint(np.linspace(0, T - n, 3)).astype(int)):
                yield s, n
    else:
        raise ValueError(dataset)


def conditions(external=False):
    return {
        "full": ["full"],
        **({} if external else {"short": [f"short_{i}" for i in range(3)]}),
        "random": [f"random_{i}" for i in range(10)],
        "block": [f"block_{i}" for i in range(3)],
        "down": [f"down_{i}" for i in range(4 if external else 1)],
    }


def indices(T, label, subject=0, run=0):
    """Ordered retained frames. Subject is the zero-based cohort row."""
    x = np.arange(T)
    if label == "full":
        return x
    kind, r = label.split("_")
    r = int(r)
    if kind == "down":
        return x[r::4]
    if kind == "short":
        start = (0, (T - 300) // 2, T - 300)[r]
        return x[start : start + 300]
    n = min(T - 2, max(1, round(0.6 * T)))
    if kind == "random":
        rng = np.random.default_rng(
            2027 + 1000003 * subject + 1009 * run + 37 * T + 104729 * r
        )
        return np.delete(x, rng.choice(T, n, replace=False))
    if kind == "block":
        start = (0, (T - n) // 2, T - n)[r]
        return np.delete(x, np.s_[start : start + n])
    raise ValueError(label)


def segments():
    """Duration experiment. Shorter segments are rescaled before windowing."""
    for T in (300, 600, 900, 1200):
        for start in [0] if T == 1200 else [0, (1200 - T) // 2, 1200 - T]:
            for run in range(5 if T == 300 else 4):
                yield T, start, run


def segment_label(T, start, run):
    return f"{4 if run == 4 else 1}x{T}_{start}_{run}"

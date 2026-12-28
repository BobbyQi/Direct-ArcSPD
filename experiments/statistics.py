"""Pooled out-of-fold metrics and paired, repeat-plus-family inference."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def metrics(y, p):
    """Last two axes are participant and outcome."""
    z = y - y.mean(0)
    d = p - p.mean(-2, keepdims=True)
    r = (z * d).sum(-2) / np.sqrt((z * z).sum(0) * (d * d).sum(-2)).clip(1e-16)
    return np.stack(
        [1 - ((y - p) ** 2).mean(-2) / y.var(0), r, abs(y - p).mean(-2)], -1
    )


def summarize(data, tag, models, groups):
    rows = []
    for m, p in models.items():
        for c, idx in groups.items():
            q = p[:, idx] if p.shape[1] > 1 else p
            if data.name == "abide":
                s = np.array(
                    [
                        [
                            roc_auc_score(data.y[:, 0], v),
                            balanced_accuracy_score(data.y[:, 0], v >= 0),
                        ]
                        for v in q[..., 0].reshape(-1, data.n)
                    ]
                )
                rows.append([m, c, *s.mean(0)])
            else:
                s = metrics(data.y, q).mean(1)
                for j, x in enumerate(
                    np.concatenate([s, s.mean(1, keepdims=True)], 1).transpose(1, 0, 2)
                ):
                    rows.append(
                        [
                            m,
                            c,
                            "mean" if j == 3 else str(j),
                            *x.mean(0),
                            *x.std(0, ddof=1),
                        ]
                    )
    cols = (
        "model condition auc balanced_accuracy"
        if data.name == "abide"
        else "model condition target r2 r mae sd_r2 sd_r sd_mae"
    )
    df = pd.DataFrame(rows, columns=cols.split())
    df.to_csv(data.out / (tag + ".csv"), index=False)
    return df


def family(data):
    _, ix = np.unique(data.groups, return_inverse=True)
    n = ix.max() + 1
    rng = np.random.default_rng(2027 + 99173)
    pairs = [
        (rng.integers(5), np.bincount(rng.choice(n, n), minlength=n)[ix])
        for _ in range(2000)
    ]
    r, w = map(np.array, zip(*pairs))
    w = w / w.sum(1, keepdims=True)
    return r, w, w @ (data.y**2) - (w @ data.y) ** 2


def scores(y, p, groups, draw):
    """Return original mean followed by bootstrap draws, condition by outcome."""
    r, w, v = draw
    e = (p - y) ** 2
    e = np.stack(
        [e[:, idx].mean(1) if e.shape[1] > 1 else e[:, 0] for idx in groups.values()], 1
    )
    bs = np.empty((len(r), e.shape[1], y.shape[1]))
    for rep in range(5):
        a = r == rep
        bs[a] = 1 - np.einsum("bn,cnt->bct", w[a], e[rep]) / v[a, None]
    s = np.concatenate([(1 - e.mean((0, 2)) / y.var(0))[None], bs])
    return np.concatenate([s, s.mean(-1, keepdims=True)], -1)


def test(x):
    b = x[1:]
    return [
        x[0],
        *np.quantile(b, [0.025, 0.975]),
        min(1.0, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (1 + len(b))),
    ]


def paired(data, tag, models, groups):
    draw = family(data)
    s = {m: scores(data.y, x, groups, draw) for m, x in models.items()}
    rows = []
    if tag == "duration":
        for m, a in s.items():
            for x, y in [
                ("1x300", "1x1200"),
                ("1x600", "1x1200"),
                ("1x900", "1x1200"),
                ("1x1200", "4x300"),
            ]:
                rows.append(
                    [
                        m,
                        x,
                        y,
                        *test(
                            a[:, list(groups).index(x), -1]
                            - a[:, list(groups).index(y), -1]
                        ),
                    ]
                )
    elif tag == "increment":
        delta = s["Full"] - s["OLS"]
        for k, c in enumerate(groups):
            for t in range(4):
                v = delta[:, k, t]
                ratio = 100 * v / delta[:, 0, t]
                rows.append(
                    [
                        c,
                        t,
                        v[0],
                        *np.quantile(v[1:], [0.025, 0.975]),
                        ratio[0],
                        *np.quantile(ratio[1:], [0.025, 0.975]),
                    ]
                )
        pd.DataFrame(
            rows,
            columns="condition task increment low high retention low_pct high_pct".split(),
        ).to_csv(data.out / "increment_ci.csv", index=False)
        return
    else:
        drops = []
        for m, a in s.items():
            d = a[:, 0:1, -1] - a[:, :, -1]
            drops.append([m, *a[0, :, -1], *d[0, 1:], d[0, 1:].mean()])
            if m == "Full":
                continue
            diff = s["Full"][:, :, -1] - a[:, :, -1]
            for k, c in enumerate(groups):
                rows.append([m, "absolute", c, *test(diff[:, k])])
            gain = diff - diff[:, :1]
            for k, c in enumerate(groups):
                if k:
                    rows.append([m, "drop_reduction", c, *test(gain[:, k])])
            rows.append([m, "drop_reduction", "mean", *test(gain[:, 1:].mean(1))])
        pd.DataFrame(
            drops,
            columns=[
                "method",
                *groups,
                *["drop_" + x for x in list(groups)[1:]],
                "mean_drop",
            ],
        ).to_csv(data.out / (tag + "_drops.csv"), index=False)
    assert len(rows) == {"duration": 8, "four": 30, "ablation": 90}[tag]
    df = pd.DataFrame(
        rows, columns="method contrast condition delta low high p".split()
    )
    df["q"] = bh(df.p)
    df.to_csv(data.out / (tag + "_paired.csv"), index=False)
    return df


def stability(x, z):
    from direct_arcspd import normalize

    a, b = normalize(x, np.float32), normalize(z, np.float32)
    ij = np.triu_indices(len(x), 1)
    return np.diag(a @ b.T).mean(), spearmanr((a @ a.T)[ij], (b @ b.T)[ij]).statistic


def main_tests(data, models):
    """Historical Table 2 tail convention without the later add-one adjustment."""
    rng = np.random.default_rng(2027 + 99173)
    g, ix = np.unique(data.groups, return_inverse=True)
    rows = []
    for t in range(3):
        for m, p in models.items():
            if m == "Full":
                continue
            values = []
            for _ in range(5000):
                r = rng.integers(20)
                w = np.bincount(rng.choice(len(g), len(g)), minlength=len(g))[ix]
                ids = np.repeat(np.arange(data.n), w)
                q = np.stack([z[r, 0, ids, t] for z in [models["Full"], p]])
                v = metrics(data.y[ids, t : t + 1], q[..., None])[:, 0]
                values.append((v[0] - v[1]) * [1, 1, -1])
            for field, a in zip(["r2", "r", "mae"], np.array(values).T):
                rows.append(
                    [
                        t,
                        m,
                        field,
                        a.mean(),
                        *np.quantile(a, [0.025, 0.975]),
                        min(1.0, 2 * min(np.mean(a <= 0), np.mean(a >= 0))),
                    ]
                )
    df = pd.DataFrame(rows, columns="task baseline metric delta low high p".split())
    df["q"] = bh(df.p)
    df.to_csv(data.out / "main_paired.csv", index=False)

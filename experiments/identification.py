"""Within-run reference comparisons, crossed runs and paired-session fingerprints."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from direct_arcspd.features import (
    correlation,
    estimate,
    matrix,
    normalize,
    vector,
    consensus,
    stabilize_spd,
)
from direct_arcspd.sampling import segment_label


def accuracy(q, k=1):
    def hit(v):
        if k == 1:
            return (v.argmax(1) == np.arange(len(q))).mean()
        return ((v > np.diag(v)[:, None]).sum(1) < k).mean()

    return (hit(q) + hit(q.T)) / 2


def stability(features, ids=slice(None)):
    """Compare each source with each reference run. Geometry uses full reference runs."""

    def load(T, s):
        return [normalize(features[segment_label(T, s, r)][:, ids]) for r in range(4)]

    base = load(1200, 0)
    n = len(base[0])
    upper = np.triu_indices(n, 1)

    def ranks(x):
        z = rankdata((x @ x.T)[upper])
        z -= z.mean()
        return z / np.linalg.norm(z)

    ref = list(map(ranks, base))
    rows = []
    for T in (300, 600, 900, 1200):
        for s in [0] if T == 1200 else [0, (1200 - T) // 2, 1200 - T]:
            X = base if T == 1200 else load(T, s)
            for i, x in enumerate(X):
                v = ranks(x)
                for j, b in enumerate(base):
                    if i == j:
                        rows.append(
                            [
                                T,
                                s,
                                i,
                                j,
                                v @ ref[j],
                                (x * b).sum() / n,
                                np.nan,
                                np.nan,
                                np.nan,
                                np.nan,
                            ]
                        )
                        continue
                    a = x @ X[j].T
                    same = a.trace() / n
                    other = (a.sum() - a.trace()) / (n * (n - 1))
                    rows.append(
                        [
                            T,
                            s,
                            i,
                            j,
                            v @ ref[j],
                            np.nan,
                            same,
                            other,
                            accuracy(a),
                            accuracy(x @ b.T),
                        ]
                    )
    return pd.DataFrame(
        rows,
        columns="points start run reference geometry cosine within between top1_equal top1_to1200".split(),
    )


def session_runs(data, i):
    """Reproduce the original complete-run cache for Figure 6 only."""
    x = data.runs(i)
    mean = x.mean(1, keepdims=True, dtype=float)
    sd = x.std(1, keepdims=True, dtype=float)
    if data.stats32[i]:
        mean, sd = mean.astype("f"), sd.astype("f")
    sd[sd < 1e-6] = 1
    return np.clip((x - mean) / sd, -12, 12).astype("f2").astype("f")


def pair_profiles(runs):
    mats = []
    for run in runs:
        e, u = np.linalg.eigh(matrix(vector(estimate(run, dtype=np.float64))))
        mats.append((u * np.exp(e)) @ u.T)
    for i in (0, 2):
        c = correlation(np.mean(mats[i : i + 2], axis=0))
        edges = np.arctanh(c[np.triu_indices(len(c), 1)].clip(-0.999999, 0.999999))
        precision = correlation(np.linalg.inv(stabilize_spd(c)))
        yield edges.astype("f"), vector(c), vector(precision)


def run(data):
    four_run_reference(data)
    z = stability(data.features(duration=True))
    z["margin"] = z.within - z.between
    z.to_csv(data.out / "run_pairs.csv", index=False)
    z.groupby(["points", z.run.eq(z.reference).rename("same_run")]).mean().drop(
        columns=["start", "run", "reference"]
    ).to_csv(data.out / "identification.csv")
    bank = [list(pair_profiles(session_runs(data, i))) for i in range(data.n)]
    rows = []
    for k, m in enumerate(["OAS", "CorrLog", "DirectLog"]):
        a, b = [
            normalize(np.stack([x[r][k] for x in bank]), np.float32) for r in range(2)
        ]
        q = b @ a.T
        np.save(data.out / (m + "_similarity.npy"), q)
        for rank in range(1, 11):
            rows.append([m, rank, accuracy(q, rank)])
    pd.DataFrame(rows, columns=["method", "rank", "accuracy"]).to_csv(
        data.out / "topk.csv", index=False
    )


def four_run_reference(data):
    """Figure 5A uses one OAS matrix per run at the specified duration."""
    rng = np.random.default_rng(2027 + 44071)
    i = rng.integers(0, data.n, size=20000)
    j = rng.integers(0, data.n - 1, size=20000)
    j += j >= i

    def profiles(length, start):
        rows = []
        for k in range(data.n):
            segment = data.runs(k)[:, start : start + length]
            # Scale 1200 spans the entire retained segment, one view per run.
            c, _ = consensus(segment, scale=1200, single_view_weights=True)
            rows.append(vector(correlation(np.linalg.inv(stabilize_spd(c)))))
        return normalize(np.stack(rows), np.float32)

    def geometry(x):
        return np.concatenate(
            [
                (x[a] * x[b]).sum(1)
                for a, b in zip(np.array_split(i, 40), np.array_split(j, 40))
            ]
        )

    ref = profiles(1200, 0)
    base = geometry(ref)
    rows = []
    for length in (300, 600, 900, 1200):
        for start in sorted({0, (1200 - length) // 2, 1200 - length}):
            x = ref if length == 1200 else profiles(length, start)
            rows.append(
                (
                    length,
                    start,
                    np.diag(x @ ref.T).mean(),
                    spearmanr(base, geometry(x)).statistic,
                )
            )
    pd.DataFrame(rows, columns=["points", "start", "cosine", "geometry"]).to_csv(
        data.out / "four_run_reference.csv", index=False
    )

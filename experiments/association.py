"""Network-label permutation tests and leave-one-network-out intervals."""

from itertools import combinations, combinations_with_replacement, permutations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh
from scipy.stats import rankdata
from scipy.stats import t as student


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def calc(x, y, c, adjust, perm=None):
    z = unit(rankdata(c) - np.mean(rankdata(c)))

    def project(v):
        v = v - v.mean(axis=-1, keepdims=True)
        return v - (v @ z)[..., None] * z if adjust else v

    a = unit(project(rankdata(x)))
    b = project(rankdata(y))
    r = a @ unit(b)
    if perm is None:
        return r
    # permute network labels of the rank residuals on both axes, then remove the nuisance term
    null = unit(project(b[perm])) @ a
    return r, np.mean(abs(null) >= abs(r) - 1e-12)


def associations(D):
    from .network import NETS

    A = pd.read_csv(D / "network_stability.csv")
    B = pd.read_csv(D / "network_ablation.csv")
    B = B[(B.task == "Mean") & (B.contrast != "300-1200")].copy()
    B["points"] = B.contrast.astype(int)
    A = A[~A.pair.str.contains("Other") & A.points.isin([300, 1200])].merge(
        B[["threshold", "points", "pair", "delta"]],
        on=["threshold", "points", "pair"],
        how="left",
        validate="1:1",
    )
    A.to_csv(D / "association_inputs.csv", index=False)
    common = set.intersection(
        *(set(df.dropna(subset=["delta"]).pair) for _, df in A.groupby("threshold"))
    )
    assert len(common) == 10
    edges = list(combinations_with_replacement(range(6), 2))
    perm = np.array(
        [
            [edges.index(tuple(sorted((v[i], v[j])))) for i, j in edges]
            for v in permutations(range(6))
        ]
    )
    order = [NETS[i] + "-" + NETS[j] for i, j in edges]
    rows = []
    for (t, T), data in A.groupby(["threshold", "points"]):
        data = data.set_index("pair").loc[order]
        for scope in ["all21", "shared10"]:
            df = data if scope == "all21" else data[data.index.isin(common)]
            for k, l in combinations(["geometry", "top1_equal", "count", "delta"], 2):
                if df[l].isna().any() or (scope == "shared10" and l != "delta"):
                    continue
                for adjust in [False] if "count" in [k, l] else [False, True]:
                    x, y, n = [df[val].to_numpy() for val in [k, l, "count"]]
                    if scope == "all21":
                        r, p = calc(x, y, n, adjust, perm)
                        jk = []
                        for v in range(6):
                            keep = np.array([v not in e for e in edges])
                            jk.append(calc(x[keep], y[keep], n[keep], adjust))
                        z = np.arctanh(np.clip(jk, -0.999999, 0.999999))
                        se = np.sqrt(5 * np.mean((z - z.mean()) ** 2))
                        lo, hi = np.tanh(
                            np.arctanh(r)
                            + np.array([-1, 1]) * student.ppf(0.975, 5) * se
                        )
                    else:
                        r = calc(x, y, n, adjust)
                        p = lo = hi = np.nan
                    rows.append([t, T, scope, len(df), k, l, adjust, r, lo, hi, p])
    z = pd.DataFrame(
        rows,
        columns="threshold points scope n_pairs x y control_count rho low high p".split(),
    )
    valid = z.p.notna()
    assert valid.sum() == 34
    z.loc[valid, "q"] = bh(z.loc[valid, "p"].values)
    z.to_csv(D / "stability_prediction_association.csv", index=False)

"""Feature-group analyses in the log domain. No anatomical causal interpretation."""

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
import torch
from scipy.stats import false_discovery_control as bh

from direct_arcspd.features import transform
from direct_arcspd.prediction import inner, select, splits

from .association import associations
from .identification import stability
from .predict import save
from .statistics import family, scores, test

NETS = ["Vis", "SM", "DA", "SVA", "Ctrl", "DMN", "Other"]
FOCUS = ["Ctrl-DMN", "DMN-DMN"]
EXAMPLES = ["Ctrl-Ctrl", "SM-DA", "Vis-SVA"]
I, J = np.triu_indices(200)
TASKS = ["Fluid", "Crystallized", "Total", "Mean"]


def mapping(path):
    import nibabel as nib

    v = nib.load(path / "melodic_IC_sum.nii.gz")
    atlas = nib.load(path / "atlas.nii.gz")
    if not np.allclose(v.affine, atlas.affine) or v.shape != (*atlas.shape, 200):
        raise ValueError("Expected aligned 200-component maps")
    names = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
    lut = np.zeros(201, int)
    for line in (path / "order.txt").read_text().splitlines():
        l, k, *_ = line.split()
        lut[int(l)] = names.index(k.split("_")[2]) + 1
    region = lut[np.asarray(atlas.dataobj).astype(int).ravel()]
    V = np.asarray(v.dataobj, dtype="f")
    E = np.array(
        [
            np.bincount(
                region, weights=V[..., k].ravel().astype(float) ** 2, minlength=8
            )
            for k in range(200)
        ]
    )
    coverage = E[:, 1:].sum(1) / E.sum(1)
    win = E[:, 1:].argmax(1)
    tables = []
    maps = {}
    for t, n in [(25, 70), (15, 79), (35, 67)]:
        assigned = np.where(
            coverage >= t / 100, np.array([0, 1, 2, 3, -1, 4, 5])[win], 6
        )
        if min(assigned) < 0 or sum(assigned != 6) != n:
            raise ValueError(
                "Unexpected atlas assignment. Check map and atlas versions."
            )
        tables.append(
            pd.DataFrame(
                dict(
                    threshold=t,
                    ica=np.arange(1, 201),
                    coverage=coverage,
                    winner=np.array(names)[win],
                    assigned=np.array(NETS)[assigned],
                )
            )
        )
        a, b = np.sort([assigned[I], assigned[J]], axis=0)
        maps[t] = {
            NETS[i] + "-" + NETS[j]: np.flatnonzero((a == i) & (b == j))
            for i, j in combinations_with_replacement(range(7), 2)
        }
    return maps, pd.concat(tables)


def size(ids):
    return len(ids), int(sum(I[ids] == J[ids]))


def random_sets(base):
    rng = np.random.default_rng(6082027)
    sizes = sorted(set(map(size, base.values())))
    for rep in range(100):
        for n, d in sizes:
            ids = np.sort(
                np.r_[
                    rng.choice(np.flatnonzero(I == J), d, False),
                    rng.choice(np.flatnonzero(I != J), n - d, False),
                ]
            )
            if rep < 20 or (n, d) in [size(base[p]) for p in FOCUS]:
                yield rep, ids


def refit(data, features):
    """Downdate sums and Gram products before centering. Refit after deletion."""
    x = np.ascontiguousarray(np.stack(features).transpose(0, 2, 1), dtype=float)
    S = x.sum(1)
    Q = np.einsum("nfi,nfi->ni", x, x)
    G = x.transpose(0, 2, 1) @ x[0]

    def predict(ids):
        n = x.shape[1] - len(ids)
        z = x[:, ids, :]
        s = S - z.sum(1)
        q = Q - np.einsum("nfi,nfi->ni", z, z)
        g = G - z.transpose(0, 2, 1) @ z[0]
        g -= s[:, :, None] * (s[0] / n)
        d = np.sqrt(q - s * s / n)
        g /= d[:, :, None]
        g /= d[0]
        K = transform(g.astype("f"))
        p = np.empty((5, len(features) - 1, data.n, 3))
        for r, f, i, j in splits(data):
            alpha, _ = select(data, K[0], i, inner(data, i, 2027 + 100 * r + f), None)
            mu = data.y[i].mean(0)
            e, u = torch.linalg.eigh(torch.from_numpy(K[0][np.ix_(i, i)]))
            proj = u.T @ torch.tensor(data.y[i] - mu, dtype=torch.float32)
            dual = u @ (
                proj
                / (e.clamp_min(0)[:, None] + torch.tensor(alpha, dtype=torch.float32))
            )
            p[r - 301][:, j] = (
                K[1:, j][:, :, i].astype(float) @ dual.numpy().astype(float) + mu
            )
        return p

    return predict


def corrections(df):
    shared = df.threshold == 25
    for diff in [False, True]:
        k = shared & ((df.contrast == "300-1200") == diff)
        df.loc[k, "original_q"] = bh(df.loc[k, "p"])
    lookup = df[shared].set_index(["pair", "task", "contrast"]).original_q.to_dict()
    df["q"] = [
        lookup[(z.pair, z.task, z.contrast)] if z.same else np.nan
        for z in df.itertuples()
    ]
    df["family"] = np.where(df.contrast == "300-1200", "difference_112", "effect_224")
    focus = df.pair.isin(FOCUS)
    for name, k in [("focus", focus), ("additional", ~focus & ~df.same)]:
        for mean in [True, False]:
            keep = k & ((df.task == "Mean") == mean)
            if keep.any():
                df.loc[keep, "family"] = name + "_" + str(keep.sum())
                df.loc[keep, "q"] = bh(df.loc[keep, "p"])
    return df


def run(data):
    maps, table = mapping(data.path)
    D = data.out
    table.to_csv(D / "threshold_mapping.csv", index=False)
    X = data.features(duration=True)
    subset = {k: v for k, v in X.items() if k.startswith(("full", "1x300_", "1x1200_"))}
    groups = {"300": range(12), "1200": range(12, 16)}
    boot = family(data)
    y = data.y
    ref = scores(y, save(data, "network", "FC", subset)[:, 1:], groups, boot)
    fit = refit(data, list(subset.values()))
    stability_rows = []
    effects = []
    cache = {}
    abl = {}
    for t, sets in maps.items():
        for p, ids in sets.items():
            key = ids.tobytes()
            if key not in cache:
                z = stability(X, ids)
                cache[key] = (
                    z[z.run != z.reference]
                    .groupby("points")[["geometry", "top1_equal", "top1_to1200"]]
                    .mean()
                    .reset_index()
                )
            stability_rows.append(
                cache[key].assign(pair=p, threshold=t, count=len(ids))
            )
            same = np.array_equal(ids, maps[25][p])
            if not same and p not in FOCUS + EXAMPLES:
                continue
            if key not in abl:
                abl[key] = ref - scores(y, fit(ids), groups, boot)
            d = abl[key]
            for name, x in zip(
                ["300", "1200", "300-1200"], [d[:, 0], d[:, 1], d[:, 0] - d[:, 1]]
            ):
                for task, vals in zip(TASKS, x.T):
                    effects.append([t, p, len(ids), name, task, same, *test(vals)])
    A = pd.concat(stability_rows, ignore_index=True)
    for col in ["geometry", "top1_equal", "top1_to1200"]:
        named = A[~A.pair.str.contains("Other")]
        A[col + "_rank_named"] = named.groupby(["threshold", "points"])[col].rank(
            ascending=False, method="min"
        )
    A.to_csv(D / "network_stability.csv", index=False)
    B = corrections(
        pd.DataFrame(
            effects,
            columns="threshold pair count contrast task same delta low high p".split(),
        )
    )
    B.to_csv(D / "network_ablation.csv", index=False)
    associations(D)
    draws = []
    base = maps[25]
    folder = D / "controls"
    folder.mkdir(exist_ok=True)
    for rep, ids in random_sets(base):
        n, diag = size(ids)
        path = folder / f"{n}_{diag}_{rep}.npz"
        if path.exists():
            saved = np.load(path)
            np.testing.assert_array_equal(saved["ids"], ids)
            v = saved["v"]
        else:
            err = (fit(ids) - y) ** 2
            v = np.array(
                [1 - err[:, ix].mean((0, 1, 2)) / y.var(0) for ix in groups.values()]
            )
            np.savez(path, ids=ids, v=v)
        for k, T in enumerate(groups):
            diff = ref[0, k, :3] - v[k]
            draws.append([n, diag, rep, T, *diff, diff.mean()])
    R = pd.DataFrame(draws, columns=["count", "diag", "rep", "points", *TASKS])
    R.to_csv(D / "random_draws.csv", index=False)
    rows = []
    for p in FOCUS:
        n, d = size(base[p])
        for T in groups:
            null = R[(R["count"] == n) & (R.diag == d) & (R.points == T)].Mean
            actual = B[
                (B.threshold == 25)
                & (B.pair == p)
                & (B.contrast == T)
                & (B.task == "Mean")
            ].delta.item()
            rows.append(
                [
                    p,
                    T,
                    actual,
                    len(null),
                    null.mean(),
                    null.std(),
                    (null < actual).mean() * 100,
                    (1 + (null >= actual).sum()) / (1 + len(null)),
                ]
            )
    df = pd.DataFrame(
        rows, columns="pair points delta draws mean sd percentile p".split()
    )
    df["q"] = bh(df.p)
    df.to_csv(D / "matched_random.csv", index=False)

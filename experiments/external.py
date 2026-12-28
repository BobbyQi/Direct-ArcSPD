"""Single-run external applications and one joint family of 33 tests."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from .data import Cohort
from .predict import save
from .statistics import stability, summarize

targets = ["Reasoning", "Lack of perseverance", "Perceived stress"]
groups = {
    "full": [0],
    "random": list(range(1, 11)),
    "block": [11, 12, 13],
    "down": [14, 15, 16, 17],
}
cond = list(groups)


def run(root, out):
    for name in ("abide", "lemon"):
        data = Cohort(name, root / name, out)
        x = data.features()
        ctrl = save(data, "external", "Cov", {"full": x["full"]})
        direct = save(data, "external", "Full", x)
        models = {"Cov": ctrl, "Full": direct}
        if name == "lemon":
            models["FC"] = save(data, "external", "FC", x)
        else:
            loso = {
                m: save(data, "loso", m, {"full": x["full"]}, loso=True) for m in models
            }
            summarize(data, "loso", loso, {"full": [0]})
        z = summarize(data, "external", models, groups)
        st = np.array([stability(x["full"], v) for v in x.values()])
        for c, idx in groups.items():
            z.loc[(z.model != "Cov") & (z.condition == c), ["cosine", "geometry"]] = st[
                idx
            ].mean(0)
        if name == "lemon":
            z["drop"] = z.groupby(["model", "target"]).r2.transform("first") - z.r2
            z["increment"] = (
                z.r2
                - z[z.model == "Cov"]
                .set_index("target")
                .r2.groupby(level=0)
                .first()
                .reindex(z.target)
                .values
            )
            z.loc[z.model != "Full", "increment"] = np.nan
        else:
            for k in ["auc", "balanced_accuracy"]:
                z[k + "_change"] = z[k] - z.groupby("model")[k].transform("first")
        z.to_csv(data.out / "external.csv", index=False)
        np.savez(
            out / (name + "_oof.npz"),
            site=data.groups,
            y=data.y,
            direct=direct.transpose(1, 0, 2, 3),
            cov=ctrl[:, 0],
            **({"fc": models["FC"].transpose(1, 0, 2, 3)} if name == "lemon" else {}),
        )
    stats(out)


def stats(D):
    rng = np.random.default_rng(20260404)
    B = 2000
    rows = []
    draws = []

    def test(dataset, c, t, v, d):
        low, high = np.percentile(d[1:], [2.5, 97.5])
        p = min(1, 2 * (1 + min(sum(d[1:] >= 0), sum(d[1:] <= 0))) / (B + 1))
        rows.append([dataset, c, t, v, d[0], low, high, p])
        draws.append(d[1:])

    o = np.load(D / "abide_oof.npz")
    y = o["y"][:, 0]
    P = y == 1
    N = ~P
    wa = np.ones((B + 1, len(y)))
    for ix in (
        pd.DataFrame({"s": o["site"], "y": y}).groupby(["s", "y"]).indices.values()
    ):
        wa[1:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), B)

    def auc(x):
        # Average paired concordance contributions over masks and repeats, including ties.
        d = x[:, :, P, 0][:, :, :, None] - x[:, :, N, 0][:, :, None, :]
        m = ((d > 0) + 0.5 * (d == 0)).mean((0, 1))
        return ((wa[:, P] @ m) * wa[:, N]).sum(1) / (P.sum() * N.sum())

    base = auc(o["direct"][[0]])
    for c in cond[1:]:
        test(
            "ABIDE",
            c,
            "ASD",
            "AUC perturbed - full",
            auc(o["direct"][groups[c]]) - base,
        )
    o = np.load(D / "lemon_oof.npz")
    y = o["y"]
    n = len(y)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, B)])
    sst = w @ (y * y) - (w @ y) ** 2 / n

    def score(x):
        return 1 - (w @ ((x - y) ** 2).mean((0, 1))) / sst

    b = score(o["cov"][None])
    for c, ix in groups.items():
        vals = score(o["direct"][ix]) - b
        for j, t in enumerate(targets):
            test("LEMON", c, t, "incremental R2", vals[:, j])
    for key in ["fc", "direct"]:
        b = score(o[key][[0]])
        for c in cond[1:]:
            d = b - score(o[key][groups[c]])
            for j, t in enumerate(targets):
                test("LEMON", c, t, key + " R2 drop", d[:, j])
    z = pd.DataFrame(
        rows, columns="dataset condition target contrast estimate low high p".split()
    )
    z["q"] = false_discovery_control(z.p.to_numpy(), method="bh")
    z.to_csv(D / "paired_statistics.csv", index=False)
    np.savez_compressed(
        D / "bootstrap.npz", draws=draws, abide_weights=wa[1:], lemon_weights=w[1:]
    )

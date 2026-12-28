"""Paper experiments on locally prepared cohorts."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh

from .data import Cohort
from .predict import predict, save
from .statistics import main_tests, metrics, paired, summarize


def permutation(d, x):
    """Freedman-Lane residual permutations within family-size strata."""
    z = np.c_[np.ones(d.n), d.cov]
    fitted = z @ np.linalg.lstsq(z, d.y, rcond=None)[0]
    e = d.y - fitted
    blocks = {}
    for g in np.unique(d.groups):
        ids = np.flatnonzero(d.groups == g)
        blocks.setdefault(len(ids), []).append(ids)
    rng = np.random.default_rng(2027 + 301 * 10000 + 773)
    bank = [d.y]
    for _ in range(500):
        b = np.empty_like(e)
        for rows in blocks.values():
            for i, j in zip(rows, rng.permutation(len(rows))):
                b[i] = e[rows[j]]
        bank.append(fitted + b)
    a = copy(d)
    a.y = np.hstack(bank)

    def score(m):
        return metrics(a.y, predict(a, x, m, 1)[0][0, 0]).reshape(501, 3, 3)

    v = score("Full")
    w = score("OLS")
    rows = []
    for name, u in [
        ("R2", v[:, :, 0]),
        ("r", v[:, :, 1]),
        ("increment", v[:, :, 0] - w[:, :, 0]),
    ]:
        p = (1 + (u[1:] >= u[0]).sum(0)) / 501
        for t, q in enumerate(bh(p)):
            rows.append([name, t, u[0, t], u[1:, t].mean(), p[t], q])
    pd.DataFrame(rows, columns="metric target observed null_mean p q".split()).to_csv(
        d.out / "permutation.csv", index=False
    )


def run(tag, root, out, weights=None):
    if tag == "external":
        from .external import run as external

        return external(root, out)
    name = "iq" if tag == "iq" else "hcp"
    d = Cohort(name, root / name, out)
    if tag == "network":
        from .network import run as network

        return network(d)
    if tag == "identification":
        from .identification import run as identify

        return identify(d)
    full = tag in ("main", "permutation", "iq", "comparison")
    x = d.features(duration=tag == "duration", full_only=full)
    if tag == "permutation":
        return permutation(d, x)
    groups = {"full": [0]}
    if tag == "duration":
        groups = {
            k: [i for i, a in enumerate(x) if a.startswith(k + "_")]
            for k in ["1x300", "1x600", "1x900", "1x1200", "4x300"]
        }
        groups["4x1200"] = [0]
    elif not full:
        groups = {k: [list(x).index(a) for a in v] for k, v in d.conditions.items()}
    methods = {
        "main": ["Mean", "Cov", "Static", "Full"],
        "iq": ["Cov", "Full"],
        "duration": ["FC", "Full"],
        "increment": ["OLS", "FC", "Full"],
        "ablation": [
            "Full",
            "SS256",
            "SS1200",
            "Uniform",
            "Length",
            "Agreement",
            "CorrLog",
            "Raw",
            "Linear",
            "RBF",
        ],
        "four": ["Full", "CorrKRR", "Tangent", "varconet"],
        "comparison": [
            "Full",
            "CorrKRR",
            "Tangent",
            "varconet",
            "Static",
            "cnn",
            "bnt",
            "bolt",
            "MOMENT",
        ],
    }[tag]
    outputs = {}
    for m in methods:
        if tag == "comparison" and m in methods[:4]:
            path = d.out / ("varconet.npz" if m == "varconet" else f"four_{m}.npz")
            if not path.exists():
                raise FileNotFoundError(
                    "Run four with these same inputs and output directory first"
                )
            with np.load(path) as archive:
                assert archive["labels"][0] == "full"
                outputs[m] = archive["pred"][:, :1]
            continue
        if m in ("cnn", "bnt", "bolt", "varconet"):
            from baselines.deep import run as deep

            outputs[m] = deep(d, m, list(x))
            continue
        features = x
        if m == "MOMENT":
            from baselines.deep import moment

            features = {"full": moment(d, weights)}
        elif m == "Static":
            features = {"full": d.edges()}
        elif m in ("Cov", "Mean", "OLS"):
            features = {"full": x["full"]}
        elif m not in ("Full", "FC", "Tangent", "Linear", "RBF"):
            features = d.features(m)
        outputs[m] = save(d, tag, m, features, 20 if tag == "main" else 5)
    z = summarize(d, tag, outputs, groups)
    if tag == "duration":
        base = z[z.condition == "1x1200"].set_index(["model", "target"]).r2
        z["retention_pct"] = [
            100 * r.r2 / base[r.model, r.target]
            if r.condition.startswith("1x") and base[r.model, r.target] > 0.001
            else np.nan
            for r in z.itertuples()
        ]
        z.to_csv(d.out / "duration.csv", index=False)
    if tag == "main":
        main_tests(d, outputs)
    if tag in ("four", "duration", "increment", "ablation"):
        paired(d, tag, outputs, groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "experiment",
        choices="main permutation duration increment four identification ablation comparison external iq network".split(),
    )
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--moment", type=Path, help="Local MOMENT base checkpoint directory")
    a = p.parse_args()
    run(a.experiment, a.data, a.out, a.moment)

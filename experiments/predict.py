"""Cross-fit on full scans. Query all test conditions with the same fold fit."""

import numpy as np
import pandas as pd

from baselines.ridge import ridge
from direct_arcspd.features import kernel, restore, tangent, transform, vector
from direct_arcspd.prediction import classifier, fit_krr, inner, select, splits


def predict(data, features, method="Full", repeats=5, loso=False):
    y = data.y
    hcp = data.name == "hcp"
    cov = None if method == "FC" else data.cov
    labels = list(features)
    out = np.full((1 if loso else repeats, len(labels), *y.shape), np.nan)
    selections = []
    kind = {
        "Linear": "linear",
        "RBF": "linear",
        "CorrKRR": "linear",
    }.get(method, "arc")
    ref = features["full"]
    if method == "CorrKRR":
        ref = ref.astype(float)
    K = (
        kernel(ref, kind=kind)
        if hcp
        else transform(kernel(ref, kind="linear").astype(float))
    )
    if hcp and method != "CorrKRR":
        K = K.astype("f")
    mats = logs = None
    if method == "Tangent":
        mats = np.stack([restore(x) for x in ref])
        logs = np.stack([vector(x) for x in mats])
    for r, f, i, j in splits(data, repeats, loso):
        rep = r - (301 if hcp else 1)
        folds = inner(data, i, 2027 + 10000 + f - 1 if loso else 2027 + 100 * r + f)
        if method == "Mean":
            out[rep, :, j] = y[i].mean(0)
            continue
        if method == "OLS":
            d = np.c_[np.ones(data.n), cov]
            out[rep, 0, j] = d[j] @ np.linalg.lstsq(d[i], y[i], rcond=None)[0]
            continue
        if data.name == "abide":
            ctrl = method == "Cov"
            model, c = classifier(data, None if ctrl else K, i, folds)
            selections.append([r, f, 0, c, None])
            for k, label in enumerate(labels):
                q = (
                    cov[j]
                    if ctrl
                    else transform(
                        kernel(features[label][j], ref[i], kind="linear").astype(float)
                    )
                )
                out[rep, k, j, 0] = model.decision_function(q)
            continue
        if method in ("Cov", "Static", "MOMENT"):
            x = cov if method == "Cov" else np.column_stack([ref, cov])
            out[rep, 0, j], a = ridge(x, y, i, j, folds)
            selections.extend([r, f, t, v, None] for t, v in enumerate(a))
            continue
        corr = method == "CorrKRR"
        alpha, g = select(
            data,
            K,
            i,
            folds,
            cov,
            "rbf" if method == "RBF" else "corr" if corr else kind,
            mats,
            logs,
        )
        selections.extend(
            [r, f, t, v, None if g is None else g[t]] for t, v in enumerate(alpha)
        )
        fit = ref[i] if mats is None else tangent(mats[i], logs[i])
        train = K[np.ix_(i, i)] if mats is None else kernel(fit)
        use_torch = hcp and not corr and mats is None
        models = []
        for gamma in [None] if g is None else g:
            a = train
            if gamma is not None:
                a = transform(train, "rbf", gamma)
                np.fill_diagonal(a, 1.0)
            models.append(
                fit_krr(a, y[i], alpha, None if cov is None else cov[i], use_torch)
            )
        for k, label in enumerate(labels):
            if label == "full":
                cross = (
                    K[np.ix_(j, i)]
                    if mats is None
                    else kernel(tangent(mats[j], logs[i]), fit)
                )
            else:
                z = features[label][j]
                if mats is not None:
                    z = tangent(np.stack([restore(x) for x in z]), logs[i])
                cross = (
                    kernel(z.astype(float) if corr else z, fit, kind)
                    if hcp
                    else transform(kernel(z, fit, "linear").astype(float))
                )
            if use_torch:
                cross = cross.astype("f")
            q = None if cov is None else cov[j]
            if g is None:
                out[rep, k, j] = models[0](cross, q)
            else:
                out[rep, k, j] = np.column_stack(
                    [
                        m(transform(cross, "rbf", g[t]).astype("f"), q)[:, t]
                        for t, m in enumerate(models)
                    ]
                )
    if not np.isfinite(out).all():
        raise ValueError("Incomplete held-out predictions")
    return out, selections


def save(data, tag, method, features, repeats=5, loso=False):
    stem = data.out / f"{tag}_{method}"
    out, sel = predict(data, features, method, repeats, loso)
    pd.DataFrame(
        sel, columns=["repeat", "fold", "target", "alpha_or_C", "gamma"]
    ).to_csv(stem.with_suffix(".csv"), index=False)
    np.savez(stem.with_suffix(".npz"), pred=out, labels=list(features))
    return out

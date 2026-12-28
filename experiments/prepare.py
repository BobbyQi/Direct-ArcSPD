"""Pack a private, QC-filtered, ordered CSV and aligned local run arrays."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(name, manifest, root, netmats=None):
    df = pd.read_csv(manifest, dtype={"group": str})
    folder = root / name
    folder.mkdir(parents=True, exist_ok=False)
    runs = 4 if name == "hcp" else 1
    lengths = df.length.to_numpy(int)
    matrix = np.lib.format.open_memmap(
        folder / "runs.npy",
        mode="w+",
        shape=(len(df), runs, max(lengths), 200),
        dtype="f",
    )
    for i, (path, T) in enumerate(zip(df.file, lengths)):
        f = manifest.parent / path
        x = (
            np.load(f, allow_pickle=False)
            if f.suffix == ".npy"
            else np.loadtxt(f, dtype="f")
        )
        if x.shape != (T * runs, 200) or not np.isfinite(x).all():
            raise ValueError(f"Invalid time series at row {i}")
        matrix[i, :, :T] = x.reshape(runs, T, 200)
    matrix.flush()
    if name == "hcp" and netmats:
        a = np.loadtxt(netmats, dtype="f").reshape(-1, 200, 200)
        i, j = np.triu_indices(200, 1)
        np.save(folder / "edges.npy", a[df.ptn_row.to_numpy(int)][:, i, j])
    if df.group.isna().any():
        raise ValueError("Missing group")
    c = df.filter(regex="^cov_").to_numpy(dtype="f" if name in ("hcp", "iq") else float)
    y = df.filter(regex="^y_").to_numpy(float)
    np.savez(
        folder / "cohort.npz",
        lengths=lengths,
        stats32=df.stats32.to_numpy(int).astype(bool)
        if name == "hcp"
        else np.zeros(len(df), bool),
        y=y,
        cov=c,
        groups=df.group.to_numpy(dtype=str),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["hcp", "abide", "iq", "lemon"])
    p.add_argument("manifest", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--netmats", type=Path)
    a = p.parse_args()
    prepare(a.dataset, a.manifest, a.data, a.netmats)

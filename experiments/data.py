"""Cohort interface and study-specific feature caches."""

from pathlib import Path

import numpy as np

from direct_arcspd.features import representation
from direct_arcspd.sampling import conditions, segment_label, segments


class Cohort:
    def __init__(self, name, path, out):
        self.name = name
        self.path = Path(path)
        self.out = Path(out) / name
        self.out.mkdir(parents=True, exist_ok=True)
        a = np.load(self.path / "cohort.npz", allow_pickle=False)
        self.stats32 = a["stats32"] if "stats32" in a else np.ones(len(a["y"]), bool)
        # Reject cached features if the ordered cohort or signal file changes.
        import hashlib

        sig = hashlib.sha256()
        for f in (
            self.path / "cohort.npz",
            self.path / "runs.npy",
            self.path / "edges.npy",
        ):
            if f.exists():
                with f.open("rb") as stream:
                    for block in iter(lambda: stream.read(4 * 1024**2), b""):
                        sig.update(block)
        marker = self.out / "input.sha256"
        if marker.exists() and marker.read_text() != sig.hexdigest():
            raise ValueError("Cohort changed. Choose a new output directory.")
        marker.write_text(sig.hexdigest())
        self.y = a["y"].astype(float)
        self.cov = a["cov"]
        self.groups = a["groups"]
        self.n = len(self.y)
        count, cols = {
            "hcp": (991, 3),
            "abide": (736, 1),
            "iq": (593, 3),
            "lemon": (197, 3),
        }[name]
        if (
            self.y.shape != (count, cols)
            or self.groups.shape != (count,)
            or self.cov.ndim != 2
            or len(self.cov) != count
            or not all(np.isfinite(x).all() for x in (self.y, self.cov))
        ):
            raise ValueError("Unexpected cohort shape or non-finite values")
        if (
            name != "lemon"
            and len(np.unique(self.groups)) != {"hcp": 428, "abide": 19, "iq": 13}[name]
        ):
            raise ValueError("Check group codes")
        self.raw = np.load(self.path / "runs.npy", mmap_mode="r")
        self.lengths = a["lengths"].astype(int)
        if (
            self.raw.shape[:2] != (count, 4 if name == "hcp" else 1)
            or self.raw.shape[-1] != 200
            or self.lengths.shape != (count,)
            or min(self.lengths) < 4
            or max(self.lengths) > self.raw.shape[2]
        ):
            raise ValueError("Invalid run dimensions")
        if name in ("hcp", "lemon") and not np.all(
            self.lengths == (1200 if name == "hcp" else 652)
        ):
            raise ValueError("Unexpected length")
        self.conditions = conditions(name != "hcp")

    def runs(self, i):
        return self.raw[i, :, : self.lengths[i]].astype("f")

    def series(self, i):
        x = self.runs(i)
        if self.name == "hcp":
            sd = x.std(1, keepdims=True, dtype=float)
            mean = x.mean(1, keepdims=True, dtype=float)
            if self.stats32[i]:
                mean, sd = mean.astype("f"), sd.astype("f")
            sd[sd < 1e-6] = 1
            x = ((x - mean) / sd).clip(-12, 12).astype("f2").astype("f")
        return x

    def features(self, variant="Full", duration=False, full_only=False):
        folder = self.out / variant
        folder.mkdir(exist_ok=True)
        jobs = {"full": None}
        if duration:
            jobs.update({segment_label(*t): t for t in segments()})
        elif not full_only:
            jobs.update({k: None for keys in self.conditions.values() for k in keys})
        for key, seg in jobs.items():
            path = folder / (key + ".npy")
            if path.exists():
                continue
            print("Extracting", variant, key, flush=True)
            values = []
            for i in range(self.n):
                x = self.series(i)
                if seg:
                    T, s, r = seg
                    x = (x if r == 4 else x[r : r + 1])[:, s : s + T]
                values.append(
                    representation(
                        x,
                        "abide" if self.name == "iq" else self.name,
                        "full" if seg else key,
                        i,
                        variant,
                    )
                )
            np.save(path.with_suffix(".part.npy"), np.stack(values))
            path.with_suffix(".part.npy").replace(path)
        return {k: np.load(folder / (k + ".npy"), mmap_mode="r") for k in jobs}

    def edges(self):
        z = np.load(self.path / "edges.npy")
        if z.shape != (self.n, 19900):
            raise ValueError("Expected upper triangle of netmats1")
        return z.astype("f")

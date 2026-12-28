"""Render the archived comparison and cross-session layouts from local outputs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.lines import Line2D

INK = "#192B39"
MUTED = "#4A606F"
TEAL = "#087C80"


def set_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#9BAEB9",
            "axes.linewidth": 0.65,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig, out, name):
    for suffix, options in (("pdf", {}), ("png", {"dpi": 450})):
        fig.savefig(out / f"{name}.{suffix}", **options)
    plt.close(fig)


order = ["Direct-ArcSPD", "Tangent-space FC", "VarCoNet + KRR", "Correlation KRR"]
cols = ["full", "short", "random", "block", "down"]
colnames = ["Full", "300 pts", "60%\nrandom", "60%\nblock", "4×\ndown"]
tests = [
    "300-point window",
    "60% random removal",
    "60% block deletion",
    "4× downsampling",
]
ink = "#172e40"
sea = "#076c72"
rust = "#a05029"
gray = "#59707f"


def comparison(source, out):
    names = dict(zip(["Full", "Tangent", "varconet", "CorrKRR"], order))
    values = (
        pd.read_csv(source / "four_drops.csv").set_index("method").rename(index=names)
    )
    p = (
        pd.read_csv(source / "four_paired.csv")
        .query("contrast == 'drop_reduction' and condition != 'mean'")
        .rename(columns={"method": "competitor"})
    )
    p["competitor"] = p["competitor"].map(names)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": gray,
            "ytick.color": ink,
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(8.65, 5.2), facecolor="white")
    for left, width, letter, title, metric, cs, hs, cmap in [
        (
            0.201,
            0.412,
            "A",
            "Mean out-of-fold R²  ↑",
            "mean",
            cols,
            colnames,
            ["#f2f7f8", "#9fd7d5", "#07666e"],
        ),
        (
            0.645,
            0.33,
            "B",
            "Loss from full R²  ↓",
            "drop_mean",
            cols[1:],
            colnames[1:],
            ["#fbf8f2", "#efca9e", "#a04723"],
        ),
    ]:
        ax = fig.add_axes([left, 0.582, width, 0.249])
        val = values.loc[
            order, cs if metric == "mean" else ["drop_" + c for c in cs]
        ].to_numpy()
        cm = LinearSegmentedColormap.from_list("grad", cmap)
        lo = min(0, val.min()) if letter == "B" else val.min()
        hi = val.max()
        for (i, j), v in np.ndenumerate(val):
            z = (v - lo) / (hi - lo)
            ax.add_patch(Rectangle((j, i), 1, 1, fc=cm(z), ec="white", lw=1.4))
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{v:.4f}".replace("-", "−"),
                va="center",
                ha="center",
                color="white" if z > 0.74 else ink,
                fontsize=8.2,
            )
        ax.set(xlim=(0, len(cs)), ylim=(4, 0))
        ax.set_xticks(np.arange(len(cs)) + 0.5, labels=hs, fontsize=7.6)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        ax.set_yticks(np.arange(4) + 0.5, labels=order if letter == "A" else [""] * 4)
        if letter == "A":
            ax.get_yticklabels()[0].set_weight("bold")
        for side in ax.spines.values():
            side.set_visible(False)
        fig.text(left, 0.95, letter, fontsize=11, fontweight="bold", color=sea)
        fig.text(left + 0.029, 0.95, title, fontsize=9.5, fontweight="bold")
    fig.add_artist(Line2D([0.027, 0.975], [0.536, 0.536], color="#c3cfd5", lw=0.75))
    fig.text(0.026, 0.476, "C", fontsize=11, fontweight="bold", color=sea)
    fig.text(
        0.056,
        0.476,
        "Difference in R² loss relative to Direct-ArcSPD",
        fontsize=9.5,
        fontweight="bold",
    )
    mid = max(
        0.01, np.ceil(np.max(np.abs(p[["low", "high"]].to_numpy())) / 0.005) * 0.005
    )
    for k, m in enumerate(order[1:]):
        ax = fig.add_axes([0.201 + 0.265 * k, 0.143, 0.242, 0.243])
        z = p[p.competitor == m].set_index("condition").loc[cols[1:]]
        ax.set(xlim=(-mid, mid), ylim=(3.5, -0.5))
        for y in [0, 2]:
            ax.axhspan(y - 0.5, y + 0.5, color="#f2f5f7", zorder=0)
        ax.axvline(0, color="#758690", ls=(0, (3, 2)), lw=0.9)
        for i, (_, r) in enumerate(z.iterrows()):
            color = sea if r.delta > 0 else rust
            ax.plot([r.low, r.high], [i, i], lw=1.35, c=color, solid_capstyle="round")
            ax.scatter(
                r.delta,
                i,
                s=27,
                facecolors=color,
                edgecolors=color,
                lw=1.15,
                zorder=4,
            )
        ax.set_title(m, pad=7, fontsize=8.4, fontweight="bold")
        ax.set_yticks(range(4), labels=tests if k == 0 else [""] * 4, fontsize=7.9)
        ax.set_xticks([-mid * 0.8, 0, mid * 0.8])
        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda v, pos: "0" if abs(v) < 1e-7 else f"{v:+.3f}".replace("-", "−")
            )
        )
        ax.tick_params(length=0, pad=4)
        ax.tick_params(axis="x", labelsize=7.5)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.text(
        0.205,
        0.044,
        "←  Smaller loss for comparator",
        color=rust,
        fontsize=8.2,
        ha="left",
    )
    fig.text(
        0.971,
        0.044,
        "Smaller loss for Direct-ArcSPD  →",
        color=sea,
        fontsize=8.2,
        ha="right",
    )
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / ("Figure4." + ext), dpi=500)
    plt.close(fig)


def sessions(source, out):
    set_style()
    methods = {
        "OAS": ("OAS functional connectivity", "#6C7184"),
        "CorrLog": ("Correlation Log-SPD", "#A56137"),
        "DirectLog": ("Direct Log-SPD", TEAL),
    }
    rank_limits = np.arange(1, 11)
    ranks = pd.read_csv(source / "topk.csv").pivot(
        index="rank", columns="method", values="accuracy"
    )
    curves = {m: ranks.loc[rank_limits, m].to_numpy() for m in methods}
    display = np.linspace(0, 990, 72, dtype=int)
    similarities = {
        m: np.load(source / (m + "_similarity.npy"), mmap_mode="r")[
            np.ix_(display, display)
        ]
        for m in ("CorrLog", "DirectLog")
    }
    fig = plt.figure(figsize=(8.85, 3.37))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1, 1, 1.29],
        left=0.075,
        right=0.978,
        top=0.85,
        bottom=0.255,
        wspace=0.34,
    )
    low = min(a.min() for a in similarities.values())
    high = max(a.max() for a in similarities.values())
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for letter, ax, (model, matrix) in zip("AB", axes[:2], similarities.items()):
        map_artist = ax.imshow(
            matrix,
            cmap="cividis",
            interpolation="nearest",
            vmin=low,
            vmax=high,
            origin="upper",
        )
        ax.set_title(
            f"{letter}   {methods[model][0]}",
            loc="left",
            pad=9,
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set(xticks=[], yticks=[], xlabel="REST1 participants")
    axes[0].set_ylabel("REST2 participants")
    colorbar = fig.colorbar(
        map_artist,
        cax=fig.add_axes([0.147, 0.111, 0.303, 0.024]),
        orientation="horizontal",
    )
    colorbar.ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    colorbar.ax.tick_params(labelsize=7.5, length=2)
    colorbar.set_label(
        "Cross-scan cosine similarity · diagonal marks same participant",
        fontsize=7.5,
        labelpad=3,
    )
    colorbar.outline.set_visible(False)

    ax = axes[2]
    ax.set_title(
        "C   Correct-match rank (n = 991)",
        loc="left",
        pad=9,
        fontsize=9.5,
        fontweight="bold",
    )
    for model, (label, color) in methods.items():
        curve = curves[model]
        ax.step(
            rank_limits,
            curve * 100,
            where="post",
            linewidth=1.55,
            color=color,
            label=label,
        )
        ax.scatter(1, curve[0] * 100, s=20, color=color, zorder=4)
    ax.set(
        xlabel="Maximum rank",
        ylabel="Correct matches (%)",
        xlim=(0.72, 10.08),
        ylim=(80, 101.15),
        xticks=[1, 2, 3, 5, 10],
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E1E8EC", lw=0.65)
    ax.tick_params(length=3, labelsize=8)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=7.2,
        handlelength=1.5,
        handletextpad=0.55,
    )
    save_figure(fig, out, "Figure_6")


def panels(*titles, height=3.3):
    fig, axes = plt.subplots(1, len(titles), figsize=(9, height), layout="constrained")
    for letter, ax, title in zip("ABC", axes, titles):
        ax.set_title(f"{letter}   {title}", loc="left", fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def means(source, name):
    data = pd.read_csv(source / f"{name}.csv")
    return data[data.target == "mean"].pivot(
        index="condition", columns="model", values="r2"
    )


def duration(source, out):
    data = means(source, "duration")[["FC", "Full"]]
    data.columns = ["FC only", "FC + covariates"]
    fig, (a, b) = panels("Single-run prediction", "Matched observation time")
    durations = [300, 600, 900, 1200]
    z = data.loc[[f"1x{x}" for x in durations]].copy()
    z.index = durations
    z.plot(ax=a, marker="o", color=[TEAL, rust], xticks=durations)
    data.loc[["1x1200", "4x300"]].plot.bar(
        ax=b, color=[TEAL, rust], rot=0, legend=False
    )
    a.set(xlabel="Time points per run", ylabel="Mean out-of-fold R²")
    b.set(xlabel="14.4 min", ylabel="Mean out-of-fold R²")
    save_figure(fig, out, "Figure2")


def incremental(source, out):
    fig, (a, b) = panels("Prediction by input", "Incremental R² retained")
    z = means(source, "increment").loc[cols, ["OLS", "FC", "Full"]]
    z.columns = ["Covariates", "FC only", "Combined"]
    z.index = colnames
    z.plot.bar(ax=a, rot=0, color=[MUTED, TEAL, rust])
    a.set(ylabel="Mean out-of-fold R²")
    a.legend(fontsize=7, ncol=3, loc="upper center")
    a.set_ylim(top=a.get_ylim()[1] * 1.2)
    ci = (
        pd.read_csv(source / "increment_ci.csv")
        .query("task==3")
        .set_index("condition")
        .loc[cols[1:]]
    )
    b.axvline(100, color=MUTED, ls="--")
    b.hlines(tests, ci.low_pct, ci.high_pct, color=TEAL)
    b.scatter(ci.retention, tests, color=TEAL)
    b.invert_yaxis()
    b.set_xlabel("Retention (%)")
    save_figure(fig, out, "Figure3")


def identification(source, out):
    fig, (a, b) = panels("Four-run reference consistency", "Single-run identification")
    z = (
        pd.read_csv(source / "four_run_reference.csv")
        .groupby("points")[["cosine", "geometry"]]
        .mean()
    )
    z.columns = ["Cosine", "Geometry ρ"]
    z.plot(ax=a, marker="o", color=[TEAL, rust])
    q = pd.read_csv(source / "identification.csv")
    q = q[~q.same_run]
    b.plot(q.points, 100 * q.top1_equal, "o-", color=TEAL)
    for ax in (a, b):
        ax.set(xlabel="Time points per run", xticks=z.index)
    b.set(ylabel="Top-1 accuracy (%)", ylim=(0, 100))
    save_figure(fig, out, "Figure5")


def ablation(source, out):
    fig, (a, b) = panels(
        "Decrease from full duration", "Direct minus Correlation Log-SPD", height=4
    )
    z = pd.read_csv(source / "ablation_drops.csv").set_index("method")
    im = a.imshow(z[["drop_" + c for c in cols[1:]]], aspect="auto", cmap="YlGnBu")
    a.set_yticks(range(len(z)), z.index)
    a.set_xticks(range(4), colnames[1:])
    fig.colorbar(im, ax=a, label="Mean R² decrease")
    ci = (
        pd.read_csv(source / "ablation_paired.csv")
        .query("method=='CorrLog' and contrast=='absolute'")
        .set_index("condition")
        .loc[cols]
    )
    b.axvline(0, color=MUTED, ls="--")
    for label, r in zip(colnames, ci.itertuples()):
        b.plot([r.low, r.high], [label, label], color=TEAL)
        b.scatter(
            r.delta,
            label,
            edgecolors=TEAL,
            facecolors=TEAL if r.q < 0.05 else "white",
            zorder=3,
        )
    b.invert_yaxis()
    b.set_xlabel("Difference in mean R²")
    save_figure(fig, out, "Figure7")


def network(source, out):
    fig, (a, b, c) = panels(
        "Cross-run stability", "Feature removal", "Matched random removals", height=6
    )
    s = pd.read_csv(source / "network_stability.csv").query("threshold==25")
    g = s.pivot(index="pair", columns="points", values="geometry")
    g["Top-1"] = s[s.points == 300].set_index("pair").top1_equal
    im = a.imshow(g, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    a.set_yticks(range(len(g)), g.index, fontsize=7)
    a.set_xticks(range(5), g.columns, rotation=45)
    fig.colorbar(im, ax=a, orientation="horizontal", fraction=0.045)
    q = pd.read_csv(source / "network_ablation.csv").query(
        "threshold==25 and task=='Mean'"
    )
    b.axvline(0, color=MUTED, lw=0.7)
    for t, color in zip(["300", "1200"], [TEAL, rust]):
        v = q[q.contrast == t].set_index("pair").loc[g.index]
        b.scatter(v.delta, range(len(g)), s=17, color=color, label=t)
    b.set(ylim=a.get_ylim(), yticks=[], xlabel="Mean ΔR²")
    b.legend()
    m = pd.read_csv(source / "matched_random.csv")
    m.index = m.pair + "\n" + m.points.astype(str)
    m[["delta", "mean", "maximum"]].rename(
        columns={"delta": "Observed", "mean": "Random mean", "maximum": "Random max"}
    ).plot.barh(ax=c, color=[TEAL, MUTED, rust])
    c.set_xlabel("Mean ΔR²")
    c.legend(fontsize=7)
    save_figure(fig, out, "Figure8")


if __name__ == "__main__":
    plots = {
        2: duration,
        3: incremental,
        4: comparison,
        5: identification,
        6: sessions,
        7: ablation,
        8: network,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=int, choices=plots)
    parser.add_argument("--source", type=Path, default=Path("outputs/hcp"))
    parser.add_argument("--out", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_style()
    plots[args.figure](args.source, args.out)

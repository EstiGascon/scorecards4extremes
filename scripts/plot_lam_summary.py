#!/usr/bin/env python
"""Summary figures of the LAM vs Global DT scorecards (source: harp_sqlite).

Collects the scores_by_leadtime CSVs of all configs made by make_lam_vs_gdt_longrun.py
and make_lam_heatwave_summer26.py into four figures:

  lam_summary_202507.png, lam_summary_202411.png, lam_summary_heatwaveSummer26.png
      one per experiment; panels ETS and twMAE; rows = variable and threshold;
      columns = LAM x terrain x forecast day. Colour = relative difference LAM vs
      Global DT in % (blue = LAM better, as in the other scorecards), number = LAM
      minus Global DT in score units, box = significant (paired date-block bootstrap).
  lam_summary_bias.png
      mean error of the daily values of the Global DT and each LAM, forecast days 1-2 averaged.

Usage: python scripts/plot_lam_summary.py [--out results/lam_vs_gdt_summary]
"""
import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from plot_combined_variables import CMAP  # noqa: E402  scorecard palette, blue = better

TERRAIN = ["flat", "hilly", "complex"]
DAYS = [1, 2]
MODELS = {"HAR": "HARMONIE-AROME", "ARO": "AROME", "ALA": "ALARO"}
MIN_EVENTS = 50
# experiment -> (title, model suffix, results suffix, [(config label, row label)])
EXPERIMENTS = {
    "202507": ("July 2025 long run", "_v5", "202507_longrun", [
        ("mx2t_p99obsclim", "Max T ≥ p99 (6-hourly)"), ("mx2t_fixed30", "Max T ≥ 30 °C (6-hourly)"),
        ("mx2t_hourly_fixed30", "Max T ≥ 30 °C (hourly)"), ("mn2t_p1obsclim", "Min T ≤ p1 (6-hourly)"),
        ("mn2t_hourly_fixed20", "Min T ≥ 20 °C (hourly)"), ("mx10ff_p99obsclim", "Max wind ≥ p99 (6-hourly)"),
        ("mx10ff_hourly_fixed12", "Max wind ≥ 12 m/s (hourly)"), ("tp24_p99obsclim", "Rain 24 h ≥ p99"),
        ("tp24_fixed30", "Rain 24 h ≥ 30 mm")]),
    "202411": ("November 2024 long run", "_v5", "202411_longrun", [
        ("mx2t_p99obsclim", "Max T ≥ p99 (6-hourly)"), ("mn2t_p1obsclim", "Min T ≤ p1 (6-hourly)"),
        ("mn2t_hourly_fixedm5", "Min T < −5 °C (hourly)"), ("mx10ff_p99obsclim", "Max wind ≥ p99 (6-hourly)"),
        ("mx10ff_hourly_fixed12", "Max wind ≥ 12 m/s (hourly)"), ("tp24_p99obsclim", "Rain 24 h ≥ p99"),
        ("tp24_fixed30", "Rain 24 h ≥ 30 mm")]),
    "heatwaveSummer26": ("Heatwave forecasts, summer 2026 (each LAM has its own events)", "", "heatwaveSummer26", [
        ("mx2t_hourly_fixed30", "Max T ≥ 30 °C (hourly)"), ("mn2t_hourly_fixed20", "Min T ≥ 20 °C (hourly)")]),
}
BIAS_ROWS = {  # config label per experiment -> (row label, unit, colour limit)
    "202507": [("mx2t_hourly_fixed30", "Max T", "°C", 3), ("mn2t_hourly_fixed20", "Min T", "°C", 3),
               ("mx10ff_hourly_fixed12", "Max wind", "m/s", 3), ("tp24_fixed30", "Rain 24 h", "mm", 3)],
    "202411": [("mx2t_p99obsclim", "Max T (6-hourly)", "°C", 3), ("mn2t_hourly_fixedm5", "Min T", "°C", 3),
               ("mx10ff_hourly_fixed12", "Max wind", "m/s", 3), ("tp24_fixed30", "Rain 24 h", "mm", 3)],
    "heatwaveSummer26": [("mx2t_hourly_fixed30", "Max T", "°C", 3), ("mn2t_hourly_fixed20", "Min T", "°C", 3)],
}


def load(exp):
    """Long table: config, model, terrain, day and all score columns."""
    _, msuf, rsuf, rows = EXPERIMENTS[exp]
    labels = {c for c, _ in rows} | {r[0] for r in BIAS_ROWS[exp]}
    out = []
    for cfg in labels:
        for m in MODELS:
            for t in TERRAIN:
                f = glob.glob(str(REPO / "results" / f"{cfg}_{m}{msuf}_vs_gdt_{rsuf}" / f"scores_by_leadtime_*_{t}.csv"))
                if len(f) != 1:
                    print(f"  missing: {cfg} {m} {t}")
                    continue
                out.append(pd.read_csv(f[0]).assign(config=cfg, model=m, terrain=t))
    return pd.concat(out, ignore_index=True)


CELL_H, HEAD_H, LEFT, WIDTH = 0.42, 1.25, 2.6, 10.4      # inches


def layout(row_counts, top=0.55, bottom=0.55):
    """Figure with one axes per panel, rows of equal height in every panel; returns (fig, axes, colour bar axes)."""
    h = top + bottom + sum(HEAD_H + n * CELL_H for n in row_counts)
    w = LEFT + WIDTH + 1.3
    fig = plt.figure(figsize=(w, h))
    axes, y = [], h - top
    for n in row_counts:
        y -= HEAD_H + n * CELL_H
        axes.append(fig.add_axes([LEFT / w, y / h, WIDTH / w, n * CELL_H / h]))
    bar = min(3.2, h - 1.6)
    cax = fig.add_axes([(LEFT + WIDTH + 0.25) / w, (h - bar) / 2 / h, 0.16 / w, bar / h])
    return fig, axes, cax


def panel_title(ax, text):
    ax.annotate(text, (0, 1), xytext=(0, 62), xycoords="axes fraction", textcoords="offset points",
                fontsize=11, fontweight="bold", ha="left", va="bottom")


def header(ax, groups, sub, subsub):
    """Column headers: groups (models) over sub (terrain) over subsub (days or models)."""
    def put(x, dy, text, **kw):
        ax.annotate(text, (x, -0.5), xytext=(0, dy), textcoords="offset points", ha="center", va="bottom", **kw)
    n2 = len(sub) * len(subsub)
    for g, name in enumerate(groups):
        x0 = g * n2
        put(x0 + n2 / 2 - 0.5, 36, name, fontsize=10, fontweight="bold")
        for k, sname in enumerate(sub):
            put(x0 + k * len(subsub) + len(subsub) / 2 - 0.5, 19, sname, fontsize=8.5)
            for q, d in enumerate(subsub):
                put(x0 + k * len(subsub) + q, 4, d, fontsize=7.5, color="0.35")
        if g:
            ax.axvline(x0 - 0.5, color="white", lw=5)
    for k in range(1, len(groups) * len(sub)):
        if k % len(sub):
            ax.axvline(k * len(subsub) - 0.5, color="white", lw=2.2)


def panel(ax, data, rows, score, limit):
    """One scorecard panel; returns the image for the colour bar."""
    higher_better = score == "ETS"
    cols = [(m, t, d) for m in MODELS for t in TERRAIN for d in DAYS]
    C = np.full((len(rows), len(cols)), np.nan)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    cells = data.set_index(["config", "model", "terrain", "forecast_day"])
    for i, (cfg, _) in enumerate(rows):
        for j, key in enumerate(cols):
            if (cfg, *key) not in cells.index:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="0.5")
                continue
            r = cells.loc[(cfg, *key)]
            a, b = r[f"{score}_fc1"], r[f"{score}_fc2"]
            if not (np.isfinite(a) and np.isfinite(b)) or a == 0:
                ax.text(j, i, "–", ha="center", va="center", fontsize=9, color="0.5")
                continue
            C[i, j] = 100 * (b - a) / abs(a) * (1 if higher_better else -1)
    im = ax.imshow(np.clip(C, -limit, limit), cmap=CMAP, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
    for i, (cfg, _) in enumerate(rows):
        for j, key in enumerate(cols):
            if not np.isfinite(C[i, j]):
                continue
            r = cells.loc[(cfg, *key)]
            few = r["n_exceedances"] < MIN_EVENTS
            dark = abs(C[i, j]) > 0.6 * limit
            d = r[f"{score}_fc2"] - r[f"{score}_fc1"]
            txt = f"{d:+.3f}" if 0 < abs(d) < 0.005 else f"{d:+.2f}"   # small scores keep a digit
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5 if len(txt) > 5 else 7.5,
                    color=("0.82" if dark else "0.45") if few else "white" if dark else "0.1",
                    style="italic" if few else "normal")
            if bool(r[f"{score}_is_significant"]):
                ax.add_patch(Rectangle((j - 0.44, i - 0.42), 0.88, 0.84, fill=False, ec="black", lw=1.4))
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", axis="y", color="white", lw=1.5)
    ax.tick_params(length=0, which="both")
    for s in ax.spines.values():
        s.set_visible(False)
    header(ax, list(MODELS.values()), TERRAIN, [f"D{d}" for d in DAYS])
    return im


def scorecard(exp, out, limit=40):
    title, _, _, rows = EXPERIMENTS[exp]
    data = load(exp)
    n = len(rows)
    fig, axes, cax = layout([n, n])
    for ax, score, name in zip(axes, ("ETS", "twMAE"), ("ETS (event detection; higher is better)",
                                                         "twMAE (threshold-weighted mean absolute error; lower is better)")):
        im = panel(ax, data, rows, score, limit)
        panel_title(ax, name)
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label("LAM vs Global DT (%)\nred: LAM worse   blue: LAM better", fontsize=9)
    fig.suptitle(f"LAM vs Global DT (reference) — {title}", fontsize=13, fontweight="bold", x=0.02, ha="left", y=0.995, va="top")
    fig.text(0.02, 0.005, f"Number: LAM minus Global DT in score units. Box: difference significant at 95 % (paired date-block bootstrap).\n"
             f"Grey italic: fewer than {MIN_EVENTS} observed events. D1, D2: forecast days 1 and 2. Station observations, WOW stations excluded.",
             fontsize=8, color="0.25", va="bottom")
    f = out / f"lam_summary_{exp}.png"
    fig.savefig(f, dpi=170, facecolor="white")
    plt.close(fig)
    print(f.relative_to(REPO))


def bias(out):
    exps = list(EXPERIMENTS)
    heights = [len(BIAS_ROWS[e]) for e in exps]
    fig, axes, cax = layout(heights)
    cols = [(m, t, s) for m in MODELS for t in TERRAIN for s in ("fc1", "fc2")]
    for ax, exp in zip(axes, exps):
        data = load(exp).groupby(["config", "model", "terrain"])[["bias_fc1", "bias_fc2"]].mean()
        rows = BIAS_ROWS[exp]
        C = np.full((len(rows), len(cols)), np.nan)
        V = C.copy()
        for i, (cfg, _, _, lim) in enumerate(rows):
            for j, (m, t, s) in enumerate(cols):
                if (cfg, m, t) in data.index:
                    V[i, j] = data.loc[(cfg, m, t), f"bias_{s}"]
                    C[i, j] = V[i, j] / lim
        im = ax.imshow(np.clip(C, -1, 1), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
        for i in range(len(rows)):
            for j in range(len(cols)):
                if np.isfinite(V[i, j]):
                    ax.text(j, i, f"{V[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(C[i, j]) > 0.6 else "0.1")
        ax.set_yticks(range(len(rows)), [f"{lab} ({u})" for _, lab, u, _ in rows], fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", axis="y", color="white", lw=1.5)
        ax.tick_params(length=0, which="both")
        for s in ax.spines.values():
            s.set_visible(False)
        header(ax, list(MODELS.values()), TERRAIN, ["GDT", "LAM"])
        panel_title(ax, EXPERIMENTS[exp][0])
    cb = fig.colorbar(im, cax=cax, extend="both", ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["−3", "0", "+3"])
    cb.set_label("Mean error (°C, m/s or mm)\nblue: forecast too low   red: too high", fontsize=9)
    fig.suptitle("Mean error of the daily values (forecast minus observation), forecast days 1–2 averaged",
                 fontsize=13, fontweight="bold", x=0.02, ha="left", y=0.995, va="top")
    fig.text(0.02, 0.005, "GDT: Global DT scored on the same stations and dates as the LAM to its right.\n2 m temperature is "
             "lapse-rate corrected to the station height. Daily values from hourly data unless stated.", fontsize=8, color="0.25", va="bottom")
    f = out / "lam_summary_bias.png"
    fig.savefig(f, dpi=170, facecolor="white")
    plt.close(fig)
    print(f.relative_to(REPO))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/lam_vs_gdt_summary")
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    for e in EXPERIMENTS:
        scorecard(e, out)
    bias(out)

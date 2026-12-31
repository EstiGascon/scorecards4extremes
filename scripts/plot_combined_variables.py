#!/usr/bin/env python
"""One summary scorecard for several variables at a single forecast day.

Rows are scores (e.g. ETS, PSS, twMAE); columns are variables x orography types
(e.g. mx2t | tp24 | mx10ff | mn2t, each split FLAT | COMPLEX). Each cell is the
% difference of model 2 vs model 1, computed exactly as in the per-variable
heatmaps (src/plot.py), so blue = model 2 better and red = model 2 worse for
every score. A black box marks a difference significant at the bootstrap level.

Reads the scores_by_leadtime CSVs already written by one scoring run per
variable, as listed in a spec file:

    title: "..."                    # optional
    forecast_day: 3
    scores: [ETS, PSS, twMAE]
    color_limit: 30                 # shared +/- % colour range
    output_dir: results/<name>
    variables:
      - config: configs/deterministic/<config>.yaml
        label: "Max 2 m T > p99"

Usage:
    python scripts/plot_combined_variables.py <spec.yaml> [--only-if-complete]

--only-if-complete exits quietly (status 0) while any input CSV is still missing,
so it can be queued after each variable's scoring job and only the last one draws.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
import plot  # noqa: E402

# Skill-score palette from plot.create_smooth_multicolumn_heatmap (red = worse, blue = better).
_PALETTE = [
    "#aa0000", "#b2210e", "#b9341c", "#c14329", "#c85235", "#cf6043",
    "#d56d4f", "#db7a5d", "#e1876a", "#e69478", "#eba086", "#f0ad94",
    "#f4bba2", "#f8c7b1", "#fbd5c0", "#d3d3d3",
    "#a7e4fd", "#a0d8fa", "#99ccf7", "#92c0f4", "#8ab3f1", "#83a8ee",
    "#7a9ceb", "#7291e7", "#6886e4", "#5f7be1", "#546fdd", "#4865da",
    "#3a5ad6", "#274ed3", "#0044cf",
]
CMAP = LinearSegmentedColormap.from_list("better_blue", _PALETTE)


def _abs(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _csv_path(cfg, orog):
    d = _abs(cfg["save"]["output_directory"])
    files = sorted(d.glob(f"scores_by_leadtime_{cfg['variable']}*_{orog}.csv"))
    return files[0] if len(files) == 1 else None


def _pct_diff(score, fc1, fc2):
    """Same formulas as plot.create_smooth_multicolumn_heatmap."""
    if score in plot._SIGNED_SCORES:
        return float(plot._signed_pct(score, [fc1], [fc2])[0])
    if score in plot._ERROR_SCORES or score in plot._BOUNDED_ERROR_SCORES or score in plot._HIGHER_IS_BETTER_SCORES:
        return (fc2 - fc1) / fc1 * 100 if fc1 else np.nan
    return (fc2 - fc1) / (1 - fc1) * 100 if fc1 != 1 else np.nan


def _better_sign(score):
    """+1 if a positive % means model 2 is better, -1 if a negative % does."""
    if score in plot._ERROR_SCORES or score in plot._BOUNDED_ERROR_SCORES:
        return -1
    return 1


def _plot_single_score_grid(spec, score, columns, pct, sig, nexc, limit, day, out_dir):
    """Publication-style grid for one score: rows = variables, columns = orography.
    Cells show only the % change of model 2 vs model 1; significant values are bold.
    With spec["show_counts"], each cell also gives its number of observed events
    (nexc, one per entry of `columns`).
    Colour: blue = model 2 better (lower error / higher skill)."""
    labels = list(dict.fromkeys(c["label"] for c in columns))
    orogs = list(dict.fromkeys(c["orog"] for c in columns))
    n_r, n_c = len(labels), len(orogs)
    P = np.full((n_r, n_c), np.nan)
    S = np.zeros((n_r, n_c), bool)
    N = np.full((n_r, n_c), np.nan)
    show_n = bool(spec.get("show_counts")) and nexc is not None
    for k, c in enumerate(columns):
        i, j = labels.index(c["label"]), orogs.index(c["orog"])
        P[i, j], S[i, j] = pct[k], sig[k]
        if show_n:
            N[i, j] = nexc[k]

    error_score = _better_sign(score) < 0
    cmap = CMAP.reversed() if error_score else CMAP   # scorecard palette; blue = better
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    cell = 1.35
    horiz = n_r < 2               # a single row leaves no room for a vertical colour bar
    bottom = 1.25 if horiz else 0.3
    fig_w, fig_h = cell * n_c + (2.9 if horiz else 3.6), cell * n_r + bottom + 0.7
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([2.55 / fig_w, bottom / fig_h, cell * n_c / fig_w, cell * n_r / fig_h])
    im = ax.imshow(np.clip(P, -limit, limit), cmap=cmap, vmin=-limit, vmax=limit,
                   aspect="equal", interpolation="nearest")
    for i in range(n_r):
        for j in range(n_c):
            v = P[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", fontsize=16, color="0.5")
                continue
            dark = abs(np.clip(v, -limit, limit)) > 0.55 * limit
            has_n = show_n and not np.isnan(N[i, j])
            ax.text(j, i - (0.1 if has_n else 0), f"{v:+.1f}".replace("-", "\u2212"), ha="center",
                    va="center", fontsize=17, fontweight="bold", color="white" if dark else "black")
            if has_n:
                ax.text(j, i + 0.26, f"n = {int(N[i, j]):,}", ha="center", va="center", fontsize=11,
                        color="white" if dark else "0.15")
    ax.set_xticks(np.arange(n_c)); ax.set_xticklabels([o.capitalize() for o in orogs], fontsize=15)
    ax.set_yticks(np.arange(n_r)); ax.set_yticklabels(labels, fontsize=15)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, n_c), minor=True); ax.set_yticks(np.arange(-0.5, n_r), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    for i in range(n_r):          # significant at the bootstrap level: black box inside the cell
        for j in range(n_c):
            if S[i, j] and not np.isnan(P[i, j]):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, fill=False,
                                           ec="black", lw=3.0, zorder=5, clip_on=False))
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    if horiz:
        cax = fig.add_axes([2.55 / fig_w, 0.55 / fig_h, cell * n_c / fig_w, 0.18 / fig_h])
        cb = fig.colorbar(im, cax=cax, extend="both", orientation="horizontal")
        cb.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "\u2212")))
    else:
        cax = fig.add_axes([(2.55 + cell * n_c + 0.3) / fig_w, 0.3 / fig_h, 0.2 / fig_w, cell * n_r / fig_h])
        cb = fig.colorbar(im, cax=cax, extend="both")
    step = limit / 3 if float(limit / 3).is_integer() else limit / 2
    cb.set_ticks(np.arange(-limit, limit + step / 2, step))
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "\u2212")))
    cb.ax.tick_params(labelsize=13, length=3)
    cb.outline.set_linewidth(0.6)
    cb.set_label(f"Change in {score} (%)", fontsize=14)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"scorecard_day{day}_{score}_grid"
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ {score} grid scorecard written to {out_dir / stem}.png")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--only-if-complete", action="store_true")
    args = ap.parse_args()

    spec = yaml.safe_load(open(args.spec))
    day = spec["forecast_day"]
    scores = spec["scores"]
    limit = float(spec.get("color_limit", 30))
    out_dir = _abs(spec["output_dir"])

    columns = []   # one per (variable, orography)
    missing = []
    for v in spec["variables"]:
        cfg = yaml.safe_load(open(_abs(v["config"])))
        for orog in cfg["filter"]["orography_type"]:
            path = _csv_path(cfg, orog)
            if path is None:
                missing.append(f"{cfg['save']['output_directory']} [{orog}]")
                continue
            df = pd.read_csv(path)
            row = df[df["forecast_day"] == day]
            columns.append({"label": v["label"], "orog": orog, "row": row.iloc[0] if len(row) else None,
                            "cfg": cfg})
    if missing:
        msg = "missing scores_by_leadtime CSVs:\n  " + "\n  ".join(missing)
        if args.only_if_complete:
            print("not all variables scored yet -- skipping combined scorecard\n" + msg)
            return 0
        sys.exit(msg)

    n_rows, n_cols = len(scores), len(columns)
    pct = np.full((n_rows, n_cols), np.nan)
    sig = np.zeros((n_rows, n_cols), dtype=bool)
    nexc = np.full(n_cols, np.nan)
    for j, c in enumerate(columns):
        r = c["row"]
        if r is None:
            continue
        nexc[j] = r.get("n_exceedances", np.nan)
        for i, s in enumerate(scores):
            if f"{s}_fc1" in r and f"{s}_fc2" in r:
                pct[i, j] = _pct_diff(s, r[f"{s}_fc1"], r[f"{s}_fc2"])
                sig[i, j] = bool(r.get(f"{s}_is_significant", False))

    if len(scores) == 1:
        return _plot_single_score_grid(spec, scores[0], columns, pct[0], sig[0], nexc, limit, day, out_dir)

    # colour = signed improvement of model 2, so blue = better on every row
    improve = pct * np.array([_better_sign(s) for s in scores])[:, None]
    colour = np.clip(improve, -limit, limit)

    box = 1.0
    fig_w = box * n_cols + 3.2
    fig_h = box * n_rows + 2.6
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([1.5 / fig_w, 0.9 / fig_h, box * n_cols / fig_w, box * n_rows / fig_h])
    im = ax.imshow(colour, cmap=CMAP, vmin=-limit, vmax=limit, aspect="equal", interpolation="nearest")

    for i in range(n_rows):
        for j in range(n_cols):
            if np.isnan(pct[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=10, color="gray")
                continue
            ax.text(j, i, f"{pct[i, j]:+.1f}", ha="center", va="center", fontsize=13, fontweight="bold")
            if sig[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=3.2))
    for j in range(n_cols):
        if not np.isnan(nexc[j]):
            ax.text(j, n_rows - 0.5 + 0.12, f"n={int(nexc[j])}", ha="center", va="top",
                    fontsize=8.5, style="italic", color="gray")

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(scores, fontsize=13, fontweight="bold")
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([c["orog"].upper() for c in columns], fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # variable group headers + white separators between groups
    groups = []
    for j, c in enumerate(columns):
        if groups and groups[-1][0] == c["label"]:
            groups[-1][2] = j
        else:
            groups.append([c["label"], j, j])
    for label, j0, j1 in groups:
        ax.text((j0 + j1) / 2, -0.95, label, ha="center", va="bottom", fontsize=12, fontweight="bold")
        if j0 > 0:
            ax.axvline(j0 - 0.5, color="white", lw=6)

    cax = fig.add_axes([(1.5 + box * n_cols + 0.35) / fig_w, 0.9 / fig_h, 0.22 / fig_w, box * n_rows / fig_h])
    cb = fig.colorbar(im, cax=cax, extend="both")
    ticks = np.linspace(-limit, limit, 5)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{abs(t):.0f}" for t in ticks])
    cb.ax.tick_params(labelsize=9)
    m1 = columns[0]["cfg"]["read_data"]["forecast_model1"]["name"]
    m2 = columns[0]["cfg"]["read_data"]["forecast_model2"]["name"]
    cb.set_label(f"% change    ← {m2} worse  |  {m2} better →", fontsize=9)

    title = spec.get("title") or f"{m2} vs {m1} — Day {day}"
    fig.text(0.5, 1 - 0.25 / fig_h, title, ha="center", va="top", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.25 / fig_h,
             f"Cell: % difference of {m2} relative to {m1} (blue = {m2} better). "
             "Black box: significant (bootstrap 95%). n = observed extremes.",
             ha="center", va="bottom", fontsize=8.5, color="dimgray")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"scorecard_day{day}_" + "_".join(scores)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print(f"✓ combined scorecard written to {out_dir / stem}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

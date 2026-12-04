#!/usr/bin/env python
"""
Standalone line plots of scores from a results directory.
=========================================================
Reads every ``scores_by_leadtime_*.csv`` written by Step 8 in a results
directory and produces, for each score:

  1. lines_vs_leadtime_<score>_...  score vs forecast day, one line per
     experiment, one panel per season
  2. lines_vs_season_<score>_...    score vs season, one line per experiment,
     one panel per forecast day

Where a ``<score>_is_significant`` column exists, the experiment-2 marker is
filled when the fc2-fc1 difference is significant and open otherwise.

This script is self-contained (pandas / matplotlib / pyyaml only) and is not
wired into the pipeline — delete the file to remove it.

Usage
-----
    python diagnostics/verification/plot_score_lines.py <results_dir> \
        [--config cfg.yaml] [--variable aod500] [--names icki oper] \
        [--scores ETS bias ...] [--format png] [--dpi 200] [--outdir DIR]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Optional shared diagnostics style (colourblind-safe palette)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import _style  # noqa: E402
    C_FC1, C_FC2, C_OBS = _style.C_FC1, _style.C_FC2, _style.C_OBS
    _apply_style = _style.apply_style
except Exception:  # pragma: no cover
    C_FC1, C_FC2, C_OBS = "#0072B2", "#D55E00", "#009E73"
    _apply_style = lambda: None  # noqa: E731

PREFERRED_SCORES = ["bias", "correlation", "ETS", "FAR", "mae", "POD", "PSS",
                    "rmse", "twMAE", "twMAE_FA", "twMAE_hits", "twMAE_misses",
                    "twRMSE", "event_rate"]
# Derived scores that are a property of the observations (single line)
OBS_SCORES = {"event_rate": "event rate (%)"}
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]
SEASON_RE = re.compile(r"^[A-Z]{3,}$")


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────
def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def parse_filename(path: Path, variable: str | None):
    """scores_by_leadtime_{var}[_{thr}][_{season}][_{orog}].csv -> tuple."""
    tail = path.stem[len("scores_by_leadtime_"):]
    if variable and tail.startswith(variable):
        var, rest = variable, tail[len(variable):].lstrip("_")
    else:
        var, _, rest = tail.partition("_")
    tokens = [t for t in rest.split("_") if t]
    thr, season, orog = None, "all", []
    for t in tokens:
        if thr is None and season == "all" and not orog and _is_float(t):
            thr = t
        elif season == "all" and SEASON_RE.match(t):
            season = t
        else:
            orog.append(t)
    return var, thr, season, "_".join(orog) or None


def load_csvs(results_dir: Path, variable: str | None) -> pd.DataFrame:
    frames = []
    for f in sorted(results_dir.glob("scores_by_leadtime_*.csv")):
        var, thr, season, orog = parse_filename(f, variable)
        if variable and var != variable:
            continue
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            print(f"  skipping empty file {f.name}")
            continue
        if df.empty or "forecast_day" not in df.columns:
            continue
        if {"n_exceedances", "n_samples"} <= set(df.columns):
            df["event_rate"] = 100.0 * df["n_exceedances"] / df["n_samples"]
            for m in ("fc1", "fc2"):
                df[f"event_rate_{m}"] = _forecast_event_rate(df, m)
        df["_var"], df["_thr"], df["_season"], df["_orog"] = var, thr, season, orog
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _forecast_event_rate(df: pd.DataFrame, m: str) -> pd.Series:
    """Forecast event rate (%) of model m, rebuilt from the saved scores.

    With O observed events in N samples:
      hits = POD * O
      false alarms = POFD * (N - O), with POFD = POD - PSS
    so forecast events = hits + false alarms. This is exact, and works even
    when there are no hits (where FAR = 1 says nothing about the count).
    Fallbacks: hits / (1 - FAR) when PSS is missing, and 0 when FAR is NaN
    (no forecast events at all).
    """
    O, N = df["n_exceedances"].astype(float), df["n_samples"].astype(float)
    nan = pd.Series(float("nan"), index=df.index)
    pod = df.get(f"POD_{m}", nan)
    hits = pod * O
    if f"PSS_{m}" in df.columns:
        n_fc = hits + (pod - df[f"PSS_{m}"]) * (N - O)
    else:
        n_fc = nan.copy()
    if f"FAR_{m}" in df.columns:
        far = df[f"FAR_{m}"]
        n_fc = n_fc.fillna(hits / (1.0 - far).where(far < 1))
        n_fc = n_fc.where(~(far.isna() & pod.notna()), 0.0)
    return 100.0 * n_fc.clip(lower=0) / N


def detect_scores(df: pd.DataFrame, wanted: list[str] | None) -> list[str]:
    avail = [c[:-4] for c in df.columns
             if c.endswith("_fc1") and f"{c[:-4]}_fc2" in df.columns]
    avail += [s for s in OBS_SCORES if s in df.columns]
    ordered = [s for s in PREFERRED_SCORES if s in avail] + \
              [s for s in avail if s not in PREFERRED_SCORES]
    if wanted:
        ordered = [s for s in ordered if s in wanted]
    return ordered


def season_sort(seasons) -> list[str]:
    seasons = list(dict.fromkeys(seasons))
    return [s for s in SEASON_ORDER if s in seasons] + \
           sorted(s for s in seasons if s not in SEASON_ORDER)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
def _plot_pair(ax, x, sub, score, names):
    """Draw fc1 / fc2 lines on ax; fc2 markers filled where significant."""
    if score in OBS_SCORES:
        ax.plot(x, sub[score].values, "-o", color=C_OBS, label="obs",
                ms=6, lw=2.2, zorder=3)
        for m, c, nm in (("fc1", C_FC1, names[0]), ("fc2", C_FC2, names[1])):
            col = f"{score}_{m}"
            if col in sub.columns and sub[col].notna().any():
                ax.plot(x, sub[col].values, "--s", color=c, label=nm, ms=4)
        ax.grid(alpha=0.3)
        return
    y1, y2 = sub[f"{score}_fc1"].values, sub[f"{score}_fc2"].values
    ax.plot(x, y1, "-o", color=C_FC1, label=names[0], ms=5)
    ax.plot(x, y2, "-", color=C_FC2, label=names[1])
    sig_col = f"{score}_is_significant"
    if sig_col in sub.columns:
        sig = sub[sig_col].astype(str).str.lower().eq("true").values
        for xi, yi, s in zip(x, y2, sig):
            ax.plot(xi, yi, "o", ms=6, color=C_FC2,
                    markerfacecolor=C_FC2 if s else "white")
    else:
        ax.plot(x, y2, "o", ms=5, color=C_FC2)
    if score == "bias":
        ax.axhline(0, color="0.5", lw=0.8, ls="--")
    ax.grid(alpha=0.3)


def _legend(fig, axes, score, df):
    handles, labels = axes[0].get_legend_handles_labels()
    if f"{score}_is_significant" in df.columns:
        handles += [plt.Line2D([], [], ls="", marker="o", color=C_FC2),
                    plt.Line2D([], [], ls="", marker="o", color=C_FC2,
                               markerfacecolor="white")]
        labels += ["significant diff.", "not significant"]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, -0.02))


def _title(score, var, thr, orog, area):
    parts = [score, var]
    if thr is not None:
        parts.append(f"thr={thr}")
    if area:
        parts.append(area)
    if orog:
        parts.append(orog)
    return " | ".join(parts)


def _save(fig, outdir, stem, fmt, dpi):
    out = outdir / f"{stem}.{fmt}"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_vs_leadtime(df, score, names, title, outdir, stem, fmt, dpi):
    seasons = season_sort(df["_season"])
    fig, axes = plt.subplots(1, len(seasons), figsize=(3.6 * len(seasons) + 0.6, 3.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, season in zip(axes, seasons):
        sub = df[df["_season"] == season].sort_values("forecast_day")
        x = sub["forecast_day"].values
        _plot_pair(ax, x, sub, score, names)
        ax.set_xticks(x)
        ax.set_xticklabels([f"D{int(d)}" for d in x])
        ax.set_title(season)
        ax.set_xlabel("forecast day")
    if score in OBS_SCORES:
        axes[0].set_ylim(bottom=0)   # after all panels drawn (shared y)
    axes[0].set_ylabel(OBS_SCORES.get(score, score))
    fig.suptitle(title)
    _legend(fig, axes, score, df)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, outdir, stem, fmt, dpi)


def plot_vs_season(df, score, names, title, outdir, stem, fmt, dpi):
    seasons = season_sort(df["_season"])
    days = sorted(df["forecast_day"].unique())
    fig, axes = plt.subplots(1, len(days), figsize=(3.0 * len(days) + 0.6, 3.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    pos = {s: i for i, s in enumerate(seasons)}
    for ax, day in zip(axes, days):
        sub = df[df["forecast_day"] == day].copy()
        sub["_pos"] = sub["_season"].map(pos)
        sub = sub.sort_values("_pos")
        _plot_pair(ax, sub["_pos"].values, sub, score, names)
        ax.set_xticks(range(len(seasons)))
        ax.set_xticklabels(seasons)
        ax.set_title(f"Day {int(day)}")
        ax.set_xlabel("season")
    if score in OBS_SCORES:
        axes[0].set_ylim(bottom=0)   # after all panels drawn (shared y)
    axes[0].set_ylabel(OBS_SCORES.get(score, score))
    fig.suptitle(title)
    _legend(fig, axes, score, df)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, outdir, stem, fmt, dpi)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", type=Path)
    p.add_argument("--config", type=Path, help="pipeline YAML (names, variable, area)")
    p.add_argument("--variable")
    p.add_argument("--names", nargs=2, metavar=("FC1", "FC2"))
    p.add_argument("--scores", nargs="+")
    p.add_argument("--format", default="png")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--outdir", type=Path)
    a = p.parse_args(argv)

    names, variable, area = ["fc1", "fc2"], a.variable, None
    if a.config:
        import yaml
        cfg = yaml.safe_load(a.config.read_text())
        rd = cfg.get("read_data", {})
        names = [rd.get("forecast_model1", {}).get("name", "fc1"),
                 rd.get("forecast_model2", {}).get("name", "fc2")]
        variable = variable or cfg.get("variable")
        area = (cfg.get("filter") or {}).get("area")
    if a.names:
        names = list(a.names)

    df = load_csvs(a.results_dir, variable)
    if df.empty:
        sys.exit(f"No scores_by_leadtime_*.csv found in {a.results_dir}")

    outdir = a.outdir or a.results_dir / "line_plots"
    outdir.mkdir(parents=True, exist_ok=True)
    _apply_style()

    n = 0
    for (var, thr, orog), g in df.groupby(["_var", "_thr", "_orog"], dropna=False):
        thr = None if pd.isna(thr) else thr
        orog = None if pd.isna(orog) else orog
        tag = "_".join(str(t) for t in (var, thr, orog) if t is not None)
        seasons = season_sort(g["_season"])
        print(f"{tag}: seasons={seasons}, days={sorted(g['forecast_day'].unique())}")
        for score in detect_scores(g, a.scores):
            title = _title(score, var, thr, orog, area)
            plot_vs_leadtime(g, score, names, title, outdir,
                             f"lines_vs_leadtime_{score}_{tag}", a.format, a.dpi)
            n += 1
            if len(seasons) >= 2:
                plot_vs_season(g, score, names, title, outdir,
                               f"lines_vs_season_{score}_{tag}", a.format, a.dpi)
                n += 1
        if len(seasons) < 2:
            print("  (only one season - skipping score-vs-season plots)")
    print(f"Wrote {n} figures to {outdir}")


if __name__ == "__main__":
    main()

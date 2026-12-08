"""
Line plots of scores vs lead time and season (part of Step 9)
=============================================================
Draws, for each selected score, the values of both models as lines:

  lines_vs_leadtime_<score>_<tag>   score vs forecast day;
                                    rows = terrain class, columns = season
  lines_vs_season_<score>_<tag>     score vs season;
                                    rows = terrain class, columns = forecast day

<tag> is the variable plus the threshold label used in the CSV file names.
The model2 marker is filled where the model2 - model1 difference is
significant (``<score>_is_significant`` column) and open otherwise.

Two entry points share the same plotting code:
  * run_from_results() - called by plot.run_step9 with the in-memory results
  * load_csvs() + make_line_plots() - used by
    diagnostics/verification/plot_score_lines.py to re-plot saved CSVs

Adapted from the CAMS-branch tool diagnostics/verification/plot_score_lines.py.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

# Shared diagnostics style (colourblind-safe palette); applied inside an
# rc_context so the global matplotlib state of the pipeline is not changed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostics"))
try:
    import _style  # noqa: E402
    C_FC1, C_FC2, C_OBS = _style.C_FC1, _style.C_FC2, _style.C_OBS
    _apply_style = _style.apply_style
except Exception:  # pragma: no cover
    C_FC1, C_FC2, C_OBS = "#0072B2", "#D55E00", "#009E73"
    _apply_style = lambda save_dpi=150: None  # noqa: E731

DEFAULT_SCORES = {
    "deterministic": ["ETS", "PSS", "twMAE", "bias", "event_rate"],
    "ensemble": ["twCRPS", "CRPSS", "BSS", "tw_quantile_score", "event_rate"],
}
DEFAULT_SEASON_PLOT_DAYS = [1, 3, 5, 7, 10]
# Scores that are a property of the observations (drawn as one obs line)
OBS_SCORES = {"event_rate": "event rate (%)"}
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]
OROG_ORDER = ["flat", "hilly", "complex"]
SEASON_RE = re.compile(r"^[A-Z]{3,}$")
# Threshold tokens written by utils.format_threshold_string:
# plain numbers, values with a unit (12.0ms, 30mm, -5.0C) or percentiles (99th)
THR_RE = re.compile(r"^-?\d+(\.\d+)?(mm|C|ms|st|nd|rd|th)?$")
ALL = "all"


# ─────────────────────────────────────────────────────────────────────────────
# Building the long table (_var, _thr, _season, _orog + score columns)
# ─────────────────────────────────────────────────────────────────────────────
def parse_filename(path: Path, variable: str | None = None):
    """scores_by_leadtime_{var}[_{thr}][_{season}][_{orog}].csv -> tuple."""
    tail = Path(path).stem[len("scores_by_leadtime_"):]
    if variable and tail.startswith(variable):
        var, rest = variable, tail[len(variable):].lstrip("_")
    else:
        var, _, rest = tail.partition("_")
    tokens = [t for t in rest.split("_") if t]
    thr, season, orog = None, ALL, []
    for t in tokens:
        if thr is None and season == ALL and not orog and THR_RE.match(t):
            thr = t
        elif season == ALL and SEASON_RE.match(t):
            season = t
        else:
            orog.append(t)
    return var, thr, season, "_".join(orog) or None


def _restrict_lead_times(df: pd.DataFrame, lead_times) -> pd.DataFrame:
    """Keep the forecast days named by filter.lead_times (hours).

    Same positional mapping as plot._filter_by_leadtime_to_allowed_days: the
    Nth smallest lead_time present is forecast day N.
    """
    if not lead_times or df.empty or "lead_time" not in df.columns:
        return df
    days = sorted({int(h) // 24 for h in lead_times})
    lts = sorted(df["lead_time"].unique())
    keep = {lts[d - 1] for d in days if 1 <= d <= len(lts)}
    return df[df["lead_time"].isin(keep)].reset_index(drop=True)


def _forecast_event_rate(df: pd.DataFrame, m: str) -> pd.Series:
    """Forecast event rate (%) of model m, rebuilt from the saved scores.

    With O observed events in N samples:
      hits = POD * O
      false alarms = POFD * (N - O), with POFD = POD - PSS
    so forecast events = hits + false alarms. This is exact, and works even
    when there are no hits (where FAR = 1 says nothing about the count).
    Fallbacks: hits / (1 - FAR) when PSS is missing, and 0 when FAR is NaN
    (no forecast events at all). Not available for ensemble results.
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


def _add_event_rate(df: pd.DataFrame) -> pd.DataFrame:
    if {"n_exceedances", "n_samples"} <= set(df.columns):
        df["event_rate"] = 100.0 * df["n_exceedances"] / df["n_samples"]
        for m in ("fc1", "fc2"):
            df[f"event_rate_{m}"] = _forecast_event_rate(df, m)
    return df


def _tag_frame(df, var, thr, season, orog):
    df = _add_event_rate(df.copy())
    df["_var"], df["_thr"] = var, thr
    df["_season"] = season or ALL
    df["_orog"] = orog
    return df


def load_csvs(results_dir: Path, variable: str | None = None,
              lead_times=None) -> pd.DataFrame:
    """Read every scores_by_leadtime_*.csv in results_dir into one table."""
    frames = []
    for f in sorted(Path(results_dir).glob("scores_by_leadtime_*.csv")):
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
        frames.append(_tag_frame(_restrict_lead_times(df, lead_times),
                                 var, thr, season, orog))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def frame_from_results(results_list, variable: str, thr: str | None) -> pd.DataFrame:
    """Same table as load_csvs, built from the in-memory Step 9 results."""
    frames = []
    for r in results_list:
        blt = (r.get("results") or {}).get("by_leadtime")
        if blt is None or blt.empty or "forecast_day" not in blt.columns:
            continue
        orog = r.get("orog_type")
        orog = str(orog).replace("\n", " ") if orog else None
        frames.append(_tag_frame(blt, variable, thr, r.get("season"), orog))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# Score selection and ordering
# ─────────────────────────────────────────────────────────────────────────────
def available_scores(df: pd.DataFrame) -> list[str]:
    avail = [c[:-4] for c in df.columns
             if c.endswith("_fc1") and f"{c[:-4]}_fc2" in df.columns]
    return avail + [s for s in OBS_SCORES if s in df.columns]


def select_scores(df: pd.DataFrame, wanted=None, mode: str | None = None) -> list[str]:
    """wanted: list of names, 'all', or None (default list for the mode)."""
    avail = available_scores(df)
    if wanted == "all" or wanted == ["all"]:
        return avail
    if not wanted:
        if mode not in DEFAULT_SCORES:
            mode = "ensemble" if any(s in avail for s in ("twCRPS", "fCRPS")) \
                else "deterministic"
        wanted = DEFAULT_SCORES[mode]
    missing = [s for s in wanted if s not in avail]
    if missing:
        print(f"  line plots: scores not in results, skipped: {missing}")
    return [s for s in wanted if s in avail]


def _order(values, preferred):
    vals = list(dict.fromkeys(values))
    # preferred names first, any other label (e.g. "NH flat", "Tropics") in
    # order of first appearance
    return [v for v in preferred if v in vals] + [v for v in vals if v not in preferred]


def season_sort(seasons):
    return _order(seasons, SEASON_ORDER)


def orog_sort(orogs):
    return _order([None if pd.isna(o) else o for o in orogs], OROG_ORDER)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
def _plot_pair(ax, x, sub, score, names):
    """Draw fc1 / fc2 lines on ax; fc2 markers filled where significant."""
    if score in OBS_SCORES:
        ax.plot(x, sub[score].values, "-o", color=C_OBS, label="obs",
                ms=5, lw=2.0, zorder=3)
        for m, c, nm in (("fc1", C_FC1, names[0]), ("fc2", C_FC2, names[1])):
            col = f"{score}_{m}"
            if col in sub.columns and sub[col].notna().any():
                ax.plot(x, sub[col].values, "--s", color=c, label=nm, ms=4)
        return
    y1, y2 = sub[f"{score}_fc1"].values, sub[f"{score}_fc2"].values
    ax.plot(x, y1, "-o", color=C_FC1, label=names[0], ms=4)
    ax.plot(x, y2, "-", color=C_FC2, label=names[1])
    sig_col = f"{score}_is_significant"
    if sig_col in sub.columns:
        sig = sub[sig_col].astype(str).str.lower().eq("true").values
        for xi, yi, s in zip(x, y2, sig):
            ax.plot(xi, yi, "o", ms=5, color=C_FC2,
                    markerfacecolor=C_FC2 if s else "white")
    else:
        ax.plot(x, y2, "o", ms=4, color=C_FC2)
    if score in ("bias", "ens_mean_bias") or score.endswith("SS"):
        ax.axhline(0, color="0.5", lw=0.8, ls="--")


def _legend(fig, axes, score, df):
    handles, labels = [], []
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if score not in OBS_SCORES and f"{score}_is_significant" in df.columns:
        handles += [plt.Line2D([], [], ls="", marker="o", color=C_FC2),
                    plt.Line2D([], [], ls="", marker="o", color=C_FC2,
                               markerfacecolor="white")]
        labels += ["significant difference", "not significant"]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, 0.0))


def _grid(df, score, names, title, col_key, col_values, col_label, x_of):
    """Rows = terrain classes, columns = col_values; x_of(sub) -> (x, ticklabels)."""
    orogs = orog_sort(df["_orog"])
    nr, nc = len(orogs), len(col_values)
    fig, axes = plt.subplots(nr, nc, figsize=(max(3.2 * nc + 0.8, 6.5), 2.6 * nr + 1.0),
                             sharey="row", sharex=True, squeeze=False)
    for i, orog in enumerate(orogs):
        rows = df[df["_orog"].isna()] if orog is None else df[df["_orog"] == orog]
        for j, cv in enumerate(col_values):
            ax = axes[i, j]
            sub = rows[rows[col_key] == cv]
            if not sub.empty:
                x, sub, ticks = x_of(sub)
                _plot_pair(ax, x, sub, score, names)
                ax.set_xticks(range(len(ticks)) if isinstance(ticks[0], str) else ticks)
                ax.set_xticklabels(ticks if isinstance(ticks[0], str)
                                   else [f"D{int(d)}" for d in ticks])
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(col_label(cv))
            if i == nr - 1:
                ax.set_xlabel("forecast day" if col_key == "_season" else "season")
        ylab = OBS_SCORES.get(score, score)
        axes[i, 0].set_ylabel(f"{orog}\n{ylab}" if orog else ylab)
        if score in OBS_SCORES:
            axes[i, 0].set_ylim(bottom=0)
    fig.suptitle(title)
    _legend(fig, axes, score, df)
    fig.tight_layout(rect=(0, 0.05 if nr > 1 else 0.08, 1, 1))
    return fig


def plot_vs_leadtime(df, score, names, title):
    seasons = season_sort(df["_season"])

    def x_of(sub):
        sub = sub.sort_values("forecast_day")
        x = sub["forecast_day"].values
        return x, sub, list(x)

    return _grid(df, score, names, title, "_season", seasons,
                 lambda s: "all seasons" if s == ALL else s, x_of)


def plot_vs_season(df, score, names, title, days):
    seasons = [s for s in season_sort(df["_season"]) if s != ALL]
    pos = {s: i for i, s in enumerate(seasons)}
    df = df[df["_season"].isin(seasons)]

    def x_of(sub):
        sub = sub.assign(_pos=sub["_season"].map(pos)).sort_values("_pos")
        return sub["_pos"].values, sub, seasons

    return _grid(df, score, names, title, "forecast_day", days,
                 lambda d: f"Day {int(d)}", x_of)


def _title(score, var, thr, area):
    return " | ".join(str(p) for p in (score, var, thr and f"thr={thr}", area) if p)


def _season_plot_days(df, wanted):
    have = sorted(int(d) for d in df["forecast_day"].unique())
    days = [d for d in (wanted or DEFAULT_SEASON_PLOT_DAYS) if d in have]
    return days or have


def make_line_plots(df: pd.DataFrame, names, outdir: Path, scores=None,
                    mode: str | None = None, area: str | None = None,
                    season_plot_days=None, fmt: str = "png", dpi: int = 150):
    """Write the line plots for every (variable, threshold) group in df."""
    if df.empty:
        return []
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    with matplotlib.rc_context():
        _apply_style(dpi)
        for (var, thr), g in df.groupby(["_var", "_thr"], dropna=False):
            thr = None if pd.isna(thr) else thr
            tag = "_".join(str(t) for t in (var, thr) if t is not None)
            seasons = [s for s in season_sort(g["_season"]) if s != ALL]
            days = _season_plot_days(g, season_plot_days)
            for score in select_scores(g, scores, mode):
                title = _title(score, var, thr, area)
                figs = [("leadtime", plot_vs_leadtime(g, score, names, title))]
                if len(seasons) >= 2:
                    figs.append(("season", plot_vs_season(g, score, names, title, days)))
                for kind, fig in figs:
                    out = outdir / f"lines_vs_{kind}_{score}_{tag}.{fmt}"
                    fig.savefig(out, dpi=dpi, bbox_inches="tight")
                    plt.close(fig)
                    written.append(out)
    return written


# ─────────────────────────────────────────────────────────────────────────────
# Step 9 entry point
# ─────────────────────────────────────────────────────────────────────────────
def run_from_results(config, results_list, output_dir, model_names):
    """Called by plot.run_step9 after the heatmaps (plot.line_plots config block).

    plot:
      line_plots:
        enabled: true                 # default true
        scores: [twCRPS, BSS, ...]    # default: DEFAULT_SCORES[mode]; "all" = every score
        season_plot_days: [1, 3, 5]   # columns of the score-vs-season figure
    """
    from utils import format_threshold_string

    pcfg = config.get("plot", {}) or {}
    lcfg = pcfg.get("line_plots", {}) or {}
    if not lcfg.get("enabled", True):
        return []
    df = frame_from_results(results_list, config["variable"],
                            format_threshold_string(config) or None)
    if df.empty:
        return []
    names = [model_names.get("fc1_name", "fc1"), model_names.get("fc2_name", "fc2")]
    outdir = Path(output_dir) / "line_plots"
    written = make_line_plots(
        df, names, outdir, scores=lcfg.get("scores"), mode=config.get("mode"),
        area=(config.get("filter") or {}).get("area"),
        season_plot_days=lcfg.get("season_plot_days"),
        fmt=pcfg.get("format", "png"), dpi=pcfg.get("dpi", 150))
    print(f"\n  Line plots: {len(written)} figures in {outdir}")
    return written

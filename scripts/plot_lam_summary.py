#!/usr/bin/env python
"""Summary figures of the chain IFS -> Global DT -> LAM (source: harp_sqlite).

Collects the scores_by_leadtime CSVs of the configs made by make_gdt_vs_ifs_lamset.py
(Global DT vs IFS), make_lam_vs_gdt_longrun.py and make_lam_heatwave_summer26.py (LAM vs
Global DT) into four figures:

  lam_summary_202507.png, lam_summary_202411.png
      panels ETS and twMAE; rows = variable and threshold; column blocks = Global DT vs
      IFS, then each LAM vs Global DT, by terrain and forecast day.
  lam_summary_heatwaveSummer26.png
      the same, with Global DT vs IFS and LAM vs Global DT in alternate rows, because each
      LAM has its own events and therefore its own Global DT vs IFS comparison.
  lam_summary_bias.png
      mean error of the daily values of IFS, Global DT and LAM, forecast days 1-2 averaged.

Numbers and colours are the percentage differences of the other scorecards (formulas and
colour limits of src/plot.py): ETS (new - ref) / (1 - ref), positive = better; twMAE
(new - ref) / ref, negative = better. Blue = better, box = significant (paired date-block
bootstrap). Comparisons without results are marked n/a.

With --all-stations the results of make_lam_allstations.py are used: coastal stations included for all
variables, and the WOW citizen stations for Min T < -5 °C of November 2024. WOW is not used for wind: it
measures less than half of the wind of the standard stations nearby (OPTIONS['wow_wind'] selects those results).

With --corrected FOLDER the sets found in FOLDER replace those of results/ (for example the 6-hourly sets
scored again on complete days, make_lam_rescoring_complete_days.py).

Usage: python scripts/plot_lam_summary.py [--all-stations] [--corrected FOLDER] [--out results/lam_vs_gdt_summary[_allstations]]
"""
import argparse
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
from plot_combined_variables import CMAP, _better_sign, _pct_diff, plot  # noqa: E402  scorecard palette and formulas

TERRAIN = ["flat", "hilly", "complex"]
DAYS = [1, 2]
MODELS = {"HAR": "HARMONIE-AROME", "ARO": "AROME", "ALA": "ALARO"}
MIN_EVENTS = 50
SCORES = {"ETS": "ETS (event detection; positive = better)",
          "twMAE": "twMAE (threshold-weighted mean absolute error; negative = better)"}
# experiment -> (title, [(config label, row label)])
EXPERIMENTS = {
    "202507": ("July 2025 long run", [
        ("mx2t_p99obsclim", "Max T ≥ p99 (6-hourly)"), ("mx2t_fixed30", "Max T ≥ 30 °C (6-hourly)"),
        ("mx2t_hourly_fixed30", "Max T ≥ 30 °C (hourly)"), ("mn2t_p1obsclim", "Min T ≤ p1 (6-hourly)"),
        ("mn2t_hourly_fixed20", "Min T ≥ 20 °C (hourly)"), ("mx10ff_p99obsclim", "Max wind ≥ p99 (6-hourly)"),
        ("mx10ff_hourly_fixed12", "Max wind ≥ 12 m/s (hourly)"), ("tp24_p99obsclim", "Rain 24 h ≥ p99"),
        ("tp24_fixed30", "Rain 24 h ≥ 30 mm")]),
    "202411": ("November 2024 long run", [
        ("mx2t_p99obsclim", "Max T ≥ p99 (6-hourly)"), ("mn2t_p1obsclim", "Min T ≤ p1 (6-hourly)"),
        ("mn2t_hourly_fixedm5", "Min T < −5 °C (hourly)"), ("mx10ff_p99obsclim", "Max wind ≥ p99 (6-hourly)"),
        ("mx10ff_hourly_fixed12", "Max wind ≥ 12 m/s (hourly)"), ("tp24_p99obsclim", "Rain 24 h ≥ p99"),
        ("tp24_fixed30", "Rain 24 h ≥ 30 mm")]),
    "heatwaveSummer26": ("Heatwave forecasts, summer 2026 (each LAM has its own events)", [
        ("mx2t_hourly_fixed30", "Max T ≥ 30 °C (hourly)"), ("mn2t_hourly_fixed20", "Min T ≥ 20 °C (hourly)")]),
}
BIAS_LIMIT = 3
BIAS_ROWS = {  # config label per experiment -> row label
    "202507": [("mx2t_hourly_fixed30", "Max T (°C)"), ("mn2t_hourly_fixed20", "Min T (°C)"),
               ("mx10ff_hourly_fixed12", "Max wind (m/s)"), ("tp24_fixed30", "Rain 24 h (mm)")],
    "202411": [("mx2t_p99obsclim", "Max T (6-hourly) (°C)"), ("mn2t_hourly_fixedm5", "Min T (°C)"),
               ("mx10ff_hourly_fixed12", "Max wind (m/s)"), ("tp24_fixed30", "Rain 24 h (mm)")],
    "heatwaveSummer26": [("mx2t_hourly_fixed30", "Max T (°C)"), ("mn2t_hourly_fixed20", "Min T (°C)")],
}


OPTIONS = {"all_stations": False,           # set by --all-stations
           "corrected": None,              # set by --corrected: folder with newer results of some of the sets
           "wow_wind": False}               # 10 m wind with the WOW stations, only to show their effect
OUT = "results/lam_vs_gdt_summary"


def has_wow(exp, cfg):
    """True when the all-stations version of a scorecard includes WOW stations (see make_lam_allstations.py)."""
    return exp == "202411" and "fixed" in cfg and cfg.startswith("mn2t") or OPTIONS["wow_wind"] and exp == "202411" and cfg == "mx10ff_hourly_fixed12"


def add_arguments(ap):
    ap.add_argument("--all-stations", action="store_true", help="results with the coastal and WOW stations (make_lam_allstations.py)")
    ap.add_argument("--corrected", type=Path, help="folder with newer results; used for the sets it contains, the others are read from results/")
    ap.add_argument("--out", help=f"default {OUT}, or {OUT}_allstations")


def output_folder(args):
    """Apply the options of add_arguments; returns the output folder."""
    OPTIONS["all_stations"] = args.all_stations
    OPTIONS["corrected"] = args.corrected
    if args.corrected and not (args.corrected.is_dir() and args.out):
        raise SystemExit("--corrected needs an existing folder, and --out so that the earlier figures are kept")
    out = REPO / (args.out or OUT + ("_allstations" if args.all_stations else ""))
    out.mkdir(parents=True, exist_ok=True)
    return out


def result_dir(exp, cfg, step, model, all_stations=None):
    """Results of one comparison; step 'gdt' = Global DT vs IFS, 'lam' = LAM vs Global DT."""
    if exp == "heatwaveSummer26":
        name = f"{cfg}_GDT_vs_ifs_{exp}_{model}" if step == "gdt" else f"{cfg}_{model}_vs_gdt_{exp}"
    else:
        name = f"{cfg}_GDT_vs_ifs_{exp}_longrun" if step == "gdt" else f"{cfg}_{model}_v5_vs_gdt_{exp}_longrun"
    if OPTIONS["all_stations"] if all_stations is None else all_stations:
        if not cfg.startswith("mx10ff") or has_wow(exp, cfg):          # the other wind results already have the coastal stations
            name += "_allstations"
    if OPTIONS["corrected"] and (OPTIONS["corrected"] / name).is_dir():
        return OPTIONS["corrected"] / name
    return REPO / "results" / name


def load(exp, cfg, step, model, terrain):
    """Scores by forecast day of one comparison and terrain, or None."""
    f = list(result_dir(exp, cfg, step, model).glob(f"scores_by_leadtime_*_{terrain}.csv"))
    if len(f) > 1:
        raise ValueError(f"more than one result: {f}")
    return pd.read_csv(f[0]).set_index("forecast_day") if f else None


CELL_W, CELL_H, HEAD_H, LEFT = 0.58, 0.42, 1.25, 3.0      # inches


def layout(row_counts, n_cols, top=0.55, bottom=0.75):
    """Figure with one axes and one colour bar axes per panel; cells have the same size everywhere."""
    width = n_cols * CELL_W
    h = top + bottom + sum(HEAD_H + n * CELL_H for n in row_counts)
    w = LEFT + width + 1.4
    fig = plt.figure(figsize=(w, h))
    axes, bars, y = [], [], h - top
    for n in row_counts:
        y -= HEAD_H + n * CELL_H
        axes.append(fig.add_axes([LEFT / w, y / h, width / w, n * CELL_H / h]))
        bars.append(fig.add_axes([(LEFT + width + 0.25) / w, y / h, 0.16 / w, n * CELL_H / h]))
    return fig, axes, bars


def finish_axes(ax, labels, groups, subsub, title):
    """Row labels, column headers (groups over terrain over subsub) and panel title."""
    def put(x, dy, text, **kw):
        ax.annotate(text, (x, -0.5), xytext=(0, dy), textcoords="offset points", ha="center", va="bottom", **kw)
    k = len(subsub)
    n2 = len(TERRAIN) * k
    for g, name in enumerate(groups):
        x0 = g * n2
        put(x0 + n2 / 2 - 0.5, 36, name, fontsize=10, fontweight="bold")
        for t, tname in enumerate(TERRAIN):
            put(x0 + t * k + k / 2 - 0.5, 19, tname, fontsize=8.5)
            for q, d in enumerate(subsub):
                put(x0 + t * k + q, 4, d, fontsize=7.5, color="0.35")
            if t:
                ax.axvline(x0 + t * k - 0.5, color="white", lw=2.2)
        if g:
            ax.axvline(x0 - 0.5, color="white", lw=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", axis="y", color="white", lw=1.5)
    ax.tick_params(length=0, which="both")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.annotate(title, (0, 1), xytext=(0, 62), xycoords="axes fraction", textcoords="offset points",
                fontsize=11, fontweight="bold", ha="left", va="bottom")


def panel(ax, exp, rows, blocks, score, limit):
    """Cells of one scorecard. rows: (config, step or None); blocks: (step or None, model)."""
    k = len(DAYS)
    C = np.full((len(rows), len(blocks) * len(TERRAIN) * k), np.nan)
    notes = []
    for i, (cfg, rstep) in enumerate(rows):
        for b, (bstep, model) in enumerate(blocks):
            for t, terrain in enumerate(TERRAIN):
                d = load(exp, cfg, rstep or bstep, model, terrain)
                for q, day in enumerate(DAYS):
                    j = (b * len(TERRAIN) + t) * k + q
                    r = d.loc[day] if d is not None and day in d.index else None
                    v = np.nan if r is None else _pct_diff(score, r[f"{score}_fc1"], r[f"{score}_fc2"])
                    if not np.isfinite(v):
                        notes.append((j, i, "n/a" if r is None else "–", dict(fontsize=7, color="0.5")))
                        continue
                    C[i, j] = v * _better_sign(score)
                    few = r["n_exceedances"] < MIN_EVENTS
                    dark = abs(C[i, j]) > 0.6 * limit
                    txt = f"{v:+.1f}" if abs(v) < 99.95 else f"{v:+.0f}"
                    notes.append((j, i, txt, dict(
                        fontsize=7.5, style="italic" if few else "normal",
                        color=("0.82" if dark else "0.45") if few else "white" if dark else "0.1")))
                    if bool(r[f"{score}_is_significant"]):
                        ax.add_patch(Rectangle((j - 0.44, i - 0.42), 0.88, 0.84, fill=False, ec="black", lw=1.4))
    im = ax.imshow(np.clip(C, -limit, limit), cmap=CMAP, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
    for j, i, txt, kw in notes:
        ax.text(j, i, txt, ha="center", va="center", **kw)
    return im


def scorecard(exp, out):
    title, configs = EXPERIMENTS[exp]
    if exp == "heatwaveSummer26":
        rows = [(c, s) for c, _ in configs for s in ("gdt", "lam")]
        labels = [f"{lab}\n{s}" for _, lab in configs for s in ("Global DT vs IFS", "LAM vs Global DT")]
        blocks, groups = [(None, m) for m in MODELS], [f"{n} events" for n in MODELS.values()]
    else:
        rows, labels = [(c, None) for c, _ in configs], [lab for _, lab in configs]
        blocks = [("gdt", None)] + [("lam", m) for m in MODELS]
        groups = ["Global DT vs IFS"] + [f"{n} vs Global DT" for n in MODELS.values()]
    fig, axes, bars = layout([len(rows)] * len(SCORES), len(blocks) * len(TERRAIN) * len(DAYS))
    for ax, cax, (score, name) in zip(axes, bars, SCORES.items()):
        limit = plot._get_color_limit(score)
        im = panel(ax, exp, rows, blocks, score, limit)
        finish_axes(ax, labels, groups, [f"D{d}" for d in DAYS], name)
        sign = _better_sign(score)
        ticks = np.linspace(-limit, limit, 5)
        cb = fig.colorbar(im, cax=cax, extend="both", ticks=ticks)
        cb.ax.set_yticklabels([f"{sign * x:+.0f}" if x else "0" for x in ticks])
        cb.set_label("Difference (%)\nblue: better than reference", fontsize=8.5)
    fig.suptitle(f"IFS → Global DT → LAM — {title}", fontsize=13, fontweight="bold", x=0.02, ha="left", y=0.995, va="top")
    fig.text(0.02, 0.005,
             "Number: percentage difference from the reference, the second model named. ETS: (new − ref) / (1 − ref); twMAE: (new − ref) / ref. "
             "Box: significant at 95 % (paired date-block bootstrap).\n"
             f"Grey italic: fewer than {MIN_EVENTS} observed events. D1, D2: forecast days 1 and 2. Global DT vs IFS uses the "
             "station-days of the LAM comparison"
             + (" (AROME events: without 22 June 2026, not in the IFS table)" if exp == "heatwaveSummer26" else "")
             + (". Coastal stations included" + ("; WOW stations included for Min T < −5 °C." if exp == "202411" else ".") if OPTIONS["all_stations"]
                else ". WOW stations excluded."), fontsize=8, color="0.25", va="bottom")
    f = out / f"lam_summary_{exp}.png"
    fig.savefig(f, dpi=170, facecolor="white")
    plt.close(fig)
    print(f)


def bias(out):
    who = ("IFS", "GDT", "LAM")
    fig, axes, bars = layout([len(r) for r in BIAS_ROWS.values()], len(MODELS) * len(TERRAIN) * len(who))
    for ax, cax, (exp, rows) in zip(axes, bars, BIAS_ROWS.items()):
        V = np.full((len(rows), len(MODELS) * len(TERRAIN) * len(who)), np.nan)
        for i, (cfg, _) in enumerate(rows):
            for b, m in enumerate(MODELS):
                for t, terrain in enumerate(TERRAIN):
                    j = (b * len(TERRAIN) + t) * len(who)
                    g, d = load(exp, cfg, "gdt", m, terrain), load(exp, cfg, "lam", m, terrain)
                    if g is not None:
                        V[i, j] = g["bias_fc1"].mean()
                    if d is not None:
                        V[i, j + 1], V[i, j + 2] = d["bias_fc1"].mean(), d["bias_fc2"].mean()
        im = ax.imshow(np.clip(V, -BIAS_LIMIT, BIAS_LIMIT), cmap="RdBu_r", vmin=-BIAS_LIMIT, vmax=BIAS_LIMIT,
                       aspect="auto", interpolation="nearest")
        for (i, j), v in np.ndenumerate(V):
            ok = np.isfinite(v)
            ax.text(j, i, f"{v:+.1f}" if ok else "n/a", ha="center", va="center", fontsize=8 if ok else 7,
                    color="0.5" if not ok else "white" if abs(v) > 0.6 * BIAS_LIMIT else "0.1")
        finish_axes(ax, [lab for _, lab in rows], list(MODELS.values()), who, EXPERIMENTS[exp][0])
        cb = fig.colorbar(im, cax=cax, extend="both", ticks=[-BIAS_LIMIT, 0, BIAS_LIMIT])
        cb.set_label("Mean error\nred: too high", fontsize=8.5)
    fig.suptitle("Mean error of the daily values (forecast minus observation), forecast days 1–2 averaged",
                 fontsize=13, fontweight="bold", x=0.02, ha="left", y=0.995, va="top")
    fig.text(0.02, 0.005, "In °C, m/s or mm: a percentage is not defined for a quantity whose target is zero. IFS and Global DT (GDT) use the "
             "stations and dates of the LAM; in the long runs the IFS values are those of the HARMONIE-AROME sample.\n"
             "2 m temperature is lapse-rate corrected to the station height. Daily values from hourly data unless stated."
             + (" Coastal stations included; WOW stations in November 2024 for Min T." if OPTIONS["all_stations"] else ""),
             fontsize=8, color="0.25", va="bottom")
    f = out / "lam_summary_bias.png"
    fig.savefig(f, dpi=170, facecolor="white")
    plt.close(fig)
    print(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    out = output_folder(ap.parse_args())
    for e in EXPERIMENTS:
        scorecard(e, out)
    bias(out)

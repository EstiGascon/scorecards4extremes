#!/usr/bin/env python
"""Slide figures (16:9) of the chain IFS -> Global DT -> limited-area models (LAMs).

Two comparisons, always shown apart: Global DT vs IFS and each LAM vs Global DT. The complete
scorecards are made by plot_lam_summary.py; these figures use the fixed-threshold events only.

  slide_heatmap_longruns.png  : change in ETS (%) by event and terrain, July 2025 and November 2024
  slide_heatmap_heatwaves.png : the same for the heatwave forecasts of summer 2026
  slide_heatmap_twmae_<longruns|heatwaves>.png : both heatmaps for twMAE (threshold-weighted mean absolute error)
  slide_map_<wind|heat|cold>.png : change in the mean absolute error of the daily value (%) at each station
  slide_map_terrain_<wind|heat|cold>.png : the same with one row per terrain class, zoomed to its area

Heatmaps. ETS is the mean of the ETS of forecast days 1 and 2; difference as in the scorecards,
(new - ref) / (1 - ref). Significance is one test for the mean of both days: paired bootstrap of
the difference, resampling whole forecast dates (both days together), 95 %, with the event
definition of src/det_scores.py. For the heatwaves, Global DT vs IFS uses the forecasts of the three
LAMs together (each station and day once), each LAM its own forecasts. Scores are computed from the extractions and must agree with the
scores_by_leadtime CSVs. twMAE: the same, with the difference (new - ref) / ref, negative = better. Events with fewer than MIN_EVENTS observed cases per day are left out.

Usage: python scripts/plot_chain_slides.py [--only heatmaps|maps|terrain] [--all-stations] [--out results/lam_vs_gdt_summary[_allstations]]
       --all-stations: with the coastal and WOW stations, see plot_lam_summary.py
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from plot_lam_summary import CMAP, MIN_EVENTS, MODELS, OPTIONS, REPO, TERRAIN, _pct_diff, add_arguments, has_wow, load, output_folder, plt

EXTRACTED = Path("/ec/vol/destine2/scorecards4extremes/extracted_lam")
BORDERS = "/usr/local/apps/ecmwf-toolbox/2024.0dev.mtg2/GNU/8.5/share/magics/50m/ne_50m_admin_0_boundary_lines_land.shp"
SDFOR = {"flat": (0, 40), "hilly": (40, 120), "complex": (120, 3000)}     # orography_ranges of the configs
N_BOOT, SEED = 2000, 1
INK, MUTED, HEAD = "#222222", "#666666", ["#4a4a4a", "#123f7a"]
LIMIT = {"ETS": 20, "twMAE": 50}                                          # colour limits of the scorecards
# config label -> (extraction prefix, daily aggregation, threshold, event type, coastal stations removed)
EVENTS = {"mx2t_hourly_fixed30": ("mx2t_hourly", "max", 30.0, "above", True),
          "mn2t_hourly_fixed20": ("mn2t_hourly", "min", 20.0, "above", True),
          "mn2t_hourly_fixedm5": ("mn2t_hourly", "min", -5.0, "below", True),
          "mx10ff_hourly_fixed12": ("mx10ff_hourly", "max", 12.0, "above", False),
          "tp24_fixed30": ("tp24", "max", 30.0, "above", True)}
LONGRUNS = [("July 2025", "202507", [("mx2t_hourly_fixed30", "Hot days", "max T ≥ 30 °C"), ("mn2t_hourly_fixed20", "Warm nights", "min T ≥ 20 °C"),
                                     ("mx10ff_hourly_fixed12", "Strong wind", "max ≥ 12 m/s"), ("tp24_fixed30", "Heavy rain", "≥ 30 mm / 24 h")]),
            ("Nov 2024", "202411", [("mn2t_hourly_fixedm5", "Cold nights", "min T ≤ −5 °C"), ("mx10ff_hourly_fixed12", "Strong wind", "max ≥ 12 m/s")])]
MAPS = {"wind": ("202411", "mx10ff_hourly_fixed12", "Daily maximum wind, November 2024"),
        "heat": ("202507", "mx2t_hourly_fixed30", "Daily maximum temperature, July 2025"),
        "cold": ("202411", "mn2t_hourly_fixedm5", "Daily minimum temperature, November 2024")}


def extraction(exp, cfg, step, model):
    p = EVENTS[cfg][0]
    if exp == "heatwaveSummer26":
        return EXTRACTED / (f"{p}_GDT_vs_ifs_{exp}_{model}" if step == "gdt" else f"{p}_{model}_vs_gdt_{exp}")
    return EXTRACTED / ((f"{p}_GDT_vs_ifs_{exp}_longrun" if step == "gdt" else f"{p}_{model}_v5_vs_gdt_{exp}_longrun")
                        + ("_wow" if OPTIONS["all_stations"] and has_wow(exp, cfg) else ""))


def daily(exp, cfg, step, model):
    """Daily values per station, run date and forecast day: lat, lon, sdfor, o, a (reference), b (new)."""
    if model == "all":                                                    # the samples of the three LAMs, each station-day once
        x = pd.concat([daily(exp, cfg, step, m) for m in MODELS], ignore_index=True)
        return x.drop_duplicates(["lat", "lon", "date", "day"], ignore_index=True)
    _, how, _, _, coastal = EVENTS[cfg]
    wow, out = OPTIONS["all_stations"] and has_wow(exp, cfg), []
    for d in (1, 2):
        f, = extraction(exp, cfg, step, model).glob(f"*_day{d}.parquet")
        x = pd.read_parquet(f, columns=["date", "lat", "lon", "sdfor", "lsm", "obs_value", "fc1_value", "fc2_value"] + ["station_id"] * wow)
        if coastal and not OPTIONS["all_stations"]:
            x = x[x["lsm"] > 0.9]
        out.append(x.groupby(["lat", "lon", "date"], sort=False).agg(
            sdfor=("sdfor", "first"), o=("obs_value", how), a=("fc1_value", how), b=("fc2_value", how),
            **({"id": ("station_id", "first")} if wow else {})).reset_index().assign(day=d))
    return pd.concat(out, ignore_index=True)


def ets(h, e, f, n):
    """ETS from hits, observed events, forecast events and sample size."""
    r = e * f / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return (h - r) / (e + f - h - r)


def compare(key):
    """terrain -> (difference in %, significant, smallest number of events per day, start dates) of one comparison.
    key: (experiment, config, step, model[, score]), score ETS (default) or twMAE."""
    exp, cfg, step, model = key[:4]
    score = key[4] if len(key) > 4 else "ETS"
    _, _, thr, event, _ = EVENTS[cfg]
    x = daily(*key[:4])
    is_event = (lambda v: v.astype("float32") <= np.float32(thr)) if event == "below" else (lambda v: v.astype("float32") >= np.float32(thr))
    x["eo"], x["ea"], x["eb"] = is_event(x["o"]), is_event(x["a"]), is_event(x["b"])
    x["ha"], x["hb"], x["n"] = x["eo"] & x["ea"], x["eo"] & x["eb"], 1
    if score == "twMAE":                                                  # the errors take the place of the hits
        o, a, b = ((np.minimum if event == "below" else np.maximum)(x[k].astype(float), thr) for k in "oab")
        x["ha"], x["hb"] = (a - o).abs(), (b - o).abs()
    out = {}
    for t, (lo, hi) in SDFOR.items():
        c = x[(x["sdfor"] >= lo) & (x["sdfor"] < hi)].groupby(["day", "date"])[["eo", "ea", "eb", "ha", "hb", "n"]].sum()
        dates = c.index.get_level_values("date").unique().sort_values()
        c = np.stack([c.loc[d].reindex(dates, fill_value=0).to_numpy(float) for d in (1, 2)])      # day, date, count
        w = np.random.default_rng(SEED).multinomial(len(dates), np.full(len(dates), 1 / len(dates)), N_BOOT)
        w = np.vstack([np.ones(len(dates)), w])                                                   # first row = the full sample
        eo, ea, eb, ha, hb, n = np.moveaxis(np.einsum("bd,kdc->bkc", w, c), 2, 0)
        a, b = (ets(ha, eo, ea, n), ets(hb, eo, eb, n)) if score == "ETS" else (ha / n, hb / n)
        ref = None if model == "all" else load(exp, cfg, step, model, t)      # no scorecard for the three samples together
        if ref is not None and not (np.allclose(a[0], ref[f"{score}_fc1"], atol=2e-3) and np.allclose(b[0], ref[f"{score}_fc2"], atol=2e-3)):
            raise ValueError(f"{key} {t}: {score} {a[0]}, {b[0]} differ from the scorecard {ref[[f'{score}_fc1', f'{score}_fc2']].values.tolist()}")
        diff = (b - a).mean(axis=1)[1:]
        q = np.nanpercentile(diff, [2.5, 97.5])
        out[t] = (_pct_diff(score, a[0].mean(), b[0].mean()), not q[0] <= 0 <= q[1], eo[0].min(), x["date"].nunique())
    return key, out


def tile(ax, x, y, w, h, v, sig, score="ETS"):
    """One cell. Same colour scale for all; significant: black frame and large bold number. Returns the text colour."""
    c = np.array(CMAP(0.5 + np.clip((v if score == "ETS" else -v) / LIMIT[score], -1, 1) / 2)[:3])
    ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=1, zorder=2))
    if sig:                                                               # frame inside the cell, so that neighbours do not overlap
        ax.add_patch(Rectangle((x + 0.035, y + 0.035), w - 0.07, h - 0.07, fc="none", ec="black", lw=2, zorder=3))
    ink = "white" if c @ [0.299, 0.587, 0.114] < 0.55 else INK
    ax.text(x + w / 2, y + h / 2 + 0.01, f"{v:+.0f}".replace("-", "−") if abs(v) >= 0.5 else "0", ha="center", va="center", zorder=3,
            fontsize=(18 if abs(v) < 99.5 else 15) if sig else 13, fontweight="bold" if sig else "normal", color=ink)
    return ink


def heatmap(title, subtitle, blocks, groups, cells, note, f, cw, x0, guide="", score="ETS"):
    """blocks: [(header index, sub-header, column key)]; groups: [(heading, [(label, detail, row key)])].
    A sub-header may have a second line; guide is a text on how to read the figure, below the legend."""
    W, H = 13.33, 7.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    ax.text(0.3, 0.42, title, fontsize=23, fontweight="bold", color=INK, va="center")
    ax.text(0.3, 0.87, subtitle, fontsize=13.5, color=MUTED, va="center")
    xs, x = [], x0
    for i, (hd, _, _) in enumerate(blocks):
        if i:
            x += 0.42 if hd != blocks[i - 1][0] else 0.16
        xs.append(x)
        x += 3 * cw
    sub = any(s for _, s, _ in blocks)
    for hd, text in enumerate(("Global DT vs IFS", "Limited-area models vs Global DT")):
        k = [i for i, b in enumerate(blocks) if b[0] == hd]
        a, b = xs[k[0]], xs[k[-1]] + 3 * cw
        ax.add_patch(Rectangle((a, 1.2), b - a, 0.44, fc=HEAD[hd], ec="none"))
        ax.text((a + b) / 2, 1.42, text, color="white", fontsize=15, fontweight="bold", ha="center", va="center")
    ysub, y = (2.46, 2.66) if any("\n" in s for _, s, _ in blocks) else (2.22, 2.42) if sub else (1.86, 2.06)
    for (hd, s, _), xb in zip(blocks, xs):
        if s:
            name, _, detail = s.partition("\n")
            ax.text(xb + 1.5 * cw, 1.88, name, ha="center", va="center", fontsize=13.5, fontweight="bold", color=HEAD[hd])
            ax.text(xb + 1.5 * cw, 2.14, detail, ha="center", va="center", fontsize=10.5, color=MUTED)
        for t, name in enumerate(TERRAIN):
            ax.text(xb + (t + 0.5) * cw, ysub, name, ha="center", va="center", fontsize=12, color=MUTED)
    n = sum(len(r) for _, r in groups)
    ch = min((6.6 - y - 0.16 * (len(groups) - 1)) / n, 1.05)
    for head, rows in groups:
        ax.add_patch(Rectangle((0.3, y), 0.4, len(rows) * ch, fc="#dddddd", ec="none"))
        ax.text(0.5, y + len(rows) * ch / 2, head, rotation=90, ha="center", va="center", fontsize=13 if len(head) < 12 else 11.5, fontweight="bold", color=INK)
        for lab, detail, rk in rows:
            ax.text(x0 - 0.12, y + ch / 2 - 0.13, lab, ha="right", va="center", fontsize=14, fontweight="bold", color=INK)
            ax.text(x0 - 0.12, y + ch / 2 + 0.15, detail, ha="right", va="center", fontsize=10.5, color=MUTED)
            for (_, _, ck), xb in zip(blocks, xs):
                for t, name in enumerate(TERRAIN):
                    v, sig, events, _ = cells(rk, ck)[name]
                    ink = tile(ax, xb + t * cw, y, cw, ch, v, sig, score)
                    if events < MIN_EVENTS:
                        ax.text(xb + (t + 1) * cw - 0.13, y + 0.17, "†", ha="right", va="center", fontsize=11, color=ink, zorder=4)
            y += ch
        y += 0.16
    # legend, just below the tiles
    dy = y - 6.76
    example, limit = (14, LIMIT[score]) if score == "ETS" else (-35, LIMIT[score])
    tile(ax, x0, 6.72 + dy, 0.8, 0.52, example, True, score)
    ax.text(x0 + 0.88, 6.98 + dy, "significant (95 %)", va="center", fontsize=12.5, fontweight="bold", color=INK)
    tile(ax, x0 + 2.75, 6.72 + dy, 0.8, 0.52, example, False, score)
    ax.text(x0 + 3.63, 6.98 + dy, "not significant", va="center", fontsize=12.5, color=MUTED)
    cax = fig.add_axes([(x0 + 5.85) / W, 1 - (6.99 + dy) / H, 2.5 / W, 0.15 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-limit, limit), CMAP), cax=cax, orientation="horizontal", extend="both",
                      ticks=[-limit, 0, limit])
    cb.ax.set_xticklabels([f"−{limit} %", "0", f"+{limit} %"] if score == "ETS" else [f"+{limit} %", "0", f"−{limit} %"], fontsize=10.5)
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    ax.text(x0 + 5.72, 6.94 + dy, "worse", ha="right", va="center", fontsize=12.5, color=INK)
    ax.text(x0 + 8.48, 6.94 + dy, "better", ha="left", va="center", fontsize=12.5, color=INK)
    ax.text(0.3, 6.2, guide, fontsize=12.5, color=INK, va="center", linespacing=1.6)
    ax.text(0.3, 7.2 if guide else 7.33, note, fontsize=8.5, color=MUTED, va="center", linespacing=1.25)
    fig.savefig(f, dpi=200, facecolor="white")
    plt.close(fig)
    print(f)


def heatmaps(out, score="ETS"):
    hw, hw_events = "heatwaveSummer26", LONGRUNS[0][2][:2]
    cols = [("gdt", None)] + [("lam", m) for m in MODELS]
    keys = [(e, c, s, m, score) for _, e, rows in LONGRUNS for c, *_ in rows for s, m in cols]
    keys += [(hw, c, s, m, score) for c, *_ in hw_events for s, m in [("gdt", "all")] + [("gdt", m) for m in MODELS] + cols[1:]]
    with ProcessPoolExecutor(4) as ex:
        res = {k[:4]: v for k, v in ex.map(compare, keys)}
    what = "event detection (ETS, %)" if score == "ETS" else "the error above the threshold (twMAE, %)"
    formula = "(new − reference) / (1 − reference)" if score == "ETS" else "(new − reference) / reference"
    name = "slide_heatmap" + ("" if score == "ETS" else "_twmae")

    def dates(step, model):
        return res[(hw, hw_events[0][0], step, model)]["flat"][3]

    heatmap("Extreme events: IFS, Global DT and limited-area models",
            f"Change in {what} against station observations, by terrain, forecast days 1–2",
            [(0, "", cols[0])] + [(1, n, ("lam", m)) for m, n in MODELS.items()],
            [(head, [(a, b, (e, c)) for c, a, b in rows]) for head, e, rows in LONGRUNS],
            lambda r, c: res[(*r, *c)],
            f"% = {formula}; the reference is the second model named. Significance: paired bootstrap over forecast dates. "
            "Heavy rain in November is not shown (fewer than 50 events per day).", out / f"{name}_longruns.png", 0.83, 2.35, score=score)
    heatmap("Heatwaves of summer 2026: IFS, Global DT and limited-area models",
            f"Change in {what} against station observations, by terrain, forecast days 1–2",
            [(0, f"All heatwave forecasts\n{dates('gdt', 'all')} start dates", ("gdt", "all"))]
            + [(1, f"{n}\n{dates('lam', m)} start dates", ("lam", m)) for m, n in MODELS.items()],
            [("Summer 2026", [(a, b, (hw, c)) for c, a, b in hw_events])],
            lambda r, c: res[(*r, *c)],
            f"% = {formula}; the reference is the second model named. Significance: paired bootstrap over start dates; "
            "uncertain for ALARO (7 dates).\n† Fewer than 50 observed events on one of the forecast days.",
            out / f"{name}_heatwaves.png", 0.83, 2.35,
            ("Left: does the Global DT detect the events better than the IFS?   Right: does each limited-area model detect them better than the Global DT?\n"
         if score == "ETS" else "Left: is the error of the Global DT smaller than that of the IFS?   Right: is the error of each limited-area model smaller than that of the Global DT?\n") +
            "Each limited-area model ran for different heatwaves and areas, so the three models cannot be ranked against each other.", score)
    return res


def enough_values(x):
    """Rows of the stations with at least 30 of about 60 daily values. The WOW stations have all the hours on
    11 days only (gaps in the archive), at most 21 values: at least half of that."""
    n = x.groupby(["lat", "lon"])["o"].transform("size")
    need = pd.Series(30.0, x.index)
    if "id" in x:
        wow = pd.to_numeric(x["id"]).between(4_200_000_000, 4_299_999_999)
        need[wow] = n[wow].max() / 2
    return x.assign(n=n)[n >= need]


def station_map(which, out):
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    from cartopy.io.shapereader import Reader
    exp, cfg, title = MAPS[which]
    fig = plt.figure(figsize=(13.33, 7.5))
    geo = ccrs.PlateCarree()
    for k, (s, m) in enumerate([("gdt", None)] + [("lam", m) for m in MODELS]):
        ax = fig.add_axes([0.012 + k * 0.2455 + 0.012 * (k > 0), 0.205, 0.232, 0.60], projection=ccrs.LambertConformal(8, 49))
        ax.set_extent([-1.5, 17, 42, 58.5], geo)
        ax.set_facecolor("#dfe8f0")
        ax.add_feature(cf.LAND.with_scale("50m"), fc="#f7f7f5")
        ax.add_feature(cf.COASTLINE.with_scale("50m"), lw=0.6, ec="#777777")
        if Path(BORDERS).exists():
            ax.add_geometries(Reader(BORDERS).geometries(), geo, fc="none", ec="#8a8a8a", lw=0.5)
        x = daily(exp, cfg, s, m)
        x["a"], x["b"] = (x["a"] - x["o"]).abs(), (x["b"] - x["o"]).abs()
        g = enough_values(x).groupby(["lat", "lon"]).agg(a=("a", "mean"), b=("b", "mean")).reset_index()
        g["v"] = 100 * (g["b"] - g["a"]) / g["a"]
        g = g.reindex(g["v"].abs().sort_values().index)       # largest changes on top
        sc = ax.scatter(g["lon"], g["lat"], c=g["v"], s=17 if len(g) < 2000 else 7, cmap=CMAP.reversed(), vmin=-50, vmax=50, transform=geo, lw=0.2, ec="#555555", zorder=5)
        ax.spines["geo"].set(edgecolor=HEAD[k > 0], linewidth=2)
        p = ax.get_position()
        xc = p.x0 + p.width / 2
        fig.text(xc, p.y1 + 0.045, f"{MODELS[m] if m else 'Global DT'} vs {'Global DT' if m else 'IFS'}", ha="center", va="center", fontsize=12.5,
                 fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.35", fc=HEAD[k > 0], ec="none"))
        fig.text(xc, p.y0 - 0.035, f"absolute error {100 * (g['b'].mean() / g['a'].mean() - 1):+.0f} %".replace("-", "−"), ha="center", va="center",
                 fontsize=15, fontweight="bold", color=INK)
        fig.text(xc, p.y0 - 0.07, f"smaller at {100 * (g['v'] < 0).mean():.0f} % of {len(g)} stations", ha="center", va="center", fontsize=11.5, color=MUTED)
    fig.text(0.0225, 0.944, title + ": change in error at each station", fontsize=21, fontweight="bold", color=INK, va="center")
    fig.text(0.0225, 0.893, "Mean absolute error of the daily value, all days of the month (not only extremes), forecast days 1–2", fontsize=13,
             color=MUTED, va="center")
    cax = fig.add_axes([0.36, 0.065, 0.28, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both", ticks=[-50, -25, 0, 25, 50])
    cb.ax.set_xticklabels(["−50 %\nsmaller error", "−25 %", "0", "+25 %", "+50 %\nlarger error"], fontsize=10.5)
    cb.outline.set_visible(False)
    f = out / f"slide_map_{which}.png"
    fig.savefig(f, dpi=200, facecolor="white")
    plt.close(fig)
    print(f)


def station_errors(exp, cfg, step, model):
    """Per station: sdfor, mean absolute error of both models (a, b), change v in %; and the daily errors behind it."""
    x = daily(exp, cfg, step, model)
    x["a"], x["b"] = (x["a"] - x["o"]).abs(), (x["b"] - x["o"]).abs()
    x = enough_values(x)
    g = x.groupby(["lat", "lon"]).agg(sdfor=("sdfor", "first"), a=("a", "mean"), b=("b", "mean")).reset_index()
    g["v"] = 100 * (g["b"] - g["a"]) / g["a"]
    return g, x


def mean_change(g, x):
    """Change (%) of the error averaged over the stations, and its significance (95 %, bootstrap over forecast dates)."""
    d = x.assign(a=x["a"] / x["n"], b=x["b"] / x["n"]).groupby("date")[["a", "b"]].sum().to_numpy()
    w = np.random.default_rng(SEED).multinomial(len(d), np.full(len(d), 1 / len(d)), N_BOOT) @ d
    q = np.percentile(w[:, 1] - w[:, 0], [2.5, 97.5])
    return 100 * (g["b"].mean() / g["a"].mean() - 1), not q[0] <= 0 <= q[1]


def terrain_map(which, out):
    """Rows: terrain class, zoomed to where its stations are and shaded; columns: the four comparisons."""
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    from cartopy.io.shapereader import Reader
    from matplotlib.colors import ListedColormap
    sys.path.insert(0, str(REPO))
    from src.harp_extract import SDFOR_DEFAULT, grib_nearest
    exp, cfg, title = MAPS[which]
    W, H = 13.33, 7.5
    fig = plt.figure(figsize=(W, H))
    geo, cmap = ccrs.PlateCarree(), CMAP.reversed()
    lon, lat = np.meshgrid(np.arange(-8, 25, 0.1), np.arange(43, 60, 0.1))
    sd = np.asarray(grib_nearest(SDFOR_DEFAULT, lat.ravel(), lon.ravel())).reshape(lat.shape)
    borders = list(Reader(BORDERS).geometries()) if Path(BORDERS).exists() else []
    cols = [("gdt", None)] + [("lam", m) for m in MODELS]
    data = [station_errors(exp, cfg, s, m) for s, m in cols]
    x0, w, gap = 1.62, 2.78, 0.07
    top, band = 1.4, 0.27                                     # band: coloured strip with the result above each map
    # row: height (inch), centre and latitude range of the map; the longitude range follows from the panel shape
    rows = {"flat": (1.72, 8.3, (45.2, 58.3)), "hilly": (1.48, 11.3, (44.9, 51.4)), "complex": (1.2, 11.2, (45.2, 48.6))}
    share = []                                                # stations outside the zoom, %
    for t, (h, lon0, (la0, la1)) in rows.items():
        proj = ccrs.Mercator(central_longitude=lon0)
        ylo, yhi = (proj.transform_point(lon0, v, geo)[1] for v in (la0, la1))
        half = (yhi - ylo) * w / h / 2
        lo, hi = SDFOR[t]
        n = 0
        for k, ((s, m), (g, x)) in enumerate(zip(cols, data)):
            left = x0 + k * (w + gap) + 0.12 * (k > 0)
            ax = fig.add_axes([left / W, 1 - (top + band + h) / H, w / W, h / H], projection=proj)
            ax.set_xlim(-half, half)
            ax.set_ylim(ylo, yhi)
            ax.set_facecolor("#f7f7f5")
            ax.pcolormesh(lon, lat, np.where((sd >= lo) & (sd < hi), 1.0, np.nan), transform=geo, cmap=ListedColormap(["#e5dcc8"]), zorder=1,
                          shading="nearest", rasterized=True)
            ax.add_feature(cf.OCEAN.with_scale("50m"), fc="#dfe8f0", zorder=2)
            ax.add_feature(cf.COASTLINE.with_scale("50m"), lw=0.5, ec="#777777", zorder=3)
            ax.add_geometries(borders, geo, fc="none", ec="#8a8a8a", lw=0.5, zorder=3)
            gt, xt = g[(g["sdfor"] >= lo) & (g["sdfor"] < hi)], x[(x["sdfor"] >= lo) & (x["sdfor"] < hi)]
            gt = gt.reindex(gt["v"].abs().sort_values().index)                                   # largest changes on top
            sc = ax.scatter(gt["lon"], gt["lat"], c=gt["v"], s=15 if len(gt) < 1000 else 6, cmap=cmap, vmin=-50, vmax=50, transform=geo, lw=0.25, ec="#333333", zorder=5)
            ax.spines["geo"].set(edgecolor=HEAD[k > 0], linewidth=1.5)
            v, sig = mean_change(gt, xt)
            c = np.array(cmap(0.5 + np.clip(v / 50, -1, 1) / 2)[:3])
            better = 100 * (gt["v"] < 0).mean()
            bx = fig.add_axes([left / W, 1 - (top + band) / H, w / W, band / H])
            bx.axis("off")
            bx.add_patch(Rectangle((0, 0), 1, 1, fc=c, ec="none", transform=bx.transAxes))
            if sig:
                bx.add_patch(Rectangle((0.012, 0.12), 0.976, 0.76, fc="none", ec="black", lw=2, transform=bx.transAxes))
            ink = "white" if c @ [0.299, 0.587, 0.114] < 0.55 else INK
            bx.text(0.035, 0.48, f"{v:+.0f} %".replace("-", "−") if abs(v) >= 0.5 else "0 %", ha="left", va="center", fontsize=13,
                    fontweight="bold" if sig else "normal", color=ink)
            bx.text(0.965, 0.48, f"better at {better:.0f} % of stations", ha="right", va="center", fontsize=9.5, color=ink)
            px = proj.transform_points(geo, gt["lon"].to_numpy(), gt["lat"].to_numpy())
            outside = int(((abs(px[:, 0]) > half) | (px[:, 1] < ylo) | (px[:, 1] > yhi)).sum())
            print(which, t, s, m, f"{v:+.1f}{'*' if sig else ''}", f"better at {better:.0f} % of {len(gt)}, {outside} outside the zoom", flush=True)
            n = max(n, len(gt))
            share.append(100 * outside / len(gt))
            if t == "flat":
                fig.text((left + w / 2) / W, 1 - 1.2 / H, f"{MODELS[m] if m else 'Global DT'} vs {'Global DT' if m else 'IFS'}", ha="center", va="center",
                         fontsize=12.5, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.3", fc=HEAD[k > 0], ec="none"))
        y = 1 - (top + (band + h) / 2) / H
        fig.text(1.5 / W, y + 0.018, t.capitalize(), ha="right", va="center", fontsize=17, fontweight="bold", color=INK)
        fig.text(1.5 / W, y - 0.018, f"{n} stations", ha="right", va="center", fontsize=11, color=MUTED)
        top += band + h + 0.13
    fig.text(0.3 / W, 1 - 0.36 / H, title + ": change in error by terrain", fontsize=21, fontweight="bold", color=INK, va="center")
    fig.text(0.3 / W, 1 - 0.76 / H, "Mean absolute error of the daily value at each station, all days of the month (not only extremes), forecast days 1–2",
             fontsize=13, color=MUTED, va="center")
    cax = fig.add_axes([1.62 / W, 0.46 / H, 3.4 / W, 0.13 / H])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both", ticks=[-50, -25, 0, 25, 50])
    cb.ax.set_xticklabels(["−50 %\nbetter", "−25 %", "0", "+25 %", "+50 %\nworse"], fontsize=10)
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    fig.text(5.6 / W, 0.35 / H, "Band: change in the mean error of the stations; black frame and bold = significant (95 %, paired bootstrap over forecast\n"
             "dates). Dots: change at each station. Beige: area of this terrain class (standard deviation of the sub-grid orography: flat < 40 m,\n"
             "hilly 40–120 m, complex ≥ 120 m). Each row has its own zoom; the stations outside it "
             + (f"({min(share):.0f}–{max(share):.0f} %)" if OPTIONS["all_stations"] else "(3–8 %)") + " are included in the numbers.",
             fontsize=8.5, color=MUTED, va="center", linespacing=1.3)
    f = out / f"slide_map_terrain_{which}.png"
    fig.savefig(f, dpi=200, facecolor="white")
    plt.close(fig)
    print(f, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["heatmaps", "maps", "terrain"])
    add_arguments(ap)
    a = ap.parse_args()
    out = output_folder(a)
    if a.only in (None, "heatmaps"):
        for score in LIMIT:
            for k, r in heatmaps(out, score).items():
                print(score, *k, {t: f"{v:+.1f}{'*' if s else ''} n>={int(n)}" for t, (v, s, n, _) in r.items()})
    if a.only in (None, "maps"):
        for w in MAPS:
            station_map(w, out)
    if a.only in (None, "terrain"):
        with ProcessPoolExecutor(3) as ex:
            list(ex.map(terrain_map, MAPS, [out] * len(MAPS)))

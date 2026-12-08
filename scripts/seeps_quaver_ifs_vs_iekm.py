#!/usr/bin/env python
"""SEEPS of 24 h precipitation, IFS operational (model 1) vs iekm (model 2),
computed with quaver exactly as in the ECMWF operational verification against
surface observations (quaver qsuite detobs_surface):

  - forecasts: 00 UTC runs, 24 h accumulation ending at the verified step
    (period=24), native grid (O1280 / O2560), no truncation;
  - reference: surface observations with the operational filters
    ["toss", "seeps_filter"] and the SEEPS station climatology
    (stationclimatology(), climat 'rodw', 1980-2009); seeps_filter keeps
    stations with climatological dry probability 0.10 <= p1 < 0.85;
  - spatial mean weighted by station density;
  - quaver stores 1 - SEEPS per date; period mean = mean of daily values on
    dates available for both models; significance from quaver's
    normalised_difference + block_bootstrap (95 %).

The only addition to the operational setup is the terrain split (flat /
hilly / complex). It is an extra OBSERVATION filter (TerrainFilter below):
each station is classified by the IFS operational sub-grid orography
(sdfor_tco1279) at its nearest O1280 grid point, and stations outside the
class are removed before scoring, exactly like seeps_filter removes stations.
Both models are therefore verified on the same stations. (quaver's
custom_mask preprocessor is NOT usable for SEEPS: it sets the forecast to NaN
and ScoresLibAux.seepsField categorises NaN forecasts as "dry", so masked
stations would be scored as dry forecasts.) Each terrain class is stored
under its own vstream.

Usage:
  python scripts/seeps_quaver_ifs_vs_iekm.py compute m1|m2 YYYY-MM-DD YYYY-MM-DD
  python scripts/seeps_quaver_ifs_vs_iekm.py retrieve YYYY-MM-DD YYYY-MM-DD
Environment: system python3/3.12.11-01, quaver 3.6.4 + vtb 1.2.6 (see
scripts/submit_seeps_quaver.sh).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/usr/local/apps/quaver/3.6.4/lib/python3.12/site-packages")

REPO = Path(__file__).resolve().parent.parent
SDFOR = "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"      # IFS oper sub-grid orography
OROG_RANGES = {"flat": (0, 40), "hilly": (40, 120), "complex": (120, 3000)}
TERRAINS = ["all", "flat", "hilly", "complex"]

MODELS = {
    "m1": dict(name="ifs_oper", Class="od", expver="0001", grid="O1280", database="marsod"),
    "m2": dict(name="iekm", Class="rd", expver="iekm", grid="O2560", database=None),
}
STEP = 72                 # day 3: 24 h accumulation 48-72 h
DOMAIN = "n.hem"          # NH extratropics, 20-90 N
OUT_DIR = REPO / "results" / "tp24_SEEPS_quaver_ifsvsiekm_day3_AprMar2026_nhextrop"
_USER = os.environ.get("USER", "user")


def vstream(terrain):
    return f"{_USER}_seeps3_{terrain[:2]}"[:20]     # e.g. moeg_seeps3_fl


_SDFOR_TREE = None


def _sdfor_lookup():
    """KD-tree over the O1280 sub-grid orography (unit-sphere coordinates)."""
    global _SDFOR_TREE
    if _SDFOR_TREE is None:
        import metview as mv
        from scipy.spatial import cKDTree
        f = mv.read(SDFOR)
        lat = np.radians(np.asarray(mv.latitudes(f), dtype=float))
        lon = np.radians(np.asarray(mv.longitudes(f), dtype=float))
        val = np.asarray(mv.values(f), dtype=float)
        xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        _SDFOR_TREE = (cKDTree(xyz), val)
    return _SDFOR_TREE


def terrain_filter(terrain):
    """quaver observation filter keeping stations of one terrain class."""
    from quaver.quaver.ObsFilters import ObsFilter
    lo, hi = OROG_RANGES[terrain]

    class TerrainFilter(ObsFilter):
        def __call__(self, observations, **kwargs):
            tree, val = _sdfor_lookup()
            lat = np.radians(np.asarray(observations.latitudes, dtype=float))
            lon = np.radians(np.asarray(observations.longitudes, dtype=float))
            _, idx = tree.query(np.column_stack([np.cos(lat) * np.cos(lon),
                                                 np.cos(lat) * np.sin(lon), np.sin(lat)]))
            sd = val[idx]
            keep = (sd >= lo) & (sd < hi)
            observations.array = observations.array.where(
                xr_keep(observations.array, keep))
            return observations

        def __str__(self):
            return f'"terrain {terrain} ({lo}-{hi} m sdfor)"'

    return TerrainFilter()


def xr_keep(array, keep):
    """Broadcast a per-station boolean onto the observation DataArray."""
    import xarray as xr
    from vtb import Fieldset
    return xr.DataArray(keep, dims=[Fieldset.FIELD_DIM_NAME]).broadcast_like(array)


def _quaver():
    import __main__
    import quaver  # noqa: F401
    from quaver import (compute, forecast, specifics, surfaceobservations,
                        StepSequence, stationclimatology)
    syms = dict(compute=compute, forecast=forecast, specifics=specifics,
                surfaceobservations=surfaceobservations, StepSequence=StepSequence,
                stationclimatology=stationclimatology)
    for k, v in syms.items():       # quaver's ClassFinder looks these up in __main__
        setattr(__main__, k, v)
    return syms


def run_compute(model, start, end):
    q = _quaver()
    m = MODELS[model]
    for d in pd.date_range(start, end, freq="D"):
        fc_kw = dict(date=int(d.strftime("%Y%m%d00")), step=q["StepSequence"](STEP, STEP, 24),
                     Class=m["Class"], expver=m["expver"], stream="oper", type="fc")
        if m["database"]:
            fc_kw["database"] = m["database"]
        for terrain in TERRAINS:
            filters = ["toss", "seeps_filter"]
            if terrain != "all":
                filters.append(terrain_filter(terrain))
            kw = dict(
                forecast=q["forecast"](**fc_kw),
                reference=q["surfaceobservations"](observation_filter=filters,
                                                   climatology=q["stationclimatology"]()),
                specifics=q["specifics"](levtype="sfc", score="seeps", domain=[DOMAIN], parameter="tp",
                                         period=24, grid=m["grid"], truncation="none"),
                spatial_mean_weights="station_density", vstream=vstream(terrain), overwrite="yes")
            try:
                q["compute"](**kw)
                print(f"OK {m['name']} {d:%Y-%m-%d} {terrain}", flush=True)
            except Exception as e:
                print(f"FAILED {m['name']} {d:%Y-%m-%d} {terrain}: {e}", flush=True)


def _scoredata(model, terrain, dates):
    from quaver import scoredata
    m = MODELS[model]
    return scoredata(parameter="tp", levtype="sfc", score="seeps", domain_name=DOMAIN,
                     date=list(dates), step=pd.to_timedelta(f"{STEP}h"), vstream=vstream(terrain),
                     Class=m["Class"], expver=m["expver"], stream="oper", type="fc", climat="rodw")


def run_retrieve(start, end):
    from quaver import confintmakers
    from quaver.quaver.ScoreData import ScoreData
    dates = list(pd.date_range(start, end, freq="D"))
    rows = []
    for terrain in TERRAINS:
        sd1, sd2 = _scoredata("m1", terrain, dates), _scoredata("m2", terrain, dates)
        d1 = sd1.data().dropna(subset=["value"]); d2 = sd2.data().dropna(subset=["value"])
        common = sorted(set(d1["date"]) & set(d2["date"]))
        sd1, sd2 = _scoredata("m1", terrain, common), _scoredata("m2", terrain, common)
        ScoreData.equalise([sd1, sd2])
        skill1 = float(sd1.mean()["value"].iloc[0]); skill2 = float(sd2.mean()["value"].iloc[0])
        nd = sd2.normalised_difference(sd1, normalisation_method="control")
        ndm = nd.mean(confint_maker=confintmakers.block_bootstrap(confidence=95))
        if "value_lower" in ndm.columns and "value_upper" in ndm.columns:
            lo, hi = float(ndm["value_lower"].iloc[0]), float(ndm["value_upper"].iloc[0])
        else:                       # e.g. too few dates for the block bootstrap
            print(f"  no confidence interval for {terrain}; columns: {list(ndm.columns)}")
            lo = hi = np.nan
        s1, s2 = 1 - skill1, 1 - skill2
        rows.append(dict(terrain=terrain, n_dates=len(common), n_dates_m1=d1["date"].nunique(),
                         n_dates_m2=d2["date"].nunique(),
                         SEEPS_fc1=s1, SEEPS_fc2=s2, SEEPS_diff=s2 - s1,
                         SEEPS_pct_change=100 * (s2 - s1) / s1,
                         one_minus_SEEPS_fc1=skill1, one_minus_SEEPS_fc2=skill2,
                         normdiff_skill=float(ndm["value"].iloc[0]), normdiff_ci_low=lo, normdiff_ci_high=hi,
                         SEEPS_is_significant=bool(lo > 0 or hi < 0)))
        print(rows[-1], flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "seeps_day3_ifs_oper_vs_iekm.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


TERRAIN_LABEL = {"all": "All stations", "flat": "Flat (sdfor < 40 m)",
                 "hilly": "Hilly (40-120 m)", "complex": "Complex (> 120 m)"}
COL = {"m1": "#0000ff", "m2": "#ff0000"}          # quaver 'paper' scheme: blue, red
RUNMEAN = 30                                      # days, centred


def _daily(start, end):
    """Daily 1-SEEPS for both models and all terrain classes (cached as CSV)."""
    out = OUT_DIR / "seeps_day3_daily.csv"
    if out.exists():
        return pd.read_csv(out, parse_dates=["date"])
    dates = list(pd.date_range(start, end, freq="D"))
    frames = []
    for terrain in TERRAINS:
        for model in ("m1", "m2"):
            d = _scoredata(model, terrain, dates).data()[["date", "value"]].dropna()
            frames.append(d.assign(terrain=terrain, model=MODELS[model]["name"]))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def run_plot(start, end):
    """ECMWF/quaver-style figures: 1-SEEPS time series with running mean, and the
    normalised difference of iekm relative to IFS oper with 95 % block-bootstrap CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    df = _daily(start, end)
    summ = pd.read_csv(OUT_DIR / "seeps_day3_ifs_oper_vs_iekm.csv").set_index("terrain")
    n1, n2 = MODELS["m1"]["name"], MODELS["m2"]["name"]
    lab = {n1: "IFS oper (0001, O1280)", n2: "iekm (O2560)"}
    period = f"{pd.Timestamp(start):%-d %b %Y} - {pd.Timestamp(end):%-d %b %Y}"
    head = ("24 h precipitation, SEEPS, day 3 (T+48-72 h), 00 UTC, N.Hem extratropics (20-90N)\n"
            f"vs SYNOP, climatology rodw 1980-2009, station-density weighted; initial dates {period}")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # --- 1) time series of 1-SEEPS ------------------------------------------------
    fig, axs = plt.subplots(len(TERRAINS), 1, figsize=(10, 2.6 * len(TERRAINS)), sharex=True)
    for ax, terrain in zip(axs, TERRAINS):
        wide = df[df.terrain == terrain].pivot(index="date", columns="model", values="value")
        wide = wide.dropna()                                    # common dates
        for name, key in ((n1, "m1"), (n2, "m2")):
            s = wide[name]
            rm = s.rolling(RUNMEAN, center=True, min_periods=RUNMEAN // 2 + 1).mean()
            ax.plot(s.index, s, color=COL[key], lw=0.5, alpha=0.3)
            ax.plot(rm.index, rm, color=COL[key], lw=2.0,
                    label=f"{lab[name]}  mean {s.mean():.3f}")
        ax.set_title(TERRAIN_LABEL[terrain], loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("1 - SEEPS")
        ax.grid(color="0.85", lw=0.6)
        ax.legend(loc="lower right", fontsize=9, frameon=False, ncol=2)
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axs[-1].set_xlabel("Initial date")
    fig.suptitle(head + f"\nthin: daily values; thick: {RUNMEAN}-day centred running mean",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    _save(fig, "seeps_day3_timeseries")

    # --- 2) running-mean normalised difference time series ------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    tcol = {"all": "black", "flat": "#1b9e77", "hilly": "#d95f02", "complex": "#7570b3"}
    for terrain in TERRAINS:
        wide = df[df.terrain == terrain].pivot(index="date", columns="model", values="value").dropna()
        r1 = wide[n1].rolling(RUNMEAN, center=True, min_periods=RUNMEAN // 2 + 1).mean()
        r2 = wide[n2].rolling(RUNMEAN, center=True, min_periods=RUNMEAN // 2 + 1).mean()
        ax.plot(wide.index, 100 * (r2 - r1) / r1, color=tcol[terrain],
                lw=2.4 if terrain == "all" else 1.4, label=TERRAIN_LABEL[terrain])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Normalised difference in 1 - SEEPS (%)\n(iekm - IFS oper) / IFS oper")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_xlabel("Initial date")
    ax.grid(color="0.85", lw=0.6)
    ax.legend(fontsize=9, frameon=False, ncol=4, loc="upper left")
    ax.set_title(head + f"\n{RUNMEAN}-day centred running means; positive = iekm better",
                 fontsize=10, loc="left")
    fig.tight_layout()
    _save(fig, "seeps_day3_normdiff_timeseries")

    # --- 3) period-mean normalised difference with 95 % CI (quaver mean-plot style) --
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(TERRAINS))
    for i, terrain in enumerate(TERRAINS):
        r = summ.loc[terrain]
        v, lo, hi = 100 * r.normdiff_skill, 100 * r.normdiff_ci_low, 100 * r.normdiff_ci_high
        ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", color=COL["m2"], ms=7,
                    capsize=6, lw=2)
        ax.text(i + 0.1, v, f"{v:+.2f}", va="center", fontsize=9)
    ax.axhline(0, color=COL["m1"], lw=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([TERRAIN_LABEL[t].replace(" (", "\n(") for t in TERRAINS], fontsize=9)
    ax.set_xlim(-0.5, len(TERRAINS) - 0.5)
    ax.set_ylabel("Normalised difference in 1 - SEEPS (%)")
    ax.grid(axis="y", color="0.85", lw=0.6)
    n = int(summ["n_dates"].min())
    ax.set_title("24 h precipitation, SEEPS, day 3, N.Hem extratropics\n"
                 f"iekm relative to IFS oper (blue line), {n} initial dates\n"
                 "positive = iekm better; bars: 95 % confidence (block bootstrap)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    _save(fig, "seeps_day3_normdiff_mean")


def _save(fig, stem):
    import matplotlib.pyplot as plt
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("written", OUT_DIR / f"{stem}.png")


def main():
    # Positional only: ECMWF's sbatch wrapper rejects --options after the script name.
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["compute", "retrieve", "plot"])
    ap.add_argument("args", nargs="*", help="compute: MODEL START END; retrieve|plot: START END")
    a = ap.parse_args()
    if a.action == "compute":
        model, start, end = a.args
        run_compute(model, start, end)
    elif a.action == "plot":
        start, end = a.args
        run_plot(start, end)
    else:
        start, end = a.args
        run_retrieve(start, end)


if __name__ == "__main__":
    main()

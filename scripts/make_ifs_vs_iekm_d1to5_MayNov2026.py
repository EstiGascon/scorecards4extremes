#!/usr/bin/env python
"""Generate deterministic scorecard configs: IFS-single operational (model 1) vs
iekm (DestinE 49r1 RD experiment, model 2), forecast days 1-5, NH extratropics.

Initialisations 2026-05-12 (first date of the new operational IFS version) to
2026-11-25 (00 UTC), so that day-5 forecasts are verified up to 2026-11-30.
6-hourly lead times and observations. Orography flat | hilly | complex, no
season split. Standard per-variable scorecards (one heatmap per score).

Variables: mx2t > p99, mn2t < p1, tp24 > p99, mx10ff > p99 (coastal stations
kept for wind); per-station thresholds from the local obs climatology.

Data reuse:
  - day 3 is linked from the IFS vs iekm day-3 run (ifsvsiekm_day3_DecNov2026,
    same pipeline/region/obs; dates outside this period are dropped at scoring),
    so the extraction chunks only retrieve days 1, 2, 4, 5;
  - mn2t is scored on the mx2t extraction (scripts/score_from_shared_extraction.sh).

Writes configs/deterministic/config_<tag>.yaml and chunk configs under
configs/_chunks/. Launch with scripts/launch_ifs_vs_iekm_d1to5.sh.
"""
import copy
import datetime as dt
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_ifs_vs_iekm_day3_DecNov2026 as day3  # noqa: E402  (models, aux fields, variable settings)

REPO = Path(__file__).resolve().parent.parent
DET = REPO / "configs" / "deterministic"
CHUNKS = REPO / "configs" / "_chunks"

LABEL = "MayNov2026"
START, END = dt.date(2026, 5, 12), dt.date(2026, 11, 25)
N_CHUNKS = 7
FORECAST_DAYS = [1, 2, 3, 4, 5]
REUSED_DAY = 3
REGION, AREA = "nhextrop", "nh_extratropics"

TEMP_SCORES = ["ETS", "PSS", "POD", "FAR", "twMAE", "twMAE_hit_mae",
               "twMAE_miss_severity", "twMAE_fa_severity", "twRMSE", "bias", "mae", "rmse"]
WIND_SCORES = ["ETS", "PSS", "SEDI", "EDI", "POD", "FAR", "twMAE", "twMAE_hit_mae",
               "twMAE_miss_severity", "twMAE_fa_severity", "twRMSE", "bias", "mae", "rmse"]
PRECIP_SCORES = ["ETS", "PSS", "POD", "FAR", "twMAE", "twRMSE", "bias", "mae", "rmse"]
SCORES = {"mx2t": TEMP_SCORES, "mn2t": TEMP_SCORES, "tp24": PRECIP_SCORES, "mx10ff": WIND_SCORES}


def tag(var):
    return f"{var}_method3_quaverextract_{day3.VARS[var]['thr']}_ifsvsiekm_d1to5_{LABEL}_{REGION}"


def config(var):
    v = day3.VARS[var]
    return {
        "variable": var, "start_date": START.isoformat(), "end_date": END.isoformat(),
        "mode": "deterministic", "backend": "quaver_extract",
        "forecast_days": FORECAST_DAYS, "lead_time_frequency": 6,
        "skip_extraction_if_exists": True, "skip_scoring_if_exists": True,
        "read_data": {
            "forecast_model1": day3.model_block(day3.MODEL1, v["factor"]),
            "forecast_model2": day3.model_block(day3.MODEL2, v["factor"]),
            "observation_source": "quaver", "quaver_obs": {"sources": ["synop", "hdobs"]}},
        "preprocess": {"wind_speed_from_components": False, "lapse_rate_correction": v["lapse"],
                       "lapse_rate": -0.0065,
                       "precipitation_accumulation_hours": 24 if var == "tp24" else None},
        "extract_points": {"output_path": f"./extracted_points/{tag(var)}",
                           "save_format": "pandas", "area": AREA, "interpolation_method": "nearest"},
        "auxiliary_fields": {"model1": dict(day3.MODEL1["aux"]), "model2": dict(day3.MODEL2["aux"]),
                             "sdfor_path": day3.SDFOR},
        "filter": {"lead_times": None, "season": None,
                   "orography_type": ["flat", "hilly", "complex"],
                   "orography_ranges": {"flat": [0, 40], "hilly": [40, 120], "complex": [120, 3000]},
                   "remove_coastal_stations": v["remove_coastal"], "coastal_lsm_threshold": 0.9,
                   **v["extra_filter"]},
        "threshold": {"method": "local_obs_climatology", "event_type": v["event_type"],
                      "local_obs_climatology": {"path": "./obs_clim_local", "parameter": v["clim_param"],
                                                "percentile": v["percentile"], "window_days": 1,
                                                "n_years": 20, "first_year": 2005, "last_year": 2024,
                                                "min_availability_pct": 65}},
        "scores": {"deterministic": SCORES[var], "stratify_by": ["lead_time"]},
        "bootstrap": {"enabled": True, "n_samples": 200, "confidence_level": 0.95},
        "save": {"output_directory": f"./results/{tag(var)}",
                 "save_scores_csv": True, "save_forecast_obs_pairs": False},
        "plot": {"heatmap_style": "smooth", "enabled": True, "dpi": 300, "format": "png"},
    }


HEADER = """\
# ============================================================================
# DETERMINISTIC (quaver_extract) -- {var} {thr}, IFS oper vs iekm, NH extratropics
# model1 = IFS-single operational (class od, 0001, tco1279) -- reference
# model2 = iekm, DestinE 49r1 RD experiment (tco2559) -- evaluated
# Inits {start}..{end} (00 UTC), forecast days 1-5, 6-hourly lead times and obs.
# Orography flat | hilly | complex, no season split. Threshold: per-station
# {pct} from local obs climatology ({event}). Coastal stations {coastal}.
# Day 3 linked from the ifsvsiekm_day3_DecNov2026 extraction.
# Generated by scripts/make_ifs_vs_iekm_d1to5_MayNov2026.py -- edit that, not this file.
# ============================================================================

"""


def main():
    n_days = (END - START).days + 1
    edges = [START + dt.timedelta(days=round(i * n_days / N_CHUNKS)) for i in range(N_CHUNKS + 1)]
    ranges = [(edges[i].isoformat(), (edges[i + 1] - dt.timedelta(days=1)).isoformat()) for i in range(N_CHUNKS)]
    for var in ["mx2t", "mn2t", "tp24", "mx10ff"]:
        v = day3.VARS[var]
        cfg = config(var)
        name = f"config_{tag(var)}"
        hdr = HEADER.format(var=var, thr=v["thr"], start=START, end=END, pct=f"p{v['percentile']}",
                            event=v["event_type"], coastal="kept" if not v["remove_coastal"] else "removed")
        day3.write_yaml(DET / f"{name}.yaml", cfg, hdr)
        print(name)
        if var == "mn2t":   # scored on the mx2t extraction
            continue

        base = REPO / "extracted_points" / tag(var)
        base.mkdir(parents=True, exist_ok=True)
        fname = f"{var}_{day3.MODEL1['name']}_vs_{day3.MODEL2['name']}_day{REUSED_DAY}.parquet"
        src_dir = f"{var}_method3_quaverextract_{v['thr']}_ifsvsiekm_day3_DecNov2026_{REGION}"
        assert (REPO / "extracted_points" / src_dir / fname).exists(), f"missing reused {src_dir}/{fname}"
        link = base / fname
        if not link.exists():
            os.symlink(f"../{src_dir}/{fname}", link)

        cdir = CHUNKS / name
        cdir.mkdir(parents=True, exist_ok=True)
        for i, (lo, hi) in enumerate(ranges):
            ch = copy.deepcopy(cfg)
            ch["start_date"], ch["end_date"] = lo, hi
            ch["forecast_days"] = [d for d in FORECAST_DAYS if d != REUSED_DAY]
            ch["extraction_only"] = True
            ch["extract_points"]["output_path"] = f"./extracted_points/{tag(var)}_chunk{i}"
            day3.write_yaml(cdir / f"{name}_chunk{i}.yaml", ch)
    for i, (lo, hi) in enumerate(ranges):
        print(f"chunk{i}: {lo}..{hi}")


if __name__ == "__main__":
    main()

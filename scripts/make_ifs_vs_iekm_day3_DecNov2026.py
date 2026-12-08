#!/usr/bin/env python
"""Generate deterministic configs: IFS-single operational (model 1) vs iekm
(DestinE 49r1 RD experiment, model 2), day 3 only, NH extratropics.

Periods (--period, valid dates = inits + 3 days; day 3 = steps 54-72 h, 6-hourly):
  DecNov2026 : inits 2025-11-28 .. 2026-11-27 -> valid 2025-12-01 .. 2026-11-30
  AprMar2026 : inits 2025-03-29 .. 2026-03-28 -> valid 2025-04-01 .. 2026-03-31
               (ends before the IFS operational change of 2026-05-12). Its last
               four extraction chunks are links to DecNov2026 chunks 0-3, which
               cover the overlapping inits, so only Apr-Nov 2025 is retrieved.

Variables (one config each): mx2t > p99, tp24 > p99, mx10ff > p99 (coastal
stations kept), mn2t < p1 -- thresholds from the per-station local obs
climatology. Orography split flat | hilly | complex, seasons pooled.

Also writes the specs for scripts/plot_combined_variables.py: the ETS / PSS /
twMAE scorecard and the single-score twMAE and ETS grids.

Writes configs/deterministic/config_<tag>.yaml, chunk configs under
configs/_chunks/ and configs/_combine/ifsvsiekm_day3_<period>_nhextrop*.yaml.
Usage: python scripts/make_ifs_vs_iekm_day3_DecNov2026.py --period AprMar2026
Launch with scripts/launch_ifs_vs_iekm_day3.sh <period>.
"""
import argparse
import copy
import datetime as dt
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DET = REPO / "configs" / "deterministic"
CHUNKS = REPO / "configs" / "_chunks"
COMBINE = REPO / "configs" / "_combine"

PERIODS = {
    "DecNov2026": dict(start=dt.date(2025, 11, 28), end=dt.date(2026, 11, 27),
                       valid="Dec 2025 – Nov 2026", n_new=12, reuse=None),
    # new chunks for 2025-03-29..2025-11-27; DecNov2026 chunks 0-3 (inits
    # 2025-11-28..2026-03-29) are linked in; dates after `end` are dropped at scoring.
    "AprMar2026": dict(start=dt.date(2025, 3, 29), end=dt.date(2026, 3, 28),
                       valid="Apr 2025 – Mar 2026", n_new=8, new_end=dt.date(2025, 11, 27),
                       reuse=("DecNov2026", [0, 1, 2, 3])),
}
PERIOD_LABEL = None   # set in main()
START = END = None
REGION, AREA = "nhextrop", "nh_extratropics"

MODEL1 = {"name": "ifs_oper", "class_": "od", "expver": "0001",
          "aux": {"lsm_path": "/ec/vol/destine/continuous_evaluation/lsm_tco1279.grib",
                  "orog_path": "/ec/vol/destine/continuous_evaluation/hres_orog.grib"}}
MODEL2 = {"name": "iekm", "class_": "rd", "expver": "iekm",
          "aux": {"lsm_path": "/ec/vol/destine/continuous_evaluation/lsm_tco2559.grib",
                  "orog_path": "/ec/vol/destine/continuous_evaluation/destine_orog.grib"}}
SDFOR = "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"

OROG_TYPES = ["flat", "hilly", "complex"]
OROG_RANGES = {"flat": [0, 40], "hilly": [40, 120], "complex": [120, 3000]}

TEMP_SCORES = ["ETS", "PSS", "SEDI", "POD", "FAR", "twMAE", "twRMSE", "bias", "mae", "rmse"]
PRECIP_SCORES = TEMP_SCORES
WIND_SCORES = TEMP_SCORES

# order = column order in the combined scorecard
VARS = {
    "mx2t": dict(thr="p99obsclim", percentile=99, event_type="above", clim_param="mx2t",
                 remove_coastal=True, lapse=True, factor=1.0, label="Max 2 m T > p99",
                 extra_filter={"min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
                 scores=TEMP_SCORES),
    "tp24": dict(thr="p99obsclim", percentile=99, event_type="above", clim_param="tp",
                 remove_coastal=True, lapse=False, factor=1000.0, label="24 h precip > p99",
                 extra_filter={"min_valid_precipitation": 0.0, "max_valid_precipitation": 800.0},
                 scores=PRECIP_SCORES),
    "mx10ff": dict(thr="p99obsclim", percentile=99, event_type="above", clim_param="mx10ff",
                   remove_coastal=False, lapse=False, factor=1.0, label="Max 10 m wind > p99",
                   extra_filter={"min_valid_wind_speed": 0.0, "max_valid_wind_speed": 100.0},
                   scores=WIND_SCORES),
    "mn2t": dict(thr="p1obsclim", percentile=1, event_type="below", clim_param="mn2t",
                 remove_coastal=True, lapse=True, factor=1.0, label="Min 2 m T < p1",
                 extra_filter={"min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
                 scores=TEMP_SCORES),
}


def _split(start, end, n):
    n_days = (end - start).days + 1
    edges = [start + dt.timedelta(days=round(i * n_days / n)) for i in range(n + 1)]
    return [(edges[i].isoformat(), (edges[i + 1] - dt.timedelta(days=1)).isoformat()) for i in range(n)]


def chunk_ranges(period):
    """[(lo, hi, reused_from_dir_or_None), ...] for every chunk of `period`."""
    p = PERIODS[period]
    if p["reuse"] is None:
        return [(lo, hi, None) for lo, hi in _split(p["start"], p["end"], p["n_new"])]
    out = [(lo, hi, None) for lo, hi in _split(p["start"], p["new_end"], p["n_new"])]
    src_period, idx = p["reuse"]
    src_ranges = chunk_ranges(src_period)
    for k in idx:
        lo, hi, _ = src_ranges[k]
        out.append((lo, min(hi, p["end"].isoformat()), (src_period, k)))
    return out


def tag(var, period=None):
    return f"{var}_method3_quaverextract_{VARS[var]['thr']}_ifsvsiekm_day3_{period or PERIOD_LABEL}_{REGION}"


def model_block(m, factor):
    return {"name": m["name"], "source": "quaver", "unit_conversion_factor": factor,
            "quaver": {"class": m["class_"], "expver": m["expver"], "stream": "oper", "type": "fc"}}


def base_config(var):
    v = VARS[var]
    return {
        "variable": var, "start_date": START.isoformat(), "end_date": END.isoformat(),
        "mode": "deterministic", "backend": "quaver_extract",
        "forecast_days": [3], "lead_time_frequency": 6,
        "skip_extraction_if_exists": True, "skip_scoring_if_exists": True,
        "read_data": {
            "forecast_model1": model_block(MODEL1, v["factor"]),
            "forecast_model2": model_block(MODEL2, v["factor"]),
            "observation_source": "quaver", "quaver_obs": {"sources": ["synop", "hdobs"]}},
        "preprocess": {"wind_speed_from_components": False, "lapse_rate_correction": v["lapse"],
                       "lapse_rate": -0.0065,
                       "precipitation_accumulation_hours": 24 if var == "tp24" else None},
        "extract_points": {"output_path": f"./extracted_points/{tag(var)}",
                           "save_format": "pandas", "area": AREA, "interpolation_method": "nearest"},
        "auxiliary_fields": {"model1": dict(MODEL1["aux"]), "model2": dict(MODEL2["aux"]),
                             "sdfor_path": SDFOR},
        "filter": {"lead_times": None, "season": None,
                   "orography_type": OROG_TYPES, "orography_ranges": OROG_RANGES,
                   "remove_coastal_stations": v["remove_coastal"], "coastal_lsm_threshold": 0.9,
                   **v["extra_filter"]},
        "threshold": {"method": "local_obs_climatology", "event_type": v["event_type"],
                      "local_obs_climatology": {"path": "./obs_clim_local", "parameter": v["clim_param"],
                                                "percentile": v["percentile"], "window_days": 1,
                                                "n_years": 20, "first_year": 2005, "last_year": 2024,
                                                "min_availability_pct": 65}},
        "scores": {"deterministic": v["scores"], "stratify_by": ["lead_time"]},
        "bootstrap": {"enabled": True, "n_samples": 200, "confidence_level": 0.95},
        "save": {"output_directory": f"./results/{tag(var)}",
                 "save_scores_csv": True, "save_forecast_obs_pairs": False},
        "plot": {"heatmap_style": "smooth", "enabled": True, "dpi": 300, "format": "png",
                 "color_limits": {"ETS": 30, "PSS": 30, "twMAE": 30}},
    }


HEADER = """\
# ============================================================================
# DETERMINISTIC (quaver_extract) -- {var} {thr}, IFS oper vs iekm, NH extratropics
# model1 = IFS-single operational (class od, 0001, tco1279) -- reference
# model2 = iekm, DestinE 49r1 RD experiment (tco2559) -- evaluated
# Day 3 only (steps 54-72 h, 6-hourly). Inits {start}..{end} -> valid {valid}.
# Seasons pooled; orography flat | hilly | complex.
# Threshold: per-station {pct} from local obs climatology ({event}). Coastal stations {coastal}.
# Feeds the 4-variable ETS/PSS/twMAE scorecard (scripts/plot_combined_variables.py).
# Generated by scripts/make_ifs_vs_iekm_day3_DecNov2026.py -- edit that, not this file.
# ============================================================================

"""


def write_yaml(path, cfg, header=""):
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


def main():
    global PERIOD_LABEL, START, END
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=sorted(PERIODS), default="DecNov2026")
    PERIOD_LABEL = ap.parse_args().period
    P = PERIODS[PERIOD_LABEL]
    START, END = P["start"], P["end"]
    DET.mkdir(parents=True, exist_ok=True)
    COMBINE.mkdir(parents=True, exist_ok=True)
    ranges = chunk_ranges(PERIOD_LABEL)
    spec_vars = []
    for var, v in VARS.items():
        cfg = base_config(var)
        name = f"config_{tag(var)}"
        hdr = HEADER.format(var=var, thr=v["thr"], start=START, end=END, valid=P["valid"],
                            pct=f"p{v['percentile']}",
                            event=v["event_type"], coastal="kept" if not v["remove_coastal"] else "removed")
        write_yaml(DET / f"{name}.yaml", cfg, hdr)

        spec_vars.append({"config": f"configs/deterministic/{name}.yaml", "label": v["label"]})
        print(name)
        if var == "mn2t":   # scored on the mx2t extraction (scripts/score_from_shared_extraction.sh)
            continue
        cdir = CHUNKS / name
        cdir.mkdir(parents=True, exist_ok=True)
        for i, (lo, hi, reused) in enumerate(ranges):
            ch = copy.deepcopy(cfg)
            ch["start_date"], ch["end_date"] = lo, hi
            ch["extraction_only"] = True
            ch["extract_points"]["output_path"] = f"./extracted_points/{tag(var)}_chunk{i}"
            write_yaml(cdir / f"{name}_chunk{i}.yaml", ch)
            if reused:   # link an already-extracted chunk of another period
                link = REPO / "extracted_points" / f"{tag(var)}_chunk{i}"
                target = f"{tag(var, reused[0])}_chunk{reused[1]}"
                if not link.exists():
                    os.symlink(target, link)

    row_order = ["mn2t", "mx2t", "tp24", "mx10ff"]   # min then max temperature, next to each other
    spec_vars.sort(key=lambda v: row_order.index(v["config"].split("config_")[1].split("_")[0]))
    base = {
        "title": f"iekm (DestinE 49r1) vs IFS oper — Day 3 — NH Extratropics — valid {P['valid']}",
        "forecast_day": 3,
        "output_dir": f"results/ifsvsiekm_day3_{PERIOD_LABEL}_{REGION}_combined",
        "variables": spec_vars,
    }
    stem = f"ifsvsiekm_day3_{PERIOD_LABEL}_{REGION}"
    for suffix, scores, lim in [("", ["ETS", "PSS", "twMAE"], 30), ("_twMAE", ["twMAE"], 30), ("_ETS", ["ETS"], 10)]:
        write_yaml(COMBINE / f"{stem}{suffix}.yaml", {**base, "scores": scores, "color_limit": lim})
    for i, (lo, hi, reused) in enumerate(ranges):
        print(f"chunk{i}: {lo}..{hi}" + (f"  (linked: {reused[0]} chunk{reused[1]})" if reused else ""))


if __name__ == "__main__":
    main()

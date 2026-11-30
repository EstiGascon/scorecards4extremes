#!/usr/bin/env python
"""Generate deterministic configs: IFS-single operational (model 1) vs iekm
(DestinE 49r1 RD experiment, model 2), day 3 only, NH extratropics.

Verified (valid) dates span 2025-12-01 .. 2026-11-30, i.e. initialisations
2025-11-28 .. 2026-11-27 (00 UTC). Day 3 = steps 54-72 h at 6-hourly frequency.

Variables (one config each): mx2t > p99, tp24 > p99, mx10ff > p99 (coastal
stations kept), mn2t < p1 -- thresholds from the per-station local obs
climatology. Orography split flat | complex only (no hilly), seasons pooled.

Also writes the spec for scripts/plot_combined_variables.py, which draws the
single ETS / PSS / twMAE scorecard with all four variables.

Writes configs/deterministic/config_<tag>.yaml, chunk configs under
configs/_chunks/, and configs/_combine/ifsvsiekm_day3_DecNov2026_nhextrop.yaml.
Launch with scripts/launch_ifs_vs_iekm_day3.sh.
"""
import copy
import datetime as dt
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DET = REPO / "configs" / "deterministic"
CHUNKS = REPO / "configs" / "_chunks"
COMBINE = REPO / "configs" / "_combine"

PERIOD_LABEL = "DecNov2026"
START, END = dt.date(2025, 11, 28), dt.date(2026, 11, 27)
N_CHUNKS = 12
REGION, AREA = "nhextrop", "nh_extratropics"

MODEL1 = {"name": "ifs_oper", "class_": "od", "expver": "0001",
          "aux": {"lsm_path": "/ec/vol/destine/continuous_evaluation/lsm_tco1279.grib",
                  "orog_path": "/ec/vol/destine/continuous_evaluation/hres_orog.grib"}}
MODEL2 = {"name": "iekm", "class_": "rd", "expver": "iekm",
          "aux": {"lsm_path": "/ec/vol/destine/continuous_evaluation/lsm_tco2559.grib",
                  "orog_path": "/ec/vol/destine/continuous_evaluation/destine_orog.grib"}}
SDFOR = "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"

OROG_TYPES = ["flat", "complex"]
OROG_RANGES = {"flat": [0, 40], "complex": [120, 3000]}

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


def chunk_ranges():
    n_days = (END - START).days + 1
    edges = [START + dt.timedelta(days=round(i * n_days / N_CHUNKS)) for i in range(N_CHUNKS + 1)]
    return [(edges[i].isoformat(), (edges[i + 1] - dt.timedelta(days=1)).isoformat()) for i in range(N_CHUNKS)]


def tag(var):
    return f"{var}_method3_quaverextract_{VARS[var]['thr']}_ifsvsiekm_day3_{PERIOD_LABEL}_{REGION}"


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
# Day 3 only (steps 54-72 h, 6-hourly). Inits {start}..{end} -> valid dates
# 2025-12-01..2026-11-30. Seasons pooled; orography flat | complex (no hilly).
# Threshold: per-station {pct} from local obs climatology ({event}). Coastal stations {coastal}.
# Feeds the 4-variable ETS/PSS/twMAE scorecard (scripts/plot_combined_variables.py).
# Generated by scripts/make_ifs_vs_iekm_day3_DecNov2026.py -- edit that, not this file.
# ============================================================================

"""


def write_yaml(path, cfg, header=""):
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


def main():
    DET.mkdir(parents=True, exist_ok=True)
    COMBINE.mkdir(parents=True, exist_ok=True)
    ranges = chunk_ranges()
    spec_vars = []
    for var, v in VARS.items():
        cfg = base_config(var)
        name = f"config_{tag(var)}"
        hdr = HEADER.format(var=var, thr=v["thr"], start=START, end=END, pct=f"p{v['percentile']}",
                            event=v["event_type"], coastal="kept" if not v["remove_coastal"] else "removed")
        write_yaml(DET / f"{name}.yaml", cfg, hdr)

        cdir = CHUNKS / name
        cdir.mkdir(parents=True, exist_ok=True)
        for i, (lo, hi) in enumerate(ranges):
            ch = copy.deepcopy(cfg)
            ch["start_date"], ch["end_date"] = lo, hi
            ch["extraction_only"] = True
            ch["extract_points"]["output_path"] = f"./extracted_points/{tag(var)}_chunk{i}"
            write_yaml(cdir / f"{name}_chunk{i}.yaml", ch)
        spec_vars.append({"config": f"configs/deterministic/{name}.yaml", "label": v["label"]})
        print(name)

    spec = {
        "title": "iekm (DestinE 49r1) vs IFS oper — Day 3 — NH Extratropics — "
                 "valid Dec 2025 – Nov 2026",
        "forecast_day": 3,
        "scores": ["ETS", "PSS", "twMAE"],
        "color_limit": 30,
        "output_dir": f"results/ifsvsiekm_day3_{PERIOD_LABEL}_{REGION}_combined",
        "variables": spec_vars,
    }
    write_yaml(COMBINE / f"ifsvsiekm_day3_{PERIOD_LABEL}_{REGION}.yaml", spec)
    print("chunks:", ranges[0], "...", ranges[-1])


if __name__ == "__main__":
    main()

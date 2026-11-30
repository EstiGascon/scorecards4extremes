#!/usr/bin/env python
"""Generate deterministic scorecard configs: iekm (model 1) vs j5j2 (model 2),
both RD research experiments on the tco2559 grid, 2026-05-13 -> 2026-11-18.

Variables: mn2t (p1, below), mx2t (p99, above), mx10ff (p99, above),
tp24 (p99, above). 6-hourly lead times throughout (forecast_days 1-5 at
lead_time_frequency=6h), since both iekm and j5j2 only archive out to +120h
and the obs climatology used for thresholding is itself 6-hourly.

Regions: "europe" (standalone scorecard) and a combined "nh_extratropics +
tropics" pair (NH scored with flat/hilly/complex orography split, tropics
scored unsplit, then merged into one 4-column scorecard via
scripts/plot_combined_regions.py — tropics as the last column).

Writes configs/deterministic/config_<var>_method3_quaverextract_<thr>_iekmvsj5j2_MayNov2026_<region>.yaml,
chunk configs under configs/_chunks/, and prints the chunk+watcher submission lines.

Usage: python scripts/make_iekm_vs_j5j2_MayNov2026.py
"""
import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DET = REPO / "configs" / "deterministic"
CHUNKS = REPO / "configs" / "_chunks"

PERIOD_LABEL = "MayNov2026"
START, END = "2026-05-13", "2026-11-18"
N_CHUNKS = 3
# 3 roughly-equal chunks spanning 2026-05-13 .. 2026-11-18 (190 days)
CHUNK_RANGES = [
    ("2026-05-13", "2026-07-15"),
    ("2026-07-16", "2026-09-16"),
    ("2026-09-17", "2026-11-18"),
]

MODEL1 = {"name": "iekm", "class_": "rd", "expver": "iekm"}
MODEL2 = {"name": "j5j2", "class_": "rd", "expver": "j5j2"}
AUX_TCO2559 = {"lsm_path": "/ec/vol/destine/continuous_evaluation/lsm_tco2559.grib",
               "orog_path": "/ec/vol/destine/continuous_evaluation/destine_orog.grib"}
SDFOR = "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"

OROG_RANGES = {"flat": [0, 40], "hilly": [40, 120], "complex": [120, 3000]}

TEMP_SCORES = ["ETS", "PSS", "POD", "FAR", "twMAE", "twMAE_hit_mae",
               "twMAE_miss_severity", "twMAE_fa_severity", "twRMSE", "bias", "mae", "rmse"]
WIND_SCORES = ["ETS", "PSS", "SEDI", "EDI", "POD", "FAR", "twMAE", "twMAE_hit_mae",
               "twMAE_miss_severity", "twMAE_fa_severity", "twRMSE", "bias", "mae", "rmse"]
PRECIP_SCORES = ["ETS", "PSS", "POD", "FAR", "twMAE", "twRMSE", "bias", "mae", "rmse"]

VARS = {
    "mn2t": dict(thr="p1obsclim", percentile=1, event_type="below", clim_param="mn2t",
                 remove_coastal=True, lapse=True, factor1=1.0, factor2=1.0,
                 extra_filter={"min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
                 scores=TEMP_SCORES),
    "mx2t": dict(thr="p99obsclim", percentile=99, event_type="above", clim_param="mx2t",
                 remove_coastal=True, lapse=True, factor1=1.0, factor2=1.0,
                 extra_filter={"min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
                 scores=TEMP_SCORES),
    "mx10ff": dict(thr="p99obsclim", percentile=99, event_type="above", clim_param="mx10ff",
                   remove_coastal=False, lapse=False, factor1=1.0, factor2=1.0,
                   extra_filter={"min_valid_wind_speed": 0.0, "max_valid_wind_speed": 100.0},
                   scores=WIND_SCORES),
    "tp24": dict(thr="p99obsclim", percentile=99, event_type="above", clim_param="tp",
                 remove_coastal=True, lapse=False, factor1=1000.0, factor2=1000.0,
                 extra_filter={"min_valid_precipitation": 0.0, "max_valid_precipitation": 800.0},
                 scores=PRECIP_SCORES),
}

REGIONS = {
    "europe": dict(area="europe", orography_type=["flat", "hilly", "complex"]),
    "nhextrop": dict(area="nh_extratropics", orography_type=["flat", "hilly", "complex"]),
    "tropics": dict(area="tropics", orography_type=None),
}


def tag(var, region):
    return f"{var}_method3_quaverextract_{VARS[var]['thr']}_iekmvsj5j2_{PERIOD_LABEL}_{region}"


def base_config(var, region):
    v = VARS[var]
    r = REGIONS[region]
    flt = {"lead_times": None, "season": None,
           "orography_type": r["orography_type"], "orography_ranges": OROG_RANGES,
           "remove_coastal_stations": v["remove_coastal"], "coastal_lsm_threshold": 0.9,
           **v["extra_filter"]}
    if r["orography_type"] is None:
        flt.pop("orography_ranges")

    return {
        "variable": var, "start_date": START, "end_date": END,
        "mode": "deterministic", "backend": "quaver_extract",
        "forecast_days": [1, 2, 3, 4, 5], "lead_time_frequency": 6,
        "skip_extraction_if_exists": True, "skip_scoring_if_exists": True,
        "read_data": {
            "forecast_model1": {"name": MODEL1["name"], "source": "quaver",
                                 "unit_conversion_factor": v["factor1"],
                                 "quaver": {"class": MODEL1["class_"], "expver": MODEL1["expver"],
                                            "stream": "oper", "type": "fc"}},
            "forecast_model2": {"name": MODEL2["name"], "source": "quaver",
                                 "unit_conversion_factor": v["factor2"],
                                 "quaver": {"class": MODEL2["class_"], "expver": MODEL2["expver"],
                                            "stream": "oper", "type": "fc"}},
            "observation_source": "quaver", "quaver_obs": {"sources": ["synop", "hdobs"]}},
        "preprocess": {"wind_speed_from_components": False, "lapse_rate_correction": v["lapse"],
                       "lapse_rate": -0.0065,
                       "precipitation_accumulation_hours": 24 if var == "tp24" else None},
        "extract_points": {"output_path": f"./extracted_points/{tag(var, region)}",
                           "save_format": "pandas", "area": r["area"],
                           "interpolation_method": "nearest"},
        "auxiliary_fields": {"model1": dict(AUX_TCO2559), "model2": dict(AUX_TCO2559), "sdfor_path": SDFOR},
        "filter": flt,
        "threshold": {"method": "local_obs_climatology", "event_type": v["event_type"],
                      "local_obs_climatology": {"path": "./obs_clim_local", "parameter": v["clim_param"],
                                                "percentile": v["percentile"], "window_days": 1,
                                                "n_years": 20, "first_year": 2005, "last_year": 2024,
                                                "min_availability_pct": 65}},
        "scores": {"deterministic": v["scores"], "stratify_by": ["lead_time"]},
        "bootstrap": {"enabled": True, "n_samples": 200, "confidence_level": 0.95},
        "save": {"output_directory": f"./results/{tag(var, region)}",
                 "save_scores_csv": True, "save_forecast_obs_pairs": False},
        "plot": {"heatmap_style": "smooth", "enabled": True, "dpi": 300, "format": "png"},
    }


HEADER = """\
# ============================================================================
# DETERMINISTIC (quaver_extract) -- {var} {thr}, iekm vs j5j2, {region_label}
# Both models RD research experiments on tco2559 grid -- iekm (model1, reference)
# vs j5j2 (model2, evaluated). Period {start}..{end}, 6-hourly lead times
# (forecast_days 1-5 @ 6h -- both experiments archive only to +120h).
# Threshold: per-station {pct} from local obs climatology ({event}).
# {region_note}
# Generated by scripts/make_iekm_vs_j5j2_MayNov2026.py -- edit that, not this file.
# ============================================================================

"""

REGION_NOTES = {
    "europe": "Area: Europe, standalone scorecard, orography split (flat/hilly/complex).",
    "nhextrop": ("Area: NH extratropics, orography split (flat/hilly/complex). Combine with "
                 "the matching _tropics run via scripts/plot_combined_regions.py for the "
                 "4-column (NH flat|hilly|complex|Tropics) scorecard."),
    "tropics": ("Area: Tropics, NO orography split (one pooled column) -- feeds the last "
                "column of the combined NH+Tropics scorecard via scripts/plot_combined_regions.py."),
}


def write_yaml(path, cfg, header=""):
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))


def main():
    DET.mkdir(parents=True, exist_ok=True)
    commands = []
    for var in VARS:
        for region in REGIONS:
            cfg = base_config(var, region)
            name = f"config_{tag(var, region)}"
            hdr = HEADER.format(var=var, thr=VARS[var]["thr"], region_label=region,
                                start=START, end=END, pct=f"p{VARS[var]['percentile']}",
                                event=VARS[var]["event_type"], region_note=REGION_NOTES[region])
            write_yaml(DET / f"{name}.yaml", cfg, hdr)

            # extraction chunks (extraction_only=true, same model identities, split dates)
            cdir = CHUNKS / name
            cdir.mkdir(parents=True, exist_ok=True)
            for i, (lo, hi) in enumerate(CHUNK_RANGES):
                ch = copy.deepcopy(cfg)
                ch["start_date"], ch["end_date"] = lo, hi
                ch["extraction_only"] = True
                ch["extract_points"]["output_path"] = f"./extracted_points/{tag(var, region)}_chunk{i}"
                write_yaml(cdir / f"{name}_chunk{i}.yaml", ch)

            commands.append(name)

    for name in commands:
        print(name)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Generate NH-extratropics, days-1/3/5/7/10 deterministic tp24/10ff/2t
extraction configs needed for Q-Q plots of AIFS v3 (jcfi) vs AIFS v2 control
(aifs_single_v2, same mixed j0b1/AIFS-op identity as the mx2t/mn2t configs)
and vs IFS operational.

tp24 vs control already exists (config_tp24_method3_quaverextract_p99obsclim_
aifsv2vsjcfi_FebOct2026_nhextrop.yaml, forecast_days 1-10) and is reused as-is
for QQ (--day subsets it at plot time); this script only creates the 5 missing
configs:
    10ff vs control, 2t vs control
    tp24 vs ifs, 10ff vs ifs, 2t vs ifs

Usage: python scripts/make_jcfi_qq_base_configs.py
"""
import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DET = REPO / "configs" / "deterministic"
CHUNKS = REPO / "configs" / "_chunks"

PERIOD = "FebOct2026"
REGION = "nhextrop"
START, END = "2026-02-01", "2026-10-31"
FORECAST_DAYS = [1, 3, 5, 7, 10]

CHUNK_RANGES = [
    ("2026-02-01", "2026-03-22"),
    ("2026-03-23", "2026-05-12"),
    ("2026-05-13", "2026-07-07"),
    ("2026-07-08", "2026-08-31"),
    ("2026-09-01", "2026-10-31"),
]
AIFS_SWITCH_CHUNK = 2  # chunks 0-1 use j0b1, chunks 2-4 use operational AIFS

MODEL2 = {"name": "jcfi", "class": "rd", "expver": "jcfi", "stream": "oper", "type": "fc"}

AUX = {
    "rd_ai": {"lsm_path": "/ec/vol/destine/continuous_evaluation/aifs_lsm.grib",
              "orog_path": "/ec/vol/destine/continuous_evaluation/aifs_orog.grib"},
    "ifs": {"lsm_path": "/ec/vol/destine/continuous_evaluation/lsm_tco1279.grib",
            "orog_path": "/ec/vol/destine/continuous_evaluation/hres_orog.grib"},
}

# var: threshold param name, tp factor (model2/jcfi and j0b1 chunks are in m -> 1000;
# AIFS-op chunks (tp228228) already kg/m2 -> 1.0), lapse, accum
VARS = {
    "tp24": dict(pct=99, event="above", factor_jcfi=1000.0, factor_ifs=1000.0,
                 factor_aifs_j0b1=1000.0, factor_aifs_op=1.0,
                 lapse=False, accum=24, lead_freq=24, coastal=True,
                 valid={"max_valid_precipitation": 800.0}),
    "10ff": dict(pct=99, event="above", factor_jcfi=1.0, factor_ifs=1.0,
                 factor_aifs_j0b1=1.0, factor_aifs_op=1.0,
                 lapse=False, accum=None, lead_freq=24, coastal=False,
                 valid={"min_valid_wind_speed": 0.0, "max_valid_wind_speed": 100.0}),
    "2t": dict(pct=99, event="above", factor_jcfi=1.0, factor_ifs=1.0,
               factor_aifs_j0b1=1.0, factor_aifs_op=1.0,
               lapse=True, accum=None, lead_freq=24, coastal=True,
               valid={"min_valid_temperature": -60.0, "max_valid_temperature": 60.0}),
}

SCORES = ["ETS", "PSS", "SEDI", "EDI", "POD", "FAR", "twMAE", "twMAE_hit_mae",
          "twMAE_miss_severity", "twMAE_fa_severity", "twRMSE", "bias", "mae", "rmse"]

# (var, ref_tag): skip -- already exists
SKIP = {("tp24", "aifsv2")}


def tag(var, ref_tag):
    return f"{var}_method3_quaverextract_p99obsclim_{ref_tag}vsjcfi_{PERIOD}_{REGION}"


def model1_identity(var, ref_tag, chunk_idx=None):
    v = VARS[var]
    if ref_tag == "ifs":
        return {"name": "ifs_oper", "class": "od", "expver": "0001", "stream": "oper", "type": "fc",
                "factor": v["factor_ifs"]}
    if chunk_idx is not None and chunk_idx >= AIFS_SWITCH_CHUNK:
        return {"name": "aifs_single_v2", "class": "ai", "expver": "0001", "stream": "oper", "type": "fc",
                "factor": v["factor_aifs_op"]}
    return {"name": "aifs_single_v2", "class": "rd", "expver": "j0b1", "stream": "oper", "type": "fc",
            "factor": v["factor_aifs_j0b1"]}


def rd_block(b):
    return {"name": b["name"], "source": "quaver", "unit_conversion_factor": b["factor"],
            "quaver": {"class": b["class"], "expver": b["expver"], "stream": b["stream"], "type": b["type"]}}


def base_config(var, ref_tag):
    v = VARS[var]
    m1 = model1_identity(var, ref_tag)  # base config documents the FMA/j0b1 identity (not used for extraction)
    m2 = dict(MODEL2, factor=v["factor_jcfi"])
    aux1 = AUX["ifs"] if ref_tag == "ifs" else AUX["rd_ai"]
    return {
        "variable": var, "start_date": START, "end_date": END,
        "mode": "deterministic", "backend": "quaver_extract",
        "forecast_days": FORECAST_DAYS, "lead_time_frequency": v["lead_freq"],
        "skip_extraction_if_exists": True, "skip_scoring_if_exists": True,
        "read_data": {
            "forecast_model1": rd_block(m1),
            "forecast_model2": rd_block(m2),
            "observation_source": "quaver", "quaver_obs": {"sources": ["synop", "hdobs"]}},
        "preprocess": {"wind_speed_from_components": False, "lapse_rate_correction": v["lapse"],
                       "lapse_rate": -0.0065, "precipitation_accumulation_hours": v["accum"]},
        "extract_points": {"output_path": f"./extracted_points/{tag(var, ref_tag)}",
                           "save_format": "pandas", "area": "nh_extratropics", "interpolation_method": "nearest"},
        "auxiliary_fields": {"model1": aux1, "model2": AUX["rd_ai"],
                             "sdfor_path": "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"},
        "filter": {"lead_times": None, "season": None,
                  "orography_type": ["flat", "hilly", "complex"],
                  "orography_ranges": {"flat": [0, 40], "hilly": [40, 120], "complex": [120, 3000]},
                  "remove_coastal_stations": v["coastal"], "coastal_lsm_threshold": 0.9, **v["valid"]},
        "threshold": {"method": "local_obs_climatology", "event_type": v["event"],
                      "local_obs_climatology": {"path": "./obs_clim_local", "parameter": var,
                                                "percentile": v["pct"], "window_days": 1, "n_years": 20,
                                                "first_year": 2005, "last_year": 2024,
                                                "min_availability_pct": 65}},
        "scores": {"deterministic": SCORES, "stratify_by": ["lead_time"]},
        "bootstrap": {"enabled": True, "n_samples": 200, "confidence_level": 0.95},
        "save": {"output_directory": f"./results/{tag(var, ref_tag)}",
                 "save_scores_csv": True, "save_forecast_obs_pairs": False},
        "plot": {"heatmap_style": "smooth", "color_limits": {"ETS": 30, "PSS": 30, "twMAE": 30},
                 "enabled": True, "dpi": 300, "format": "png"},
    }


HEADER = """\
# ============================================================================
# DETERMINISTIC -- METHOD 3 (quaver_extract) -- {var} extraction for Q-Q plots
# {ref_desc} vs RD experiment jcfi (AIFS v3), {start} -> {end}, NH extratropics
# ============================================================================
# Built only to support diagnostics/qq/plot_qq.py (--day 1 3 5 7 10, one QQ
# plot per variable per lead day). forecast_days restricted to {days}.
# model2 "jcfi": rd/oper/fc (FDB only; 2026-05-12 missing, skipped by extractor).
# {model1_note}
# Generated by scripts/make_jcfi_qq_base_configs.py -- edit that, not this file.
# ============================================================================

"""


def write_yaml(path, cfg, header=""):
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))


def main():
    DET.mkdir(parents=True, exist_ok=True)
    written = []
    for ref_tag, ref_desc, model1_note in (
        ("aifsv2", "AIFS v2 control (aifs_single_v2)",
         "model1 \"aifs_single_v2\": j0b1 (rd) 2026-02-01->05-12, then operational AIFS (ai/0001) 2026-05-13->10-31 -- 5 chunks, switch at chunk 2."),
        ("ifs", "IFS operational",
         "model1 = IFS operational (od/oper/fc expver 0001), constant across the whole period -- 5 chunks for parallelism only."),
    ):
        for var in VARS:
            if (var, ref_tag) in SKIP:
                continue
            name = f"config_{tag(var, ref_tag)}"
            cfg = base_config(var, ref_tag)
            hdr = HEADER.format(var=var, ref_desc=ref_desc, start=START, end=END,
                                days=FORECAST_DAYS, model1_note=model1_note)
            write_yaml(DET / f"{name}.yaml", cfg, hdr)

            cdir = CHUNKS / name
            cdir.mkdir(parents=True, exist_ok=True)
            for i, (lo, hi) in enumerate(CHUNK_RANGES):
                ch = copy.deepcopy(cfg)
                ch["start_date"], ch["end_date"] = lo, hi
                ch["extraction_only"] = True
                m1 = model1_identity(var, ref_tag, chunk_idx=i)
                ch["read_data"]["forecast_model1"] = rd_block(m1)
                ch["auxiliary_fields"]["model1"] = AUX["ifs"] if ref_tag == "ifs" else AUX["rd_ai"]
                ch["extract_points"]["output_path"] = f"./extracted_points/{tag(var, ref_tag)}_chunk{i}"
                write_yaml(cdir / f"{name}_chunk{i}.yaml", ch)

            written.append(name)

    for name in written:
        print(name)


if __name__ == "__main__":
    main()

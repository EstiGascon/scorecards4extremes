#!/usr/bin/env python
"""Generate Europe-area, days-1/3/5/7/10 deterministic mx2t/mn2t configs for
the AIFS v3 vs jcfi comparison, twins of the already-run NH-extratropics
configs (configs/deterministic/config_{mx2t,mn2t}_method3_quaverextract_
{p99obsclim,p1obsclim}_aifsv2vsjcfi_FebOct2026_nhextrop.yaml), plus an
IFS-operational-as-model1 variant.

Produces 4 base configs x 5 date chunks each:
    aifsv2vsjcfi_FebOct2026_europe   (model1 = aifs_single_v2: j0b1 -> AIFS-op switch on 2026-05-13, as in the original)
    ifsvsjcfi_FebOct2026_europe      (model1 = IFS operational, od/oper/fc expver 0001, constant)
model2 (jcfi, rd/oper/fc) and all filter/threshold/score settings are
unchanged from the original nhextrop configs except area: europe and
forecast_days: [1, 3, 5, 7, 10].

Usage: python scripts/make_jcfi_europe_configs.py
"""
import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DET = REPO / "configs" / "deterministic"
CHUNKS = REPO / "configs" / "_chunks"

PERIOD = "FebOct2026"
REGION = "europe"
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

VARS = {
    "mx2t": dict(thr="p99obsclim", pct=99, event="above"),
    "mn2t": dict(thr="p1obsclim", pct=1, event="below"),
}

SCORES = ["ETS", "PSS", "SEDI", "EDI", "POD", "FAR", "twMAE", "twMAE_hit_mae",
          "twMAE_miss_severity", "twMAE_fa_severity", "twRMSE", "bias", "mae", "rmse"]


def tag(var, ref_tag):
    return f"{var}_method3_quaverextract_{VARS[var]['thr']}_{ref_tag}vsjcfi_{PERIOD}_{REGION}"


def model1_block(ref_tag, chunk_idx=None):
    if ref_tag == "ifs":
        return {"name": "ifs_oper", "class": "od", "expver": "0001", "stream": "oper", "type": "fc"}
    # aifsv2: archive switches with chunk index when chunking; base config documents j0b1
    if chunk_idx is not None and chunk_idx >= AIFS_SWITCH_CHUNK:
        return {"name": "aifs_single_v2", "class": "ai", "expver": "0001", "stream": "oper", "type": "fc"}
    return {"name": "aifs_single_v2", "class": "rd", "expver": "j0b1", "stream": "oper", "type": "fc"}


def rd_block(b):
    return {"name": b["name"], "source": "quaver", "unit_conversion_factor": 1.0,
            "quaver": {"class": b["class"], "expver": b["expver"], "stream": b["stream"], "type": b["type"]}}


def base_config(var, ref_tag):
    v = VARS[var]
    m1 = model1_block(ref_tag)
    aux1 = AUX["ifs"] if ref_tag == "ifs" else AUX["rd_ai"]
    return {
        "variable": var, "start_date": START, "end_date": END,
        "mode": "deterministic", "backend": "quaver_extract",
        "forecast_days": FORECAST_DAYS, "lead_time_frequency": 6,
        "skip_extraction_if_exists": True, "skip_scoring_if_exists": True,
        "read_data": {
            "forecast_model1": rd_block(m1),
            "forecast_model2": rd_block(MODEL2),
            "observation_source": "quaver", "quaver_obs": {"sources": ["synop", "hdobs"]}},
        "preprocess": {"wind_speed_from_components": False, "lapse_rate_correction": True,
                       "lapse_rate": -0.0065, "precipitation_accumulation_hours": None},
        "extract_points": {"output_path": f"./extracted_points/{tag(var, ref_tag)}",
                           "save_format": "pandas", "area": REGION, "interpolation_method": "nearest"},
        "auxiliary_fields": {"model1": aux1, "model2": AUX["rd_ai"],
                             "sdfor_path": "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"},
        "filter": {"lead_times": None, "season": None,
                  "orography_type": ["flat", "hilly", "complex"],
                  "orography_ranges": {"flat": [0, 40], "hilly": [40, 120], "complex": [120, 3000]},
                  "remove_coastal_stations": True, "coastal_lsm_threshold": 0.9,
                  "min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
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


HEADER_AIFS = """\
# ============================================================================
# DETERMINISTIC -- METHOD 3 (quaver_extract) -- {var} per-station {tail} (obs climatology)
# AIFS (reference) vs RD experiment jcfi, {start} -> {end}, EUROPE, days {days}
# ============================================================================
# Twin of configs/deterministic/config_{var}_method3_quaverextract_{thr}_aifsv2vsjcfi_{period}_nhextrop.yaml
# (already run), with area: europe and forecast_days restricted to {days}.
# model1 "aifs_single_v2": j0b1 (rd) 2026-02-01->05-12, then operational AIFS
# (ai/0001) 2026-05-13->10-31 -- 5 chunks, switch at chunk {switch}.
# model2 "jcfi": rd/oper/fc (FDB only; 2026-05-12 missing, skipped by extractor).
# Generated by scripts/make_jcfi_europe_configs.py -- edit that, not this file.
# ============================================================================

"""

HEADER_IFS = """\
# ============================================================================
# DETERMINISTIC -- METHOD 3 (quaver_extract) -- {var} per-station {tail} (obs climatology)
# IFS operational (reference) vs RD experiment jcfi, {start} -> {end}, EUROPE, days {days}
# ============================================================================
# Adapted from config_{var}_method3_quaverextract_{thr}_aifsv2vsjcfi_{period}_nhextrop.yaml:
# model1 changed to IFS operational (od/oper/fc expver 0001, constant across
# the whole period -- no archive switch needed). model2 "jcfi" unchanged
# (rd/oper/fc, FDB only; 2026-05-12 missing, skipped by extractor).
# area: europe, forecast_days restricted to {days}. Run as 5 date chunks
# (same split as the AIFS-reference config, for parallelism only).
# Generated by scripts/make_jcfi_europe_configs.py -- edit that, not this file.
# ============================================================================

"""


def write_yaml(path, cfg, header=""):
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))


def main():
    DET.mkdir(parents=True, exist_ok=True)
    commands = []
    for ref_tag, header_tpl in (("aifsv2", HEADER_AIFS), ("ifs", HEADER_IFS)):
        for var, v in VARS.items():
            name = f"config_{tag(var, ref_tag)}"
            cfg = base_config(var, ref_tag)
            hdr = header_tpl.format(var=var, tail=("p99" if var == "mx2t" else "p1"),
                                    start=START, end=END, days=FORECAST_DAYS,
                                    thr=v["thr"], period=PERIOD, switch=AIFS_SWITCH_CHUNK)
            write_yaml(DET / f"{name}.yaml", cfg, hdr)

            cdir = CHUNKS / name
            cdir.mkdir(parents=True, exist_ok=True)
            for i, (lo, hi) in enumerate(CHUNK_RANGES):
                ch = copy.deepcopy(cfg)
                ch["start_date"], ch["end_date"] = lo, hi
                ch["extraction_only"] = True
                m1 = model1_block(ref_tag, chunk_idx=i)
                ch["read_data"]["forecast_model1"] = rd_block(m1)
                ch["auxiliary_fields"]["model1"] = AUX["ifs"] if ref_tag == "ifs" else AUX["rd_ai"]
                ch["extract_points"]["output_path"] = f"./extracted_points/{tag(var, ref_tag)}_chunk{i}"
                write_yaml(cdir / f"{name}_chunk{i}.yaml", ch)

            commands.append(name)

    for name in commands:
        print(name)


if __name__ == "__main__":
    main()

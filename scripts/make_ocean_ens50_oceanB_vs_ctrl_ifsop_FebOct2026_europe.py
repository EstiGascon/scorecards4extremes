#!/usr/bin/env python
"""Generate mx2t/mn2t 50-member ensemble scorecard configs for Ocean B,
pooling all 3 x 2026 periods (FMA + MJJA + SON), Europe only, orography
split (flat/hilly/complex), scored at days 1/3/5/7/10 only.

model 2 (OceanB, rd/enfo/pf, 50 members): FMA jcoy | MJJA jcmk | SON jcxw
model 1, two variants:
    ctrl  (AIFS-v3 reference): FMA jcq8 (rd) | MJJA jcq9 (rd) | SON AIFS-op (ai/0001)
    ifsop (IFS operational, od/enfo/pf, 50 members): constant across all 3 periods

Extraction: full 6-hourly steps 6..240 (needed to compute correct daily
mx2t/mn2t), one extraction per variable group (mx2t extraction reused for
mn2t via symlinked day files, as in make_ocean_ens50_oceanBvsGT_configs.py),
3 date chunks per model1 variant (FMA/MJJA/SON, since model1 identity -- and
for ctrl even model1 class -- changes per chunk). Scoring restricted to lead
days 1/3/5/7/10 via filter.lead_times = [24, 72, 120, 168, 240].

Writes configs/ensemble/config_<var>_ens50_quaver_<thr>_oceanBvs<ref>_FebOct2026_europe.yaml,
chunk configs under configs/_chunks/, and prints the watcher submission lines.
Usage: python scripts/make_ocean_ens50_oceanB_vs_ctrl_ifsop_FebOct2026_europe.py
"""
import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
ENS = REPO / "configs" / "ensemble"
CHUNKS = REPO / "configs" / "_chunks"

N_MEMBERS = 50
ENS_TAG = f"ens{N_MEMBERS}"
PERIOD_LABEL = "FebOct2026"
REGION = "europe"

MODEL2 = {"FMA": ("rd", "jcoy"), "MJJA": ("rd", "jcmk"), "SON": ("rd", "jcxw")}

REF_VARIANTS = {
    "ctrl": {"FMA": ("rd", "jcq8"), "MJJA": ("rd", "jcq9"), "SON": ("ai", "0001")},
    "ifsop": {"FMA": ("od", "0001"), "MJJA": ("od", "0001"), "SON": ("od", "0001")},
}

CHUNK_RANGES = [
    ("FMA", "2026-02-02", "2026-04-28"),
    ("MJJA", "2026-05-13", "2026-08-23"),
    ("SON", "2026-09-01", "2026-10-28"),
]
START, END = "2026-02-02", "2026-10-28"

STEPS_6H = list(range(6, 241, 6))
LEAD_DAYS_H = [24, 72, 120, 168, 240]  # days 1, 3, 5, 7, 10
ORO_RANGES = {"flat": [0, 40], "hilly": [40, 120], "complex": [120, 3000]}
UPPER_QS = ["tw_quantile_score_q099", "tw_quantile_score_q0995", "tw_quantile_score_q0999"]
LOWER_QS = ["tw_quantile_score_q001", "tw_quantile_score_q0005", "tw_quantile_score_q0001"]

AUX = {
    "rd": {"lsm_path": "/ec/vol/destine/continuous_evaluation/aifs_lsm.grib",
           "orog_path": "/ec/vol/destine/continuous_evaluation/aifs_orog.grib"},
    "ai": {"lsm_path": "/ec/vol/destine/continuous_evaluation/aifs_lsm.grib",
           "orog_path": "/ec/vol/destine/continuous_evaluation/aifs_orog.grib"},
    "od": {"lsm_path": "/ec/vol/destine/continuous_evaluation/lsm_tco1279.grib",
           "orog_path": "/ec/vol/destine/continuous_evaluation/orog_tco1279.grib"},
}


def scores(tail_qs):
    return ["twCRPS", "fCRPS", "CRPSS", "Brier", "BSS", "reliability",
            "tw_quantile_score", *tail_qs, "extreme_spread_skill_ratio"]


VARS = {
    "mx2t": dict(thr="p99obsclim", factor=1.0, lapse=True,
                 valid={"min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
                 clim=("mx2t", 99, "above"), scores=scores(UPPER_QS)),
    "mn2t": dict(thr="p1obsclim", factor=1.0, lapse=True,
                 valid={"min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
                 clim=("mn2t", 1, "below"), scores=scores(LOWER_QS)),
}
EXTRACTION_GROUPS = {"mx2t": ["mx2t", "mn2t"]}  # first = extracting var, 2t-derived


def model_block(name, cls, expver, factor):
    return {"name": name, "source": "quaver", "unit_conversion_factor": factor,
            "quaver": {"class": cls, "expver": expver, "stream": "enfo", "type": "pf",
                       "number": f"1/to/{N_MEMBERS}"}}


def tag(var, ref):
    return f"{var}_{ENS_TAG}_quaver_{VARS[var]['thr']}_oceanBvs{ref}_{PERIOD_LABEL}_{REGION}"


def base_config(var, ref, extract_dir):
    v = VARS[var]
    pname, pct, event = v["clim"]
    m1_cls, m1_exp = REF_VARIANTS[ref]["FMA"]
    m2_cls, m2_exp = MODEL2["FMA"]
    flt = {"lead_times": LEAD_DAYS_H, "season": None,
           "orography_type": ["flat", "hilly", "complex"], "orography_ranges": ORO_RANGES,
           "remove_coastal_stations": True, "coastal_lsm_threshold": 0.9, **v["valid"]}
    return {
        "variable": var, "start_date": START, "end_date": END,
        "mode": "ensemble", "backend": "quaver_extract", "steps": STEPS_6H,
        "skip_extraction_if_exists": True, "skip_scoring_if_exists": False,
        "ensemble": {"n_members": N_MEMBERS, "include_control": False},
        "read_data": {
            # identities of the FMA archives; MJJA/SON set per chunk below
            "forecast_model1": model_block(ref, m1_cls, m1_exp, v["factor"]),
            "forecast_model2": model_block("oceanB", m2_cls, m2_exp, v["factor"]),
            "observation_source": "quaver", "quaver_obs": {"sources": ["synop", "hdobs"]}},
        "preprocess": {"wind_speed_from_components": False, "lapse_rate_correction": v["lapse"],
                       "lapse_rate": -0.0065, "precipitation_accumulation_hours": None},
        "extract_points": {"output_path": f"./extracted_points/{extract_dir}", "save_format": "pandas",
                           "area": "europe", "interpolation_method": "nearest"},
        "auxiliary_fields": {"model1": AUX[m1_cls], "model2": AUX[m2_cls],
                             "sdfor_path": "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"},
        "filter": flt,
        "threshold": {"method": "local_obs_climatology", "event_type": event,
                      "local_obs_climatology": {"path": "./obs_clim_local", "parameter": pname,
                                                "percentile": pct, "window_days": 1, "n_years": 20,
                                                "first_year": 2005, "last_year": 2024,
                                                "min_availability_pct": 65}},
        "scores": {"ensemble": v["scores"], "stratify_by": ["lead_time"]},
        "bootstrap": {"enabled": True, "n_samples": 200, "confidence_level": 0.95},
        "save": {"output_directory": f"./results/{tag(var, ref)}",
                 "save_scores_csv": True, "save_forecast_obs_pairs": False},
        "plot": {"heatmap_style": "smooth", "enabled": True, "dpi": 300, "format": "png"},
    }


HEADER = """\
# ============================================================================
# ENSEMBLE (quaver_extract) -- {var} {thr}, oceanB vs {ref}, Europe, flat/hilly/complex
# {n} perturbed members (no control member), init 00 UTC, FMA+MJJA+SON 2026 pooled
# Scored at lead days 1,3,5,7,10 only (filter.lead_times={lead_h}); extraction
# is full 6-hourly (needed to form the daily mx2t/mn2t correctly).
# ============================================================================
#   model 1 "{ref}": FMA {ref_fma} | MJJA {ref_mjja} | SON {ref_son}
#   model 2 "oceanB": rd/enfo/pf  FMA jcoy | MJJA jcmk | SON jcxw
#   Dates: 2026-02-02..04-28, 2026-05-13..08-23, 2026-09-01..10-28.
#   Extraction shared with {other_var} (identical 6-hourly 2t; only daily
#   min/max differs at scoring time) via symlinked day files, 3 chunks under
#   configs/_chunks/{chunk_owner}/.
#   Generated by scripts/make_ocean_ens50_oceanB_vs_ctrl_ifsop_FebOct2026_europe.py
#   -- edit that, not this file.
# ============================================================================

"""


def write_yaml(path, cfg, header=""):
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))


def main():
    ENS.mkdir(parents=True, exist_ok=True)
    commands = []
    for ref in REF_VARIANTS:
        for ex_var, members in EXTRACTION_GROUPS.items():
            extract_dir = f"{ex_var}_{ENS_TAG}_quaver_oceanBvs{ref}_{PERIOD_LABEL}_{REGION}"
            owner = f"config_{tag(ex_var, ref)}"  # watcher base config
            written = {}
            for var in members:
                var_dir = extract_dir if var == ex_var else extract_dir.replace(ex_var, var, 1)
                cfg = base_config(var, ref, var_dir)
                name = f"config_{tag(var, ref)}"
                other_var = [m for m in members if m != var]
                hdr = HEADER.format(var=var, thr=VARS[var]["thr"], ref=ref, n=N_MEMBERS,
                                    lead_h=LEAD_DAYS_H,
                                    other_var=(other_var[0] if other_var else "itself"),
                                    ref_fma="/".join(REF_VARIANTS[ref]["FMA"]),
                                    ref_mjja="/".join(REF_VARIANTS[ref]["MJJA"]),
                                    ref_son="/".join(REF_VARIANTS[ref]["SON"]),
                                    chunk_owner=owner)
                write_yaml(ENS / f"{name}.yaml", cfg, hdr)
                written[var] = name

                if var != ex_var:  # symlink day files of the shared 2t extraction
                    d = REPO / "extracted_points" / var_dir
                    d.mkdir(parents=True, exist_ok=True)
                    for day in range(1, 11):
                        link = d / f"{var}_{ref}_vs_oceanB_ens_day{day}.parquet"
                        target = (Path("..") / extract_dir
                                  / f"{ex_var}_{ref}_vs_oceanB_ens_day{day}.parquet")
                        if not link.is_symlink():
                            link.symlink_to(target)

            # extraction chunks, owned by the config of the extracting variable
            base = base_config(ex_var, ref, extract_dir)
            cdir = CHUNKS / owner
            cdir.mkdir(parents=True, exist_ok=True)
            for i, (period, lo, hi) in enumerate(CHUNK_RANGES):
                ch = copy.deepcopy(base)
                ch["start_date"], ch["end_date"] = lo, hi
                ch["extraction_only"] = True
                m1_cls, m1_exp = REF_VARIANTS[ref][period]
                m2_cls, m2_exp = MODEL2[period]
                ch["read_data"]["forecast_model1"]["quaver"]["class"] = m1_cls
                ch["read_data"]["forecast_model1"]["quaver"]["expver"] = m1_exp
                ch["read_data"]["forecast_model2"]["quaver"]["class"] = m2_cls
                ch["read_data"]["forecast_model2"]["quaver"]["expver"] = m2_exp
                ch["auxiliary_fields"]["model1"] = AUX[m1_cls]
                ch["auxiliary_fields"]["model2"] = AUX[m2_cls]
                ch["extract_points"]["output_path"] = f"./extracted_points/{extract_dir}_chunk{i}"
                write_yaml(cdir / f"{owner}_chunk{i}.yaml", ch)

            extras = [f"configs/ensemble/{written[v]}.yaml" for v in members if v != ex_var]
            commands.append((owner, extras))

    for owner, extras in commands:
        print(owner, "|", " ".join(extras))


if __name__ == "__main__":
    main()

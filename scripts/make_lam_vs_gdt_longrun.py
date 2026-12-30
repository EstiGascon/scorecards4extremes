#!/usr/bin/env python
"""Generate deterministic configs: DEODE long-run LAMs (model 2) vs Global DT iekm
(model 1, reference), from harp SQLite tables (source: harp_sqlite).

July 2025 or November 2024 (--month), forecast days 1-2 (runs to 48 h). WOW stations are excluded.
Variables (--variable) and thresholds (--thresholds):
  mx2t   : daily maximum 2t.         p99 (per-station monthly p99 of the local obs
           climatology), fixed30 (30 degC)
  mn2t   : daily minimum 2t.         p1 (climatology, cold), fixed20 (>= 20 degC, warm nights),
           fixedm5 (< -5 degC, cold nights)
  mx10ff : daily maximum 10 m wind.  p99, fixed12 (12 m/s). Coastal stations are kept, as
           in the other mx10ff configs.
  tp24   : 24 h precipitation, 00-00 UTC. p99, fixed30 (30 mm)
fixed30 (mx2t) and fixed20 are made for July only and fixedm5 for November only: the other
month has almost no events.
A fixed threshold also uses the stations without climatology. Configs of one variable,
model and sampling share the extraction, so do not run them at the same time the first time.
Sampling (--sampling) of the daily maximum or minimum, for both models and the observations:
  6h : steps 6, 12, 18, 24 (default; consistent with the climatology and other scorecards)
  1h : all 24 hourly values, only for station days with all 24 present. Not available
       with p99 or p1, because the climatology is made from 6-hourly observations.
  Not used for tp24.
2t lapse-rate correction: Global DT from destine_orog.grib, LAM from the station
heights made by scripts/make_lam_station_heights.py.

Usage: python scripts/make_lam_vs_gdt_longrun.py [--month 202507|202411] [--variable mx2t|mn2t|mx10ff|tp24] [--models HAR_v5 ARO_v5 ALA_v5]
           [--thresholds ...] [--sampling 6h|1h]
Writes configs/deterministic/config_<variable>_[hourly_]<threshold>_<model>_vs_gdt_<month>_longrun.yaml
Run:   sbatch scripts/submit_job.sh <config>, job ids in configs/_lamvsgdt_longrun_launch_jobids.txt
"""
import argparse
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
HARP = "/ec/res4/hpcperm/esp9157/DE_Verification/deode_harp_output/LongRun/202603_v5/MERGED/{yyyymm}/FCTABLE"
REF = "/ec/res4/scratch/snh02/DE_Verification/REF_FCTABLES"
OBS = "/ec/res4/hpcperm/snh02/DE_Verification/merged_obstables_allsources"
AUX = "/ec/vol/destine/continuous_evaluation"
WORK = "/ec/vol/destine2/scorecards4extremes"


def clim(parameter, percentile, event="above"):
    return {"method": "local_obs_climatology", "event_type": event, "local_obs_climatology": {
        "path": "./obs_clim_local", "parameter": parameter, "percentile": percentile, "window_days": 1,
        "n_years": 20, "first_year": 2005, "last_year": 2024, "min_availability_pct": 65}}


def fixed(value, event="above"):
    return {"method": "fixed", "event_type": event, "fixed": {"value": value}}


THRESHOLDS = {
    "mx2t": {"p99": ("p99obsclim", clim("mx2t", 99)), "fixed30": ("fixed30", fixed(30.0))},
    "mn2t": {"p1": ("p1obsclim", clim("mn2t", 1, "below")), "fixed20": ("fixed20", fixed(20.0)),
             "fixedm5": ("fixedm5", fixed(-5.0, "below"))},
    "mx10ff": {"p99": ("p99obsclim", clim("mx10ff", 99)), "fixed12": ("fixed12", fixed(12.0))},
    "tp24": {"p99": ("p99obsclim", clim("tp", 99)), "fixed30": ("fixed30", fixed(30.0))},
}
MONTHS = {"202507": ("2025-07-01", "2025-07-31", "July 2025"), "202411": ("2024-11-01", "2024-11-30", "November 2024")}
# Thresholds with almost no events in the month
SKIP = {"202507": {("mn2t", "fixedm5")}, "202411": {("mx2t", "fixed30"), ("mn2t", "fixed20")}}
QC = {
    "2t": {"min_valid_temperature": -60.0, "max_valid_temperature": 60.0},
    "10ff": {"min_valid_wind_speed": 0.0, "max_valid_wind_speed": 100.0},
    "tp24": {"min_valid_precipitation": 0.0, "max_valid_precipitation": 800.0},
}


def config(variable, model, thr, hourly=False, month="202507"):
    start, end, _ = MONTHS[month]
    label, threshold = THRESHOLDS[variable][thr]
    phys = {"mx2t": "2t", "mn2t": "2t", "mx10ff": "10ff"}.get(variable, variable)
    if hourly:
        if variable == "tp24":
            raise ValueError("--sampling 1h does not apply to tp24")
        if threshold["method"] != "fixed":
            raise ValueError(f"{thr} needs 6h sampling: the climatology is made from 6-hourly observations")
        label = f"hourly_{label}"
    tag = f"{variable}_{label}_{model}_vs_gdt_{month}_longrun"
    # shared by all thresholds
    extraction = f"{variable}{'_hourly' if hourly else ''}_{model}_vs_gdt_{month}_longrun"
    if variable == "mx2t" and not hourly:
        extraction = f"mx2t_p99obsclim_{model}_vs_gdt_{month}_longrun"
    return tag, {
        "variable": variable,
        "start_date": start,
        "end_date": end,
        "mode": "deterministic",
        "forecast_days": [1, 2],
        "lead_time_frequency": 24 if variable == "tp24" else 1 if hourly else 6,
        "skip_extraction_if_exists": True,
        "skip_scoring_if_exists": False,
        "read_data": {
            "forecast_model1": {"name": "GDT_iekm", "source": "harp_sqlite", "harp_sqlite": {"path": REF}},
            "forecast_model2": {"name": model, "source": "harp_sqlite", "harp_sqlite": {"path": HARP}},
            "observation_source": "harp_sqlite",
            "harp_sqlite": {"obs_path": OBS, "exclude_wow": True, "max_station_distance_km": 2,
                            **({"require_complete_days": True} if hourly else {})},
        },
        "preprocess": {"wind_speed_from_components": False, "lapse_rate_correction": phys == "2t",
                       "lapse_rate": -0.0065, "precipitation_accumulation_hours": 24 if variable == "tp24" else None},
        "extract_points": {"output_path": f"{WORK}/extracted_lam/{extraction}", "save_format": "pandas"},
        "auxiliary_fields": {
            "model1": {"orog_path": f"{AUX}/destine_orog.grib"},
            "model2": {"station_heights_path": f"{WORK}/lam_orography/station_heights_{month}_{model}.csv"},
            "lsm_path": f"{AUX}/lsm_tco1279.grib",
            "sdfor_path": f"{AUX}/sdfor_tco1279.grib"},
        "filter": {
            "lead_times": None, "season": None, "orography_type": ["flat", "hilly", "complex"],
            "orography_ranges": {"flat": [0, 40], "hilly": [40, 120], "complex": [120, 3000]},
            "remove_coastal_stations": variable != "mx10ff", "coastal_lsm_threshold": 0.9, **QC[phys]},
        "threshold": threshold,
        "scores": {"deterministic": ["ETS", "PSS", "POD", "FAR", "twMAE", "twMAE_hit_mae", "twMAE_miss_severity",
                                     "twMAE_fa_severity", "twRMSE", "bias", "mae", "rmse"],
                   "stratify_by": ["lead_time"]},
        "bootstrap": {"enabled": True, "n_samples": 500, "confidence_level": 0.95},
        "save": {"output_directory": f"./results/{tag}", "save_scores_csv": True, "save_forecast_obs_pairs": False},
        "plot": {"heatmap_style": "smooth", "enabled": True, "dpi": 300, "format": "png"},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", default="202507", choices=list(MONTHS))
    ap.add_argument("--variable", default="mx2t", choices=list(THRESHOLDS))
    ap.add_argument("--models", nargs="+", default=["HAR_v5", "ARO_v5", "ALA_v5"],
                    choices=["HAR_v5", "ARO_v5", "ALA_v5"])
    ap.add_argument("--thresholds", nargs="+", default=None, help="default: all used in the month, or the fixed one with --sampling 1h")
    ap.add_argument("--sampling", default="6h", choices=["6h", "1h"])
    a = ap.parse_args()
    for model in a.models:
        for thr in a.thresholds or [
                t for t in THRESHOLDS[a.variable] if (a.variable, t) not in SKIP[a.month]
                and (a.sampling == "6h" or t.startswith("fixed"))]:
            tag, cfg = config(a.variable, model, thr, a.sampling == "1h", a.month)
            f = REPO / "configs" / "deterministic" / f"config_{tag}.yaml"
            f.write_text(f"# Generated by scripts/make_lam_vs_gdt_longrun.py -- edit the generator, not this file.\n"
                         f"# {model} (evaluated) vs Global DT iekm (reference), {MONTHS[a.month][2]} long run.\n"
                         + yaml.safe_dump(cfg, sort_keys=False))
            print(f.relative_to(REPO))

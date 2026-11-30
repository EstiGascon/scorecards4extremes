#!/usr/bin/env python3
"""Pre-fetch a SUBSET of forecast dates into an ensemble extraction's _tmp
cache, running in parallel with the chunk's own run.py process to exploit
concurrent MARS/tape servicing (different mover nodes can stage different
dates at once; one sequential job pays the tape-mount wait once per date).

Writes ONLY per-date tmp parquet files, in the exact location/format
run_step3_ensemble() resumes from (see quaver_extract.py's module
docstring). Never runs the merge/rmtree step — only the chunk's own
run.py invocation (covering the FULL start_date..end_date range) does
that, once its own sequential loop reaches the end. This script is safe
to run concurrently with that job: different dates write different tmp
files, and whichever date the two happen to race on is simply refetched
harmlessly (idempotent overwrite).

Usage:
    python scripts/prefetch_ensemble_dates.py <config.yaml> <start_date> <end_date>
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import yaml

import quaver_extract as qe


def main():
    config_path, start_date, end_date = sys.argv[1], sys.argv[2], sys.argv[3]
    config = yaml.safe_load(open(config_path))

    ep = config['extract_points']
    output_path = Path(ep['output_path'])
    output_path.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_path / '_tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    interp_method = ep.get('interpolation_method', 'nearest')
    interpolator = qe._make_interpolator(interp_method)

    ens_cfg = config.get('ensemble', {})
    n_members = ens_cfg.get('n_members', 50)
    include_control = ens_cfg.get('include_control', True)

    dates = pd.date_range(start_date, end_date, freq='24h')
    step_hours, step_to_day_map = qe.compute_steps(config)
    step_hours = sorted(set(step_hours))

    area = ep.get('area')
    domain = qe._get_vtb_domain(area) if area else None

    fc1_factor = config['read_data']['forecast_model1'].get('unit_conversion_factor', 1.0)
    fc2_factor = config['read_data']['forecast_model2'].get('unit_conversion_factor', 1.0)
    variable = config['variable']
    accum_hours = 24 if variable == 'tp24' else 0

    print(f"PREFETCH: {config_path}")
    print(f"  dates {dates[0]:%Y%m%d}..{dates[-1]:%Y%m%d} ({len(dates)} days) -> {tmp_dir}")

    print("  Retrieving auxiliary fields (sdfor, lsm, orography)...")
    aux_fields = qe._get_auxiliary_fields(config)

    for date_idx, date in enumerate(dates):
        date_str = date.strftime('%Y%m%d')
        if list(tmp_dir.glob(f"{date_str}_day*.parquet")):
            print(f"    [{date_str}] ({date_idx + 1}/{len(dates)}) already cached — skipping")
            continue
        print(f"    [{date_str}] ({date_idx + 1}/{len(dates)}) prefetching...", flush=True)
        try:
            rows_by_day = qe._extract_one_date_ensemble(
                config, date, step_hours, accum_hours,
                interpolator, domain, aux_fields, fc1_factor, fc2_factor,
                n_members, include_control, step_to_day_map=step_to_day_map,
            )
        except Exception as e:
            print(f"      [WARN] prefetch failed for {date_str}: {e}")
            continue

        for day, rows in rows_by_day.items():
            if not rows:
                continue
            df = pd.DataFrame(rows)
            for col in df.select_dtypes(include=['float64']).columns:
                df[col] = df[col].astype(np.float32)
            df.to_parquet(tmp_dir / f"{date_str}_day{day}.parquet",
                          compression='snappy', index=False)
        gc.collect()

    print("PREFETCH DONE — tmp files left in place for the owning chunk job to merge.")


if __name__ == "__main__":
    main()

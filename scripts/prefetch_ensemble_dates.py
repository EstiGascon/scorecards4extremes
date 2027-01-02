#!/usr/bin/env python3
"""Extract part of the dates of a configuration into its cache (<output_path>/_tmp), while the
main job is running, so that several MARS requests are served at the same time.

It writes no final files: the job of the full period uses the finished dates and joins them.
If both work on the same date, the result is the same and the last one is kept. For
configurations with backend quaver_extract, deterministic or ensemble.

Usage:
    python scripts/prefetch_ensemble_dates.py <config.yaml> <start_date> <end_date>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import quaver_extract  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    config_path, start_date, end_date = sys.argv[1:]
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if config.get('backend') != 'quaver_extract':
        sys.exit("This script is for configurations with backend: quaver_extract")
    dates = pd.date_range(max(pd.Timestamp(start_date), pd.Timestamp(str(config['start_date']))),
                          min(pd.Timestamp(end_date), pd.Timestamp(str(config['end_date']))), freq='D')
    if dates.empty:
        sys.exit(f"{start_date} to {end_date} is outside the period of the configuration")
    quaver_extract.run_step3(config, dates=dates, merge=False)


if __name__ == "__main__":
    main()

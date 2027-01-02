#!/usr/bin/env python3
"""Synthetic data to try Scorecards4Extremes without own files.

Writes to examples/data/ (about 1 MB):
  model_A/, model_B/   24 h precipitation forecasts, tp_<name>_<YYYYMMDD>.grib (accumulated from the start, m)
  obs/                 station observations, tp24_obs_<YYYYMMDDHH>.geo (mm)
  sdfor.grib, lsm.grib standard deviation of orography (m) and land-sea mask

The fields are random and have no meteorological meaning. Both models are the "true" precipitation
with an error that grows with the lead time; the error of model_B is smaller by construction, so its scores
are expected to be better.

Usage (from the main folder of the repository):
  python examples/make_example_data.py
  python run.py examples/config_example_synthetic.yaml
"""
from pathlib import Path

import eccodes as ec
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parent / "data"
DATES = pd.date_range("2024-01-01", "2024-01-12")     # the same as in config_example_synthetic.yaml
DAYS = 3                                              # forecast days
ERROR = {"model_A": 0.45, "model_B": 0.40}            # size of the error on day 1
NORTH, SOUTH, WEST, EAST, GRID = 56.0, 42.0, -2.0, 28.0, 0.5
STATIONS = 1200
LATS = np.arange(NORTH, SOUTH - GRID / 2, -GRID)
LONS = np.arange(WEST, EAST + GRID / 2, GRID)
RNG = np.random.default_rng(1)


def smooth_noise(sigma):
    """Random field with mean 0 and standard deviation 1."""
    field = gaussian_filter(RNG.standard_normal((LATS.size, LONS.size)), sigma, mode="wrap")
    return (field - field.mean()) / field.std()


def precipitation(z):
    """24 h precipitation (mm) from a normal variable: about half of the cases are dry."""
    return np.where(z > 0, 6.0 * np.maximum(z, 0) ** 2, 0.0)


def write_grib(path, messages):
    """Write [(param id, date, step, field)] as GRIB 1."""
    with open(path, "wb") as f:
        for param, date, step, field in messages:
            h = ec.codes_grib_new_from_samples("regular_ll_sfc_grib1")
            for key, value in {
                "Ni": LONS.size, "Nj": LATS.size,
                "latitudeOfFirstGridPointInDegrees": NORTH, "latitudeOfLastGridPointInDegrees": SOUTH,
                "longitudeOfFirstGridPointInDegrees": WEST, "longitudeOfLastGridPointInDegrees": EAST,
                "iDirectionIncrementInDegrees": GRID, "jDirectionIncrementInDegrees": GRID,
                "dataDate": int(date), "dataTime": 0, "stepRange": str(step), "paramId": param, "bitsPerValue": 16,
            }.items():
                ec.codes_set(h, key, value)
            ec.codes_set_values(h, np.asarray(field, dtype=float).ravel())
            ec.codes_write(h, f)
            ec.codes_release(h)


def main():
    for folder in ("obs", *ERROR):
        (OUT / folder).mkdir(parents=True, exist_ok=True)

    # Normal variable of the true precipitation of every day
    days = pd.date_range(DATES[0], DATES[-1] + pd.Timedelta(days=DAYS - 1))
    truth = {day: smooth_noise(2) for day in days}

    for name, error in ERROR.items():
        for date in DATES:
            total, messages = 0.0, []
            for n in range(1, DAYS + 1):
                size = error * (1 + 0.5 * (n - 1))
                z = (truth[date + pd.Timedelta(days=n - 1)] + size * smooth_noise(1.5)) / np.hypot(1, size)
                total = total + precipitation(z) / 1000.0        # mm to m
                messages.append((228, f"{date:%Y%m%d}", 24 * n, total))
            write_grib(OUT / name / f"tp_{name}_{date:%Y%m%d}.grib", messages)

    row = RNG.integers(1, LATS.size - 1, STATIONS)
    col = RNG.integers(1, LONS.size - 1, STATIONS)
    lat = LATS[row] + RNG.uniform(-0.2, 0.2, STATIONS)
    lon = LONS[col] + RNG.uniform(-0.2, 0.2, STATIONS)
    for day in days:
        valid = day + pd.Timedelta(days=1)                       # 24 h that end at the valid time
        value = precipitation(truth[day])[row, col]
        with open(OUT / "obs" / f"tp24_obs_{valid:%Y%m%d%H}.geo", "w") as f:
            f.write("#GEO\n#FORMAT NCOLS\n#COLUMNS\n"
                    "stnid latitude longitude level date time elevation value_0\n#DATA\n")
            for i in range(STATIONS):
                f.write(f"S{i:04d} {lat[i]:.4f} {lon[i]:.4f} 0 {valid:%Y%m%d} 0 100.0 {value[i]:.1f}\n")

    write_grib(OUT / "sdfor.grib", [(74, "20240101", 0, 80.0 * np.abs(smooth_noise(3)))])
    write_grib(OUT / "lsm.grib", [(172, "20240101", 0, np.ones((LATS.size, LONS.size)))])
    print(f"Synthetic data written to {OUT}")


if __name__ == "__main__":
    main()

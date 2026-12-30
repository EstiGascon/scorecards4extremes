#!/usr/bin/env python
"""Model surface height of the DEODE long-run LAMs at the harp stations.

The merged harp tables (source: harp_sqlite) have model_elevation = 0, so the height
needed by the 2t lapse-rate correction is read here from the model's own surface
geopotential (SURFGEOPOTENTIEL in the archived climate file Const.Clim.const, FA format)
at the nearest grid point.

The merged tables take each station from the first domain that contains it, in the order
DAN, FRA, AUT, CRO. The same rule is applied here, using the station lists of the
per-domain tables, and stations of the merged table without a height are reported.

Input files (one per model and domain), from ECFS:
  ec:/<user>/deode/CY49t2_<MODEL>_<DOM>_1500x1500_500m_<YYYY_MM>_v5/climate/
     <DOM>_1500x1500_500m/mbr000/Const.Clim.const  ->  <raw-dir>/<MODEL>_<DOM>.fa
  users for 2025_07: AUT iczx, CRO nhe, DAN nhac, FRA fie
  users for 2024_11: AUT fie, CRO nhe, DAN nhac, FRA iczx

Needs epygram, which is not in the project .venv (falfilfa4py 1.3.0 crashes on loading
on the ECMWF HPC, 1.2.1 works):
  python3.12 -m venv <env>; <env>/bin/pip install epygram scipy; <env>/bin/pip install falfilfa4py==1.2.1
  OMP_NUM_THREADS=1 <env>/bin/python scripts/make_lam_station_heights.py HAR_v5 202507 --raw-dir <dir> --out <csv>

Output: CSV with SID, lat, lon, station_elev, model_height, domain.
"""
import argparse
import sqlite3
from pathlib import Path

import epygram
import numpy as np
from scipy.spatial import cKDTree

LONGRUN = "/ec/res4/hpcperm/esp9157/DE_Verification/deode_harp_output/LongRun/202603_v5"
DOMAINS = ["DAN", "FRA", "AUT", "CRO"]          # merge order: the first domain wins
MODELS = {"HAR": "HARMONIE_AROME", "ARO": "AROME", "ALA": "ALARO"}
MAX_KM = 0.5                                    # nearest point of a 500 m grid is < 0.36 km


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return 6371.0 * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def stations(path):
    """SID -> (lat, lon, elev) of the first run and lead time of a T2m table."""
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    t = con.execute("SELECT min(fcst_dttm) FROM FC").fetchone()[0]
    q = "SELECT SID, lat, lon, elev FROM FC WHERE fcst_dttm=? AND lead_time=0"
    return {int(s): (la, lo, el) for s, la, lo, el in con.execute(q, (t,))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("alias", help="harp model name, e.g. HAR_v5")
    ap.add_argument("yyyymm")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    y, m = a.yyyymm[:4], a.yyyymm[4:]
    table = f"{a.alias}/{y}/{m}/FCTABLE_T2m_{a.yyyymm}_00.sqlite"
    merged = stations(f"{LONGRUN}/MERGED/{a.yyyymm}/FCTABLE/{table}")
    epygram.init_env()

    rows, done = [], set()
    for dom in DOMAINS:
        new = {s: v for s, v in stations(f"{LONGRUN}/{dom}/{a.yyyymm}/FCTABLES/{table}").items()
               if s in merged and s not in done}
        r = epygram.formats.resource(f"{a.raw_dir}/{MODELS[a.alias[:3]]}_{dom}.fa", "r", fmt="FA")
        f = r.readfield("SURFGEOPOTENTIEL")
        lon, lat = f.geometry.get_lonlat_grid(subzone="CI")       # without the extension zone
        h = np.ma.filled(f.getdata(subzone="CI"), np.nan).ravel() / 9.80665
        pos = np.array([v[:2] for v in new.values()], float)
        d, i = cKDTree(xyz(np.ravel(lat), np.ravel(lon))).query(xyz(pos[:, 0], pos[:, 1]))
        ok = d <= MAX_KM
        for (s, (la, lo, el)), hh, k in zip(new.items(), h[i], ok):
            if k:
                rows.append((s, la, lo, el, round(float(hh), 1), dom))
        done |= set(new)
        dz = np.array([v[2] for v in new.values()], float)[ok] - h[i][ok]
        print(f"{a.alias} {dom}: {len(new)} stations, {int((~ok).sum())} outside the grid; station minus model "
              f"height mean {dz.mean():.1f} m, mean absolute {np.abs(dz).mean():.1f} m", flush=True)
    print(f"merged stations without height: {len(merged) - len(rows)} of {len(merged)}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        f.write(f"# {a.alias} {a.yyyymm}: model surface height at harp stations, scripts/make_lam_station_heights.py\n")
        f.write("SID,lat,lon,station_elev,model_height,domain\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in sorted(rows))


if __name__ == "__main__":
    main()

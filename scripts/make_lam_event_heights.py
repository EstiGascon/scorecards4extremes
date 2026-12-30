#!/usr/bin/env python
"""Model surface height at the harp stations for the heatwave event forecasts
(StratifiedVerification/heatwave_Summer26: 74 LAM runs, one domain per event).

Every event has its own grid, so the height depends on the run and the station. It is
read as in make_lam_station_heights.py (SURFGEOPOTENTIEL of Const.Clim.const, nearest
grid point) and written with the run date, for the 2t lapse-rate correction of the
harp_sqlite source.

The merged tables keep one domain when two domains of the same run share a station.
The domain is identified here by comparing the 2t values of the merged table with those
of the event tables at lead times 0, 6, ..., 48 h.

Input: <raw-dir>/<YYYYMMDD>_<georef>_<CSC>_<res>.fa, from ECFS
  ec:../aut6432/DE_NWP/deode/YYYY/MM/DD/00/0099/heatwave/<georef>/oper/<CSC>_<res>/climate/.../Const.Clim.const

Needs epygram (see make_lam_station_heights.py):
  OMP_NUM_THREADS=1 <env>/bin/python scripts/make_lam_event_heights.py ARO --raw-dir <dir> --out <csv>

Output: CSV with date, SID, lat, lon, station_elev, model_height, georef, domain.
"""
import argparse
import sqlite3
from pathlib import Path

import epygram
import numpy as np
from scipy.spatial import cKDTree

EVENTS = Path("/ec/res4/hpcperm/esp9157/DE_Verification/deode_harp_output/StratifiedVerification/"
              "heatwave_Summer26/FCTABLES")
LEADS = tuple(range(0, 49, 6))


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return 6371.0 * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def table(path, run=None):
    """SID -> (lat, lon, elev, 2t at LEADS)."""
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    val = [r[1] for r in con.execute("PRAGMA table_info(FC)") if r[1].endswith("_det")][0]
    q = f'SELECT SID, lat, lon, elev, lead_time, "{val}" FROM FC WHERE lead_time IN ({",".join("?" * len(LEADS))})'
    args = list(map(float, LEADS))
    if run:
        q += " AND fcst_dttm = CAST(strftime('%s', ?) AS INTEGER)"
        args.append(f"{run[:4]}-{run[4:6]}-{run[6:]}")
    out = {}
    for s, la, lo, el, l, v in con.execute(q, args):
        out.setdefault(int(s), [la, lo, el, {}])[3][int(l)] = v
    con.close()
    return out


def heights(path, lat, lon):
    r = epygram.formats.resource(str(path), "r", fmt="FA")
    f = r.readfield("SURFGEOPOTENTIEL")
    glon, glat = f.geometry.get_lonlat_grid(subzone="CI")       # without the extension zone
    h = np.ma.filled(f.getdata(subzone="CI"), np.nan).ravel() / 9.80665
    d, i = cKDTree(xyz(np.ravel(glat), np.ravel(glon))).query(xyz(np.asarray(lat), np.asarray(lon)))
    return h[i], d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("alias", choices=["HAR", "ARO", "ALA"])
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    epygram.init_env()
    rows, unmatched = [], 0
    for rundir in sorted((EVENTS / a.alias).iterdir()):
        run = rundir.name
        merged = table(EVENTS / "MERGED" / a.alias / run[:4] / run[4:6] / f"FCTABLE_T2m_{run[:6]}_00.sqlite", run)
        done = set()
        for ev in sorted(rundir.iterdir()):
            t = table(ev / f"FCTABLE_T2m_{run[:6]}_00.sqlite", run)
            sids = [s for s in t if s in merged and s not in done and t[s][3] == merged[s][3]]
            raw = sorted(Path(a.raw_dir).glob(f"{run}_{ev.name}_*.fa"))
            if len(raw) != 1:
                raise FileNotFoundError(f"{run} {ev.name}: expected one climate file, found {raw}")
            if not sids:
                print(f"{a.alias} {run} {ev.name}: no station taken from this domain")
                continue
            dom = raw[0].stem.split("_", 2)[2]
            h, d = heights(raw[0], [t[s][0] for s in sids], [t[s][1] for s in sids])
            ok = d <= 0.75 * float(dom.rsplit("_", 1)[1][:-1]) / 1000      # half a cell diagonal is 0.71
            rows += [(run, s, *t[s][:3], round(float(hh), 1), ev.name, dom) for s, hh, k in zip(sids, h, ok) if k]
            done |= set(sids)
            dz = np.array([t[s][2] if t[s][2] is not None else np.nan for s in sids], float) - h
            print(f"{a.alias} {run} {ev.name} {dom}: {len(sids)} of {len(t)} stations, {int((~ok).sum())} outside; "
                  f"station minus model height mean absolute {np.nanmean(np.abs(dz[ok])):.0f} m", flush=True)
        unmatched += len(set(merged) - done)
    print(f"{a.alias}: {len(rows)} station runs; merged station runs without a matching domain: {unmatched}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        f.write(f"# {a.alias} heatwave_Summer26: model surface height at harp stations, scripts/make_lam_event_heights.py\n")
        f.write("date,SID,lat,lon,station_elev,model_height,georef,domain\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in sorted(rows))


if __name__ == "__main__":
    main()

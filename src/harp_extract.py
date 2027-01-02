"""
harp_extract.py — point data from harp SQLite tables (source: "harp_sqlite").

Limited-area model (LAM) experiments verified with harp are already interpolated
to station locations and stored in SQLite files:

  forecasts    {path}/{model}/{YYYY}/{MM}/FCTABLE_{PP}_{YYYYMM}_{HH}.sqlite  table FC
  observations {obs_path}/OBSTABLE_{YYYYMM}.sqlite or OBSTABLE_{YYYY}.sqlite table SYNOP

This module joins two forecast tables and the observations by station id (SID) and
valid time, and writes the parquet files of the normal Step 3, so Steps 4-9 are
unchanged. Deterministic mode only.

Config (read_data):

  forecast_model1:
    name: "GDT_iekm"
    source: "harp_sqlite"
    harp_sqlite: {path: ".../REF_FCTABLES", model: "GDT_iekm"}   # model defaults to name
  forecast_model2:
    name: "HAR_v5"
    source: "harp_sqlite"
    harp_sqlite: {path: ".../MERGED/{yyyymm}/FCTABLE"}           # {yyyymm} = month of the run
  observation_source: "harp_sqlite"
  harp_sqlite:
    obs_path: ".../merged_obstables_allsources"
    exclude_wow: true            # drop WOW citizen stations (default true)
    max_station_distance_km: 2   # forecast vs observation station position (default 2)
    require_complete_days: false # keep a station's forecast day only if every step of it is
                                 # present (default false; use with hourly daily max/min)
    run_dates: [20260504, ...]   # optional: only these runs (event sets), within start/end_date
    match_extraction: DIR        # optional: keep only the station, run and step combinations of an
                                 # earlier extraction, so that two comparisons use the same sample

2t lapse-rate correction. The tables hold uncorrected 2t and model_elevation is 0,
so the model surface height is taken from auxiliary_fields.model1/model2:
  station_heights_path : CSV with columns SID, model_height (made for the LAMs by
                         scripts/make_lam_station_heights.py), and optionally date
                         (YYYYMMDD of the run) when the model grid changes between runs
                         (scripts/make_lam_event_heights.py), or
  orog_path            : GRIB geopotential (nearest grid point), for global models.
There is no default: with the correction enabled and no height source the run stops.
"""

import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from extraction_cache import replace_file
from utils import compute_steps, physical_variable

G = 9.80665

# WOW (citizen) stations have ids 42XXXXXXXX in the merged observation tables.
WOW_MIN, WOW_MAX = 4_200_000_000, 4_300_000_000

# physical variable -> harp forecast parameter and observation column
PARAMS = {
    "2t": ("T2m", "T2m"),
    "10ff": ("S10m", "S10m"),
    "tp24": ("Pcp", "AccPcp24h"),
}

# Forecast units label -> (scale, offset) to pipeline units (degC, m/s, mm).
# LAM precipitation is labelled 'kg m-2 s-1' but holds mm accumulated from the start
# of the forecast (monotonic in lead time); 'm' is used by IFS and the Global DT.
FC_UNITS = {
    "2t": {"K": (1.0, -273.15)},
    "10ff": {"m/s": (1.0, 0.0), "m s**-1": (1.0, 0.0)},
    "tp24": {"m": (1000.0, 0.0), "kg m-2 s-1": (1.0, 0.0),
             "kg m**-2": (1.0, 0.0), "kg/m^2": (1.0, 0.0), "mm": (1.0, 0.0)},
}
# Observed 24 h precipitation: report length (h) -> (column, largest accepted value in mm).
# Larger values are missing-value or trace codes (989, 990, 999.9) or sensor errors.
OBS_PRECIP = {24: ("AccPcp24h", 400.0), 12: ("AccPcp12h", 300.0), 6: ("AccPcp6h", 200.0),
              3: ("AccPcp3h", 150.0), 1: ("AccPcp1h", 100.0)}
# Isolated wind spikes: value (m/s) and ratio to both neighbouring hours from which a
# value is removed.
SPIKE_MIN, SPIKE_RATIO = 25.0, 3.0
# Temperature observations (degC): an isolated spike differs by at least TEMP_SPIKE from both
# neighbouring hours in the same direction; a gross error differs by more than
# TEMP_DEPARTURE from both forecasts in the same direction.
TEMP_SPIKE, TEMP_DEPARTURE = 10.0, 15.0
OBS_OFFSET = {"2t": -273.15, "10ff": 0.0, "tp24": 0.0}
OBS_ELEV_MISSING = -99.0     # missing station elevation in the observation tables

SDFOR_DEFAULT = "/ec/vol/destine/continuous_evaluation/sdfor_tco1279.grib"
LSM_DEFAULT = "/ec/vol/destine/continuous_evaluation/lsm_tco1279.grib"


# ---------------------------------------------------------------------------
# SQLite readers
# ---------------------------------------------------------------------------
def _connect(path):
    """Open read-only; immutable avoids creating lock files next to other users' data."""
    return sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)


def _epoch(d):
    return int(d.replace(tzinfo=timezone.utc).timestamp())


def fctable_file(path, model, par, run):
    root = str(path).replace("{yyyymm}", f"{run:%Y%m}")
    return Path(root) / model / f"{run:%Y}" / f"{run:%m}" / f"FCTABLE_{par}_{run:%Y%m}_{run:%H}.sqlite"


def read_fctable(file, run, leads, pvar):
    """One run at the given lead times -> SID, step, lat, lon, elev, value (pipeline units)."""
    con = _connect(file)
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(FC)")]
        val = [c for c in cols if c.endswith("_det")]
        if len(val) != 1:
            raise ValueError(f"{file}: expected one '*_det' column, found {val}")
        elev = "elev" if "elev" in cols else "NULL"
        melev = "model_elevation" if "model_elevation" in cols else "NULL"
        q = (f'SELECT SID, lead_time, lat, lon, {elev}, {melev}, units, "{val[0]}" FROM FC '
             f"WHERE fcst_dttm=? AND lead_time IN ({','.join('?' * len(leads))})")
        rows = con.execute(q, (_epoch(run), *map(float, leads))).fetchall()
    finally:
        con.close()
    df = pd.DataFrame(rows, columns=["SID", "step", "lat", "lon", "elev", "model_elev", "units", "value"])
    if df.empty:
        return df
    df["SID"] = df["SID"].astype(np.int64)
    df["step"] = df["step"].astype(np.int64)
    if df.duplicated(["SID", "step"]).any():
        raise ValueError(f"{file}: more than one value per station and lead time (several levels?)")
    for c in ("elev", "model_elev", "value"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    units = df["units"].unique()
    if len(units) != 1 or units[0] not in FC_UNITS[pvar]:
        raise ValueError(f"{file}: units {list(units)} not known for {pvar} ({sorted(FC_UNITS[pvar])})")
    scale, offset = FC_UNITS[pvar][units[0]]
    df["value"] = df["value"] * scale + offset
    return df.drop(columns="units")


def obstable_file(obs_path, valid):
    """Monthly table when present, otherwise the yearly one."""
    files = [Path(obs_path) / f"OBSTABLE_{valid:%Y%m}.sqlite", Path(obs_path) / f"OBSTABLE_{valid:%Y}.sqlite"]
    for f in files:
        if f.exists():
            return f
    raise FileNotFoundError(f"No observation table for {valid:%Y-%m}: tried {[str(f) for f in files]}")


def _read_synop(obs_path, valid, cols, exclude_wow):
    """Columns of one valid time -> SID, obs_lat, obs_lon, obs_elev, *cols (NaN when absent).

    Rows with a blank, non-numeric or infinite SID are dropped. The SID range is part
    of the query so that WOW rows are not read from the (valid_dttm, SID) index.
    """
    con = _connect(obstable_file(obs_path, valid))
    try:
        have = {r[1] for r in con.execute("PRAGMA table_info(SYNOP)")}
        present = [c for c in cols if c in have]
        if not present:
            if all(c.startswith("AccPcp") for c in cols):      # not every report length is required
                return pd.DataFrame(columns=["SID", "obs_lat", "obs_lon", "obs_elev", *cols], dtype=float)
            raise ValueError(f"{obstable_file(obs_path, valid)}: none of the columns {cols}")
        sel = ", ".join(c if c in have else f"NULL AS {c}" for c in cols)
        base = (f"SELECT SID, lat, lon, elev, {sel} FROM SYNOP WHERE valid_dttm=? "
                f"AND ({' OR '.join(f'{c} IS NOT NULL' for c in present)})")
        t = _epoch(valid)
        rows = con.execute(base + " AND SID < ?", (t, WOW_MIN)).fetchall()
        rows += con.execute(base + " AND SID >= ?", (t, WOW_MAX if exclude_wow else WOW_MIN)).fetchall()
    finally:
        con.close()
    out = []
    for sid, *rest in rows:
        try:
            s = float(sid)
        except (TypeError, ValueError):
            continue
        if math.isfinite(s) and s == int(s) and not (exclude_wow and WOW_MIN <= s < WOW_MAX):
            out.append((int(s), *rest))
    df = pd.DataFrame(out, columns=["SID", "obs_lat", "obs_lon", "obs_elev", *cols])
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates("SID")


def read_obs(obs_path, valid, pvar, exclude_wow=True):
    """Observations at one valid time -> SID, obs_lat, obs_lon, obs_elev, obs_value."""
    if pvar == "tp24":
        return read_obs_tp24(obs_path, valid, exclude_wow)
    col = PARAMS[pvar][1]
    df = _read_synop(obs_path, valid, [col], exclude_wow).rename(columns={col: "obs_value"})
    df["obs_value"] = df["obs_value"] + OBS_OFFSET[pvar]
    return df.dropna(subset=["obs_value"])


def read_obs_tp24(obs_path, valid, exclude_wow=True):
    """24 h precipitation ending at `valid`; column `source` is the report length used (h).

    The reported 24 h total is used when present, otherwise the sum of the 12, 6, 3 or
    1 h reports (longest first), only when they cover the 24 h without a gap. Small
    negative values are trace codes (0 mm); other negative or too large ones are invalid.
    """
    parts = []
    for back in range(24):
        cols = {n: c for n, (c, _) in OBS_PRECIP.items() if back % n == 0}
        d = _read_synop(obs_path, valid - timedelta(hours=back), list(cols.values()), exclude_wow)
        parts.append(d.rename(columns={c: n for n, c in cols.items()}))
    df = pd.concat(parts, ignore_index=True)           # latest report first
    total = pd.DataFrame(index=pd.Index(df["SID"].unique(), name="SID"))
    for n, (_, vmax) in OBS_PRECIP.items():
        v = df[n].where(df[n].between(-1, vmax)).clip(lower=0)
        g = v.groupby(df["SID"])
        total[n] = g.sum()[g.count() == 24 // n]
    total = total.dropna(how="all")
    out = df.drop_duplicates("SID").set_index("SID")[["obs_lat", "obs_lon", "obs_elev"]].reindex(total.index)
    out["obs_value"] = total.bfill(axis=1).iloc[:, 0]
    out["source"] = total.notna().idxmax(axis=1)
    return out.reset_index()


def drop_wind_spikes(obs, before, after):
    """Remove isolated spikes: >= SPIKE_MIN m/s and >= SPIKE_RATIO times both neighbouring hours.

    A value is kept when neither neighbouring hour was reported.
    """
    nb = pd.concat([o.set_index("SID")["obs_value"].reindex(obs["SID"]) for o in (before, after)], axis=1).max(axis=1)
    v = obs["obs_value"].to_numpy()
    spike = (v >= SPIKE_MIN) & (v >= SPIKE_RATIO * nb.to_numpy())
    return obs[~spike], obs[spike]


def drop_temp_spikes(obs, before, after):
    """Remove isolated spikes: >= TEMP_SPIKE above, or below, both neighbouring hours.

    A value is kept unless both neighbouring hours were reported.
    """
    v = obs["obs_value"].to_numpy()
    d = [v - o.set_index("SID")["obs_value"].reindex(obs["SID"]).to_numpy() for o in (before, after)]
    spike = (np.minimum(*d) >= TEMP_SPIKE) | (np.maximum(*d) <= -TEMP_SPIKE)
    return obs[~spike], obs[spike]


def distance_km(lat1, lon1, lat2, lon2):
    a1, a2 = np.radians(lat1), np.radians(lat2)
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


# ---------------------------------------------------------------------------
# Static fields at the stations
# ---------------------------------------------------------------------------
def _xyz(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def grib_nearest(path, lat, lon):
    """Nearest-grid-point values of the first message of a GRIB file (any grid)."""
    import eccodes
    from scipy.spatial import cKDTree
    with open(path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        try:
            glat = eccodes.codes_get_array(gid, "latitudes")
            glon = eccodes.codes_get_array(gid, "longitudes")
            val = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)
    lat = np.asarray(lat, float)
    band = (glat >= lat.min() - 1) & (glat <= lat.max() + 1)     # keeps the tree small
    _, i = cKDTree(_xyz(glat[band], glon[band])).query(_xyz(lat, lon))
    return val[band][i]


def model_heights(aux_model, label, stations, table_elev):
    """Model surface height (m) per station, or per (run date, station) when the heights
    file has a date column; NaN where unknown.

    Order: station_heights_path, orog_path, then model_elevation of the table if it is
    not identically zero. Raises when no source is available.
    """
    aux_model = aux_model or {}
    if aux_model.get("station_heights_path"):
        p = aux_model["station_heights_path"]
        t = pd.read_csv(p, comment="#", dtype={"date": str})
        by_run = "date" in t
        h = t.set_index(["date", "SID"] if by_run else "SID")["model_height"]
        if not h.index.is_unique:
            raise ValueError(f"{p}: duplicate SID")
        print(f"    {label} height: {p}{' (per run)' if by_run else ''}")
        return h if by_run else h.reindex(stations.index)
    if aux_model.get("orog_path"):
        p = aux_model["orog_path"]
        print(f"    {label} height: {p} (nearest grid point)")
        return pd.Series(grib_nearest(p, stations["lat"], stations["lon"]) / G, index=stations.index)
    if table_elev.fillna(0).abs().max() > 0:
        print(f"    {label} height: model_elevation of the forecast table")
        return table_elev.reindex(stations.index)
    raise ValueError(
        f"lapse_rate_correction is on but there is no model height for {label}: model_elevation is 0 in "
        f"the table and auxiliary_fields has neither station_heights_path nor orog_path. Provide one, or "
        f"set preprocess.lapse_rate_correction: false.")


# ---------------------------------------------------------------------------
# Join of one run
# ---------------------------------------------------------------------------
def accumulate_24h(df, steps):
    """24 h totals ending at `steps` from totals accumulated since the forecast start."""
    wide = df.pivot(index="SID", columns="step", values="value")
    parts = []
    for s in steps:
        if s not in wide or (s > 24 and s - 24 not in wide):
            continue
        v = wide[s] - (wide[s - 24] if s > 24 else 0.0)
        parts.append(pd.DataFrame({"SID": v.index, "step": s, "value": v.clip(lower=0).values}))
    if not parts:
        return df.iloc[0:0]
    meta = df.drop_duplicates("SID").drop(columns=["step", "value"])
    return pd.concat(parts).merge(meta, on="SID")


def join_run(fc1, fc2, obs_by_step, max_km):
    """Inner join on station and step; returns (frame, pairs dropped for station distance).

    The model 2 station position is compared with the observation and model 1 positions."""
    m = fc2.rename(columns={"value": "fc2_value", "model_elev": "melev2"}).merge(
        fc1[["SID", "step", "value", "model_elev", "lat", "lon"]].rename(
            columns={"value": "fc1_value", "model_elev": "melev1", "lat": "lat1", "lon": "lon1"}),
        on=["SID", "step"])
    obs = [o.drop(columns="source", errors="ignore").assign(step=s) for s, o in obs_by_step.items() if len(o)]
    if m.empty or not obs:
        return m.iloc[0:0], 0
    m = m.merge(pd.concat(obs), on=["SID", "step"]).dropna(subset=["fc1_value", "fc2_value", "obs_value"])
    far = ((distance_km(m["lat"], m["lon"], m["obs_lat"], m["obs_lon"]) > max_km)
           | (distance_km(m["lat"], m["lon"], m["lat1"], m["lon1"]) > max_km))
    m = m[~far].drop(columns=["lat1", "lon1"])
    # Station height: the forecast station list, which has one value per station. The
    # observation tables can give several heights for one station (merged sources) and
    # use -99 for missing; they are the fallback only.
    m["obs_height"] = m["elev"].where(m["elev"].notna(), m["obs_elev"].where(m["obs_elev"] != OBS_ELEV_MISSING))
    return m, int(far.sum())


def complete_days(df, day, steps_per_day):
    """Rows whose station, run and forecast day have all the requested steps.

    A daily maximum or minimum from an incomplete set of hours is biased towards the
    mean, so such days are removed for the forecasts and the observations alike.
    """
    n = df.groupby([df["SID"], df["date"], day])["step"].transform("nunique")
    return df[n == day.map(steps_per_day)]


def one_station_per_position(df, day):
    """Keep one station id where several share a position.

    Steps 5-8 identify a station by (lat, lon), so two ids at one position would be
    merged into one daily value. The id with most steps in the run and forecast day
    is kept (the lowest id when equal).
    """
    t = df.assign(_day=day)
    t["_n"] = t.groupby(["date", "lat", "lon", "_day", "SID"])["step"].transform("size")
    t = t.sort_values(["_n", "SID"], ascending=[False, True], kind="stable")
    best = t.groupby(["date", "lat", "lon", "_day"])["SID"].transform("first")
    return df[best.reindex(df.index) == df["SID"]]


def match_sample(df, directory):
    """Rows of df whose (date, step, station) are in the parquet files of another extraction.

    Returns (frame, number of combinations of the other extraction that df does not have)."""
    files = sorted(Path(directory).glob("*_day*.parquet"))
    if not files:
        raise FileNotFoundError(f"harp_sqlite.match_extraction: no extraction in {directory}")
    ref = pd.concat([pd.read_parquet(f, columns=["date", "step", "station_id"]) for f in files])
    want = pd.MultiIndex.from_arrays([ref["date"].astype(str), ref["step"].astype(int), ref["station_id"].astype(int)])
    have = pd.MultiIndex.from_arrays([df["date"], df["step"].astype(int), df["SID"]])
    return df[have.isin(want)], int((~want.isin(have)).sum())


# ---------------------------------------------------------------------------
# Step 3 entry point
# ---------------------------------------------------------------------------
def run_step3(config, paths, preprocess_settings):
    """Join forecasts and observations and write one parquet file per forecast day."""
    variable = config["variable"]
    pvar = physical_variable(variable)
    if pvar not in PARAMS:
        raise ValueError(f"harp_sqlite: variable '{variable}' not supported ({sorted(PARAMS)} and daily max/min)")
    par = PARAMS[pvar][0]
    rd = config["read_data"]
    ocfg = rd.get("harp_sqlite") or {}
    obs_path, exclude_wow = ocfg["obs_path"], ocfg.get("exclude_wow", True)
    max_km = float(ocfg.get("max_station_distance_km", 2.0))
    names = [paths["fc1_name"], paths["fc2_name"]]
    mcfg = [rd["forecast_model1"]["harp_sqlite"], rd["forecast_model2"]["harp_sqlite"]]
    hour = int(ocfg.get("run_hour", 0))

    if (config.get("extract_points") or {}).get("area") is not None:
        raise ValueError("harp_sqlite: extract_points.area is not supported; use filter.area")
    steps, step_day = compute_steps(config)
    steps = [s for s in steps if not (pvar == "tp24" and s < 24)]
    leads = sorted(set(steps) | ({s - 24 for s in steps if s > 24} if pvar == "tp24" else set()))
    runs = [d.to_pydatetime() + timedelta(hours=hour)
            for d in pd.date_range(config["start_date"], config["end_date"], freq="24h")]
    if ocfg.get("run_dates"):
        wanted = {str(d) for d in ocfg["run_dates"]}
        outside = wanted - {f"{r:%Y%m%d}" for r in runs}
        if outside:
            raise ValueError(f"harp_sqlite.run_dates outside start_date..end_date: {sorted(outside)}")
        runs = [r for r in runs if f"{r:%Y%m%d}" in wanted]
    out_dir = Path(config["extract_points"]["output_path"])
    out_dir.mkdir(parents=True, exist_ok=True)
    lapse_on = pvar == "2t" and preprocess_settings.get("lapse_rate_correction", False)

    print("\n" + "=" * 80)
    print("STEP 3: EXTRACT POINT DATA  (source = harp_sqlite)")
    print("=" * 80)
    print(f"  Variable : {variable}  (forecast {par}, observation {PARAMS[pvar][1]})")
    print(f"  Models   : {names[0]} (reference) vs {names[1]}")
    print(f"  Runs     : {runs[0]:%Y%m%d %H}..{runs[-1]:%Y%m%d %H} UTC ({len(runs)}), steps {steps}")
    print(f"  WOW stations {'excluded' if exclude_wow else 'INCLUDED'}; max station distance {max_km:g} km")

    frames, missing, far, obs_cache, checked = [], [], 0, {}, {}
    spikes, sources = {}, {}

    def raw_obs(v):
        if v not in obs_cache:
            obs_cache[v] = read_obs(obs_path, v, pvar, exclude_wow)
        return obs_cache[v]

    for run in runs:
        fc = []
        for name, c in zip(names, mcfg):
            f = fctable_file(c["path"], c.get("model", name), par, run)
            if not f.exists():
                raise FileNotFoundError(f"{name}: {f}")
            fc.append(read_fctable(f, run, leads, pvar))
        absent = [n for n, d in zip(names, fc) if d.empty]
        if absent:
            missing.append(f"{run:%Y%m%d} ({', '.join(absent)})")
            continue
        if pvar == "tp24":
            fc = [accumulate_24h(d, steps) for d in fc]
        obs = {}
        for s in steps:
            v = run + timedelta(hours=s)
            if v not in checked:
                o = raw_obs(v)
                if pvar in ("10ff", "2t"):
                    check = drop_wind_spikes if pvar == "10ff" else drop_temp_spikes
                    o, sp = check(o, *(raw_obs(v + timedelta(hours=h)) for h in (-1, 1)))
                    spikes.update({(sid, v): x for sid, x in zip(sp["SID"], sp["obs_value"])})
                checked[v] = o
            obs[s] = checked[v]
        for c in (obs_cache, checked):
            for v in [v for v in c if v < run]:
                del c[v]
        m, n_far = join_run(fc[0], fc[1], obs, max_km)
        far += n_far
        if pvar == "tp24":
            for s, o in obs.items():
                k = o.loc[o["SID"].isin(m.loc[m["step"] == s, "SID"]), "source"].value_counts()
                sources = {n: sources.get(n, 0) + int(k.get(n, 0)) for n in OBS_PRECIP}
        m["date"] = f"{run:%Y%m%d}"
        m["valid_time"] = [f"{run + timedelta(hours=int(s)):%Y%m%d%H}" for s in m["step"]]
        frames.append(m)
        print(f"    [{run:%Y%m%d}] {len(m):,} pairs, {m['SID'].nunique()} stations", flush=True)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        raise RuntimeError("harp_sqlite: no matched forecast-observation pairs")
    if missing:
        print(f"  Runs missing in a forecast table: {missing}")
    if sources:
        print("  Observed 24 h totals from reports of: " + ", ".join(f"{n} h {k:,}" for n, k in sources.items()))
    if pvar == "10ff":
        print(f"  Isolated wind spikes removed (all stations in the table): {len(spikes)}, "
              f"values {sorted((round(float(x), 1) for x in spikes.values()), reverse=True)[:20]} m/s")
    if pvar == "2t":
        print(f"  Isolated temperature spikes removed (all stations in the table): {len(spikes)}, "
              f"largest {sorted((round(float(x), 1) for x in spikes.values()), reverse=True)[:10]} degC")
    print(f"  Pairs dropped, station positions > {max_km:g} km apart: {far:,}")

    match = ocfg.get("match_extraction")
    if match:
        n0 = len(df)
        df, absent = match_sample(df, match)
        print(f"  Sample of {match}: {len(df):,} of {n0:,} pairs kept, {absent:,} pairs of that sample not available")
        if df.empty:
            raise RuntimeError("harp_sqlite: no pairs in common with match_extraction")

    # Static fields, one value per station
    aux = config.get("auxiliary_fields") or {}
    st = df.drop_duplicates("SID").set_index("SID")[["lat", "lon"]]
    st["sdfor"] = grib_nearest(aux.get("sdfor_path", SDFOR_DEFAULT), st["lat"], st["lon"])
    st["lsm"] = grib_nearest(aux.get("lsm_path", (aux.get("model1") or {}).get("lsm_path", LSM_DEFAULT)),
                             st["lat"], st["lon"])
    st["fc1_height"] = st["fc2_height"] = 0.0
    by_run = {}
    if lapse_on:
        for i in (1, 2):
            elev = df.groupby("SID")[f"melev{i}"].first()
            h = model_heights(aux.get(f"model{i}"), names[i - 1], st, elev)
            if isinstance(h.index, pd.MultiIndex):
                by_run[i] = h
            else:
                st[f"fc{i}_height"] = h
    df = df.merge(st.drop(columns=["lat", "lon"]), left_on="SID", right_index=True)
    for i, h in by_run.items():
        df[f"fc{i}_height"] = h.reindex(pd.MultiIndex.from_arrays([df["date"], df["SID"]])).to_numpy()
    df["fc1_value_uncorrected"], df["fc2_value_uncorrected"] = df["fc1_value"], df["fc2_value"]

    if lapse_on:
        rate = preprocess_settings.get("lapse_rate", -0.0065)
        n0 = len(df)
        no_h = df[["obs_height", "fc1_height", "fc2_height"]].isna().any(axis=1) | (df["obs_height"] >= 9999)
        print(f"  Stations without station or model height, removed: {df.loc[no_h, 'SID'].nunique()}")
        df = df[~no_h].copy()
        ok = pd.Series(True, index=df.index)
        for i in (1, 2):
            corr = rate * (df["obs_height"] - df[f"fc{i}_height"])
            df[f"fc{i}_value"] = df[f"fc{i}_value"] + corr
            dz = (df["obs_height"] - df[f"fc{i}_height"])[~df["SID"].duplicated()]
            print(f"  {names[i-1]}: lapse-rate correction {rate} K/m; station minus model height "
                  f"mean {dz.mean():.0f} m, mean absolute {dz.abs().mean():.0f} m, max absolute {dz.abs().max():.0f} m")
            ok &= (corr.abs() <= 50) & df[f"fc{i}_value"].between(-100, 60)
        df = df[ok & df["obs_value"].between(-100, 60)]
        print(f"  Pairs after height and temperature checks: {len(df):,} of {n0:,}")

    if pvar == "2t" and match:
        print("  Gross-error check not repeated: the matched sample has passed it")
    elif pvar == "2t":
        e1, e2 = df["obs_value"] - df["fc1_value"], df["obs_value"] - df["fc2_value"]
        gross = (np.minimum(e1, e2) > TEMP_DEPARTURE) | (np.maximum(e1, e2) < -TEMP_DEPARTURE)
        print(f"  Observations more than {TEMP_DEPARTURE:g} degC from both forecasts in the same direction, removed: "
              f"{int(gross.sum()):,} at {df.loc[gross, 'SID'].nunique()} stations")
        df = df[~gross]

    day = df["step"].map(lambda s: step_day.get(s, (s - 1) // 24 + 1 if s > 0 else 1))
    if ocfg.get("require_complete_days", False):
        per_day = pd.Series([step_day.get(s, (s - 1) // 24 + 1 if s > 0 else 1) for s in steps]).value_counts()
        n0, s0 = len(df), df["SID"].nunique()
        df = complete_days(df, day, per_day)
        day = day.loc[df.index]
        print(f"  Complete forecast days only ({per_day.to_dict()} steps per day): {len(df):,} of {n0:,} pairs, "
              f"{df['SID'].nunique()} of {s0} stations")
        if df.empty:
            raise RuntimeError("harp_sqlite: require_complete_days left no data; check the lead times of both models")

    n0 = len(df)
    df = one_station_per_position(df, day)
    day = day.loc[df.index]
    print(f"  Pairs of a second station id at the same position, removed: {n0 - len(df):,}")

    df["station_id"] = df["SID"].astype(str)
    cols = ["date", "step", "valid_time", "station_id", "lat", "lon", "obs_height", "fc1_height", "fc2_height",
            "sdfor", "lsm", "obs_value", "fc1_value", "fc2_value", "fc1_value_uncorrected", "fc2_value_uncorrected"]
    base = f"{variable}_{names[0]}_vs_{names[1]}"
    for d in sorted(day.unique()):
        f = out_dir / f"{base}_day{d}.parquet"
        part = df.loc[day == d, cols].sort_values(["date", "step", "station_id"]).reset_index(drop=True)
        replace_file(f, lambda tmp: part.to_parquet(tmp, compression="snappy", index=False))
        print(f"  → {f.name}: {len(part):,} pairs, {part['station_id'].nunique()} stations")
    print("\n✓ Step 3 complete")
    return {"output_path": out_dir, "save_format": "pandas", "fc1_name": names[0], "fc2_name": names[1]}

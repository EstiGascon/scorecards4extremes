"""harp_sqlite source: station join, WOW and invalid-id removal, units, lapse rate."""
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import harp_extract as hx  # noqa: E402

RUN = datetime(2025, 7, 1)
WOW = 4_200_000_123


def ep(d):
    return int(d.replace(tzinfo=timezone.utc).timestamp())


def fctable(root, model, par, units, rows):
    """rows: (SID, lead, lat, lon, elev, value)"""
    f = hx.fctable_file(root, model, par, RUN)
    f.parent.mkdir(parents=True)
    c = sqlite3.connect(f)
    c.execute(f"CREATE TABLE FC (fcst_dttm DOUBLE, lead_time DOUBLE, SID INT, lat DOUBLE, lon DOUBLE, valid_dttm INT, "
              f"parameter TEXT, units TEXT, {model}_det DOUBLE, elev DOUBLE, model_elevation DOUBLE)")
    c.executemany("INSERT INTO FC VALUES (?,?,?,?,?,?,?,?,?,?,0)",
                  [(ep(RUN), l, s, la, lo, ep(RUN) + 3600 * l, par, units, v, el) for s, l, la, lo, el, v in rows])
    c.commit()


def obstable(root, rows, col):
    """rows: (SID, lead, lat, lon, elev, value)"""
    root.mkdir()
    c = sqlite3.connect(root / "OBSTABLE_2025.sqlite")
    c.execute(f"CREATE TABLE SYNOP (valid_dttm REAL, SID REAL, lat REAL, lon REAL, elev REAL, {col} REAL)")
    c.executemany("INSERT INTO SYNOP VALUES (?,?,?,?,?,?)",
                  [(ep(RUN + timedelta(hours=l)), s, la, lo, el, v) for s, l, la, lo, el, v in rows])
    c.commit()


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(hx, "grib_nearest", lambda p, la, lo: np.full(len(la), 1.0))
    fc = [(1, 6, 50.0, 10.0, 500.0, 290.0), (2, 6, 51.0, 11.0, 100.0, 291.0),
          (3, 6, 52.0, 12.0, 100.0, 292.0), (WOW, 6, 53.0, 13.0, 10.0, 293.0)]
    fctable(tmp_path / "fc", "REF", "T2m", "K", fc)
    fctable(tmp_path / "fc", "LAM", "T2m", "K", [(*r[:5], r[5] + 1) for r in fc])
    obstable(tmp_path / "obs", [(1, 6, 50.0, 10.0, 510.0, 288.15), (2, 6, 51.0, 11.0, None, 289.15),
                                (3, 6, 53.0, 12.0, 100.0, 290.15),            # 111 km away
                                (WOW, 6, 53.0, 13.0, 10.0, 291.15), ("", 6, 50.0, 10.0, 1.0, 280.0),
                                (float("inf"), 6, 50.0, 10.0, 1.0, 280.0)], "T2m")
    for m, h in (("REF", (300, 0)), ("LAM", (500, 100))):
        pd.DataFrame({"SID": [1, 2], "model_height": h}).to_csv(tmp_path / f"{m}.csv", index=False)
    src = lambda m: {"name": m, "source": "harp_sqlite", "harp_sqlite": {"path": str(tmp_path / "fc")}}
    cfg = {"variable": "2t", "start_date": "2025-07-01", "end_date": "2025-07-01", "steps": [6],
           "read_data": {"forecast_model1": src("REF"), "forecast_model2": src("LAM"),
                         "observation_source": "harp_sqlite", "harp_sqlite": {"obs_path": str(tmp_path / "obs")}},
           "extract_points": {"output_path": str(tmp_path / "out")},
           "auxiliary_fields": {"model1": {"station_heights_path": str(tmp_path / "REF.csv")},
                                "model2": {"station_heights_path": str(tmp_path / "LAM.csv")}}}
    return cfg, tmp_path


def run(cfg, tmp, lapse=True, day=1):
    hx.run_step3(cfg, {"fc1_name": "REF", "fc2_name": "LAM"}, {"lapse_rate_correction": lapse, "lapse_rate": -0.0065})
    return pd.read_parquet(tmp / "out" / f"{cfg['variable']}_REF_vs_LAM_day{day}.parquet").set_index("station_id")


def test_join_and_lapse_rate(case):
    d = run(*case)
    assert list(d.index) == ["1", "2"]                    # WOW, invalid ids and the distant station removed
    assert d.loc["1", "obs_value"] == pytest.approx(15.0)
    assert d.loc["1", "obs_height"] == 500                # station list elevation, not the report's 510
    assert d.loc["2", "obs_height"] == 100
    assert d.loc["1", "fc1_value"] == pytest.approx(290 - 273.15 - 0.0065 * (500 - 300))
    assert d.loc["1", "fc2_value"] == pytest.approx(291 - 273.15 - 0.0065 * (500 - 500))
    assert d.loc["1", "fc1_value_uncorrected"] == pytest.approx(290 - 273.15)
    assert d.loc["1", "valid_time"] == "2025070106"


def test_correction_off(case):
    d = run(*case, lapse=False)
    assert d.loc["1", "fc1_value"] == pytest.approx(290 - 273.15)


def test_missing_height_source_stops(case):
    cfg, tmp = case
    cfg["auxiliary_fields"].pop("model2")
    with pytest.raises(ValueError, match="no model height for LAM"):
        run(cfg, tmp)


def test_wow_can_be_kept(case):
    cfg, tmp = case
    cfg["read_data"]["harp_sqlite"]["exclude_wow"] = False
    assert str(WOW) in run(cfg, tmp, lapse=False).index


def test_tp24_units_and_window(tmp_path, monkeypatch):
    monkeypatch.setattr(hx, "grib_nearest", lambda p, la, lo: np.full(len(la), 1.0))
    acc = {6: 2.0, 24: 10.0, 30: 14.0}
    fctable(tmp_path / "fc", "REF", "Pcp", "m", [(1, l, 50, 10, 0, v / 1000) for l, v in acc.items()])
    fctable(tmp_path / "fc", "LAM", "Pcp", "kg m-2 s-1", [(1, l, 50, 10, 0, 2 * v) for l, v in acc.items()])
    obstable(tmp_path / "obs", [(1, 24, 50, 10, 0, 7.0), (1, 30, 50, 10, 0, 9.0)], "AccPcp24h")
    src = lambda m: {"name": m, "source": "harp_sqlite", "harp_sqlite": {"path": str(tmp_path / "fc")}}
    cfg = {"variable": "tp24", "start_date": "2025-07-01", "end_date": "2025-07-01", "steps": [24, 30],
           "read_data": {"forecast_model1": src("REF"), "forecast_model2": src("LAM"),
                         "harp_sqlite": {"obs_path": str(tmp_path / "obs")}},
           "extract_points": {"output_path": str(tmp_path / "out")}}
    assert tuple(run(cfg, tmp_path)[["fc1_value", "fc2_value", "obs_value"]].iloc[0]) == pytest.approx((10, 20, 7))
    assert tuple(run(cfg, tmp_path, day=2)[["fc1_value", "fc2_value", "obs_value"]].iloc[0]) == pytest.approx((12, 24, 9))


def test_unknown_units_stop(tmp_path):
    fctable(tmp_path, "REF", "T2m", "degF", [(1, 6, 50, 10, 0, 60.0)])
    with pytest.raises(ValueError, match="units"):
        hx.read_fctable(hx.fctable_file(tmp_path, "REF", "T2m", RUN), RUN, [6], "2t")


def test_hourly_complete_days(tmp_path, monkeypatch):
    """Hourly sampling keeps both models hourly and drops station days with a missing hour."""
    monkeypatch.setattr(hx, "grib_nearest", lambda p, la, lo: np.full(len(la), 1.0))
    rows = [(s, l, 50.0 + s, 10.0, 0.0, 280.0 + l % 24) for s in (1, 2) for l in range(1, 49)]
    for m in ("REF", "LAM"):
        fctable(tmp_path / "fc", m, "T2m", "K", rows)
    obstable(tmp_path / "obs", [r for r in rows if not (r[0] == 2 and r[1] == 15)], "T2m")
    src = lambda m: {"name": m, "source": "harp_sqlite", "harp_sqlite": {"path": str(tmp_path / "fc")}}
    cfg = {"variable": "mx2t", "start_date": "2025-07-01", "end_date": "2025-07-01",
           "forecast_days": [1, 2], "lead_time_frequency": 1,
           "read_data": {"forecast_model1": src("REF"), "forecast_model2": src("LAM"),
                         "harp_sqlite": {"obs_path": str(tmp_path / "obs"), "require_complete_days": True}},
           "extract_points": {"output_path": str(tmp_path / "out")}}
    d1, d2 = run(cfg, tmp_path, lapse=False), run(cfg, tmp_path, lapse=False, day=2)
    assert set(d1.index) == {"1"} and sorted(d1["step"]) == list(range(1, 25))
    assert set(d2.index) == {"1", "2"} and len(d2) == 48
    assert d1["fc1_value"].max() == pytest.approx(280 + 23 - 273.15)


def precip_table(root, rows):
    """rows: (SID, hour of 1 July, column, value)"""
    root.mkdir()
    c = sqlite3.connect(root / "OBSTABLE_2025.sqlite")
    cols = [v[0] for v in hx.OBS_PRECIP.values()]
    c.execute(f"CREATE TABLE SYNOP (valid_dttm REAL, SID REAL, lat REAL, lon REAL, elev REAL, {' REAL, '.join(cols)} REAL)")
    for s, h, col, v in rows:
        c.execute(f"INSERT INTO SYNOP (valid_dttm, SID, lat, lon, elev, {col}) VALUES (?,?,50,10,0,?)",
                  (ep(RUN + timedelta(hours=h)), s, v))
    c.commit()


def test_tp24_from_shorter_reports(tmp_path):
    rows = [(1, 24, "AccPcp24h", 7.0), (1, 12, "AccPcp12h", 1.0), (1, 24, "AccPcp12h", 1.0)]   # 24 h report first
    rows += [(2, h, "AccPcp12h", 4.0) for h in (12, 24)]
    rows += [(3, h, "AccPcp1h", 0.5) for h in range(1, 25)]
    rows += [(4, h, "AccPcp1h", 0.5) for h in range(1, 24)]                                     # one hour missing
    rows += [(5, h, "AccPcp6h", -0.1) for h in (6, 12, 18, 24)]                                 # trace
    rows += [(6, 24, "AccPcp24h", 999.9)]                                                       # missing-value code
    rows += [(7, h, "AccPcp12h", 9.0) for h in (0, 12)]                                         # other window
    precip_table(tmp_path / "obs", rows)
    o = hx.read_obs(tmp_path / "obs", RUN + timedelta(hours=24), "tp24").set_index("SID")
    assert o["obs_value"].to_dict() == pytest.approx({1: 7.0, 2: 8.0, 3: 12.0, 5: 0.0})
    assert o["source"].to_dict() == {1: 24, 2: 12, 3: 1, 5: 6}


def test_wind_spikes():
    f = lambda d: pd.DataFrame({"SID": list(d), "obs_value": list(d.values())})
    now = f({1: 92.0, 2: 38.6, 3: 20.0, 4: 30.0, 5: 30.0})
    kept, spikes = hx.drop_wind_spikes(now, f({1: 2.0, 2: 32.4, 3: 2.0, 5: 29.0}), f({1: 2.0, 2: 30.9, 3: 3.0, 5: 4.0}))
    assert list(spikes["SID"]) == [1]                      # storm (2, 5), < 25 m/s (3), no neighbour (4) are kept
    assert list(kept["SID"]) == [2, 3, 4, 5]


def test_heights_per_run_and_run_dates(case):
    cfg, tmp = case
    cfg["end_date"] = "2025-07-03"                            # the tables hold 1 July only
    cfg["read_data"]["harp_sqlite"]["run_dates"] = [20250701]
    pd.DataFrame({"date": ["20250701", "20250702", "20250701"], "SID": [1, 1, 2],
                  "model_height": [200, 900, 100]}).to_csv(tmp / "LAM.csv", index=False)
    d = run(cfg, tmp)
    assert set(d["date"]) == {"20250701"}
    assert d.loc["1", "fc2_height"] == 200 and d.loc["2", "fc2_height"] == 100
    assert d.loc["1", "fc2_value"] == pytest.approx(291 - 273.15 - 0.0065 * (500 - 200))
    cfg["read_data"]["harp_sqlite"]["run_dates"] = [20250801]
    with pytest.raises(ValueError, match="run_dates"):
        run(cfg, tmp)


def test_elevation_fallback_and_model1_position(case):
    """Without a station list elevation the observation one is used, except the code -99;
    a station at another position in the model 1 table is not paired."""
    cfg, tmp = case
    c = sqlite3.connect(hx.fctable_file(tmp / "fc", "LAM", "T2m", RUN))
    c.execute("UPDATE FC SET elev=NULL")
    c.commit()
    c = sqlite3.connect(tmp / "obs" / "OBSTABLE_2025.sqlite")
    c.execute("UPDATE SYNOP SET elev=-99 WHERE SID=2")
    c.commit()
    d = run(cfg, tmp)
    assert list(d.index) == ["1"] and d.loc["1", "obs_height"] == 510      # station 2 has no height
    c = sqlite3.connect(hx.fctable_file(tmp / "fc", "REF", "T2m", RUN))
    c.execute("UPDATE FC SET lat=lat+1 WHERE SID=1")
    c.commit()
    assert list(run(cfg, tmp, lapse=False).index) == ["2"]


def test_one_station_per_position():
    """Two ids at one position: the one with more steps is kept, the lowest id when equal."""
    rows = [(s, "20250701", la, 10.0, l) for s, la, n in ((7, 50.0, 3), (5, 50.0, 4), (9, 51.0, 2), (8, 51.0, 2), (4, 52.0, 1))
            for l in range(1, n + 1)]
    df = pd.DataFrame(rows, columns=["SID", "date", "lat", "lon", "step"])
    out = hx.one_station_per_position(df, pd.Series(1, index=df.index))
    assert out.groupby("SID").size().to_dict() == {4: 1, 5: 4, 8: 2}


def test_temperature_checks(case):
    """Isolated spikes and observations far from both forecasts are removed."""
    f = lambda v: pd.DataFrame({"SID": [1, 2, 3, 4], "obs_value": v})
    kept, sp = hx.drop_temp_spikes(f([30.0, 30.0, 5.0, 30.0]), f([19.0, 25.0, 16.0, 19.0]).iloc[:3], f([20.0, 20.0, 15.0, 20.0]))
    assert list(sp["SID"]) == [1, 3] and list(kept["SID"]) == [2, 4]      # 4 has one neighbour only
    cfg, tmp = case
    c = sqlite3.connect(tmp / "obs" / "OBSTABLE_2025.sqlite")
    c.execute("UPDATE SYNOP SET T2m=T2m+20 WHERE SID=1")
    c.commit()
    assert list(run(cfg, tmp).index) == ["2"]


def test_match_sample(tmp_path):
    """Only the (date, step, station) combinations of the other extraction are kept."""
    ref = pd.DataFrame({"date": ["20250701", "20250701", "20250702"], "step": [6, 12, 6], "station_id": ["1", "1", "2"]})
    ref.to_parquet(tmp_path / "mx2t_A_vs_B_day1.parquet")
    df = pd.DataFrame({"date": ["20250701", "20250701", "20250702"], "step": [6, 18, 6], "SID": [1, 1, 2]})
    out, absent = hx.match_sample(df, tmp_path)
    assert out.index.tolist() == [0, 2]
    assert absent == 1
    with pytest.raises(FileNotFoundError):
        hx.match_sample(df, tmp_path / "none")

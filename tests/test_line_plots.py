"""Tests for src/line_plots.py (score line plots in Step 9 and the standalone tool)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import line_plots as lp  # noqa: E402


@pytest.mark.parametrize("stem,expected", [
    ("scores_by_leadtime_10ff_12.0ms_flat", ("10ff", "12.0ms", "all", "flat")),
    ("scores_by_leadtime_tp24_30mm_DJF_hilly", ("tp24", "30mm", "DJF", "hilly")),
    ("scores_by_leadtime_2t_-5.0C_JJA", ("2t", "-5.0C", "JJA", None)),
    ("scores_by_leadtime_mx2t_99th_SON_complex", ("mx2t", "99th", "SON", "complex")),
    ("scores_by_leadtime_mx2t_DJF_flat", ("mx2t", None, "DJF", "flat")),
    ("scores_by_leadtime_aod500_0.5", ("aod500", "0.5", "all", None)),
])
def test_parse_filename(stem, expected):
    assert lp.parse_filename(Path(stem + ".csv")) == expected


def _blt(seed, ens=True):
    rng = np.random.default_rng(seed)
    d = {"forecast_day": np.arange(1, 6), "lead_time": np.arange(1, 6) * 24.0 - 9,
         "n_exceedances": rng.integers(10, 50, 5), "n_samples": np.full(5, 1000)}
    for s in (["twCRPS", "BSS", "tw_quantile_score"] if ens else ["ETS", "PSS", "POD", "FAR"]):
        d[f"{s}_fc1"], d[f"{s}_fc2"] = rng.random(5), rng.random(5)
        d[f"{s}_is_significant"] = rng.random(5) > 0.5
    return pd.DataFrame(d)


def _results(ens=True):
    return [{"season": s, "orog_type": o,
             "results": {"by_leadtime": _blt(10 * i + j, ens)}}
            for i, s in enumerate(["DJF", "JJA"]) for j, o in enumerate(["flat", "complex"])]


def test_csv_and_in_memory_paths_build_the_same_table(tmp_path):
    res = _results()
    for r in res:
        r["results"]["by_leadtime"].to_csv(
            tmp_path / f"scores_by_leadtime_mx2t_{r['season']}_{r['orog_type']}.csv", index=False)
    a = lp.load_csvs(tmp_path, "mx2t")
    b = lp.frame_from_results(res, "mx2t", None)
    key = ["_season", "_orog", "forecast_day"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False)
    assert set(lp.orog_sort(a["_orog"])) == {"flat", "complex"}
    assert lp.orog_sort(a["_orog"]) == ["flat", "complex"]


def test_default_scores_and_figure_count(tmp_path):
    df = lp.frame_from_results(_results(ens=True), "mx2t", None)
    assert lp.select_scores(df, None, "ensemble") == [
        "twCRPS", "BSS", "tw_quantile_score", "event_rate"]   # CRPSS absent -> skipped
    written = lp.make_line_plots(df, ["ifs", "aifs"], tmp_path, mode="ensemble", dpi=40)
    # 4 scores x (vs lead time + vs season)
    assert len(written) == 8 and all(p.exists() for p in written)
    assert lp.select_scores(df, "all") == lp.available_scores(df)


def test_run_from_results_respects_config(tmp_path):
    cfg = {"variable": "10ff", "mode": "deterministic",
           "threshold": {"method": "fixed", "fixed": {"value": 12.0}},
           "plot": {"dpi": 40, "line_plots": {"scores": ["ETS", "event_rate"]}}}
    res = [dict(r, season=None) for r in _results(ens=False)[:2]]
    written = lp.run_from_results(cfg, res, tmp_path, {"fc1_name": "a", "fc2_name": "b"})
    # one season only -> no score-vs-season figure
    assert sorted(p.name for p in written) == [
        "lines_vs_leadtime_ETS_10ff_12.0ms.png", "lines_vs_leadtime_event_rate_10ff_12.0ms.png"]
    cfg["plot"]["line_plots"]["enabled"] = False
    assert lp.run_from_results(cfg, res, tmp_path / "off", {}) == []


def test_forecast_event_rate_is_exact():
    N, O = 1000, 40
    hits, fa = 30, 25                       # 55 forecast events
    pod, pofd = hits / O, fa / (N - O)
    df = pd.DataFrame({"n_exceedances": [O], "n_samples": [N], "POD_fc1": [pod],
                       "PSS_fc1": [pod - pofd], "FAR_fc1": [fa / (hits + fa)]})
    assert lp._forecast_event_rate(df, "fc1").iloc[0] == pytest.approx(5.5)

"""Consistency tests for src/ens_scores.py (ensemble scores used by the scorecards)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ens_scores as es  # noqa: E402
from scores.continuous import tw_quantile_score  # noqa: E402
from scores.probability import crps_for_ensemble, tail_tw_crps_for_ensemble  # noqa: E402

RNG = np.random.default_rng(42)
N, M = 3000, 20


def _case(event_type):
    mu = RNG.normal(0, 1, N)
    fc = mu[:, None] + 0.8 * RNG.normal(size=(N, M))
    obs = mu + 0.8 * RNG.normal(size=N)
    q = 0.9 if event_type == "above" else 0.1
    thr = np.quantile(obs, q) + 0.2 * RNG.normal(size=N)  # per-station-like thresholds
    return fc, obs, thr


def _df(fc1, fc2, obs, thr):
    d = {f"fc1_member_{i}": fc1[:, i] for i in range(fc1.shape[1])}
    d.update({f"fc2_member_{i}": fc2[:, i] for i in range(fc2.shape[1])})
    d["obs_value"] = obs
    d["_obs_threshold"] = thr
    return pd.DataFrame(d)


def _twqs_lib(fc, obs, thr, alpha, event_type):
    t = xr.DataArray(thr, dims="sample")
    iw = (t, np.inf) if event_type == "above" else (-np.inf, t)
    q = xr.DataArray(fc, dims=["sample", "ensemble"]).quantile(alpha, dim="ensemble")
    return float(tw_quantile_score(q, xr.DataArray(obs, dims="sample"), alpha, interval_where_one=iw))


@pytest.mark.parametrize("event_type", ["above", "below"])
def test_twqs_per_case_matches_library(event_type):
    fc, obs, thr = _case(event_type)
    zeros = np.full_like(fc, np.median(obs))
    for alpha in es._TW_QS_ALPHAS[event_type]:
        name = f"tw_quantile_score_{es._alpha_label(alpha)}"
        d = es._per_case_score_diff(name, zeros, fc, obs, thr, event_type)
        expected = _twqs_lib(fc, obs, thr, alpha, event_type) - _twqs_lib(zeros, obs, thr, alpha, event_type)
        assert np.mean(d) == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("event_type", ["above", "below"])
def test_twqs_mean_is_mean_of_levels_in_all_paths(event_type):
    fc1, obs, thr = _case(event_type)
    fc2 = fc1 + 0.3
    df = _df(fc1, fc2, obs, thr)
    r1 = es.calculate_ensemble_scores(df, thr, event_type, ["tw_quantile_score"], "fc1")
    r2 = es.calculate_ensemble_scores(df, thr, event_type, ["tw_quantile_score"], "fc2")
    levels = [f"tw_quantile_score_{es._alpha_label(a)}" for a in es._TW_QS_ALPHAS[event_type]]
    assert r1["tw_quantile_score"] == pytest.approx(np.mean([r1[k] for k in levels]))
    # bootstrap per-case path tests the same quantity that is reported
    d = es._per_case_score_diff("tw_quantile_score", fc1, fc2, obs, thr, event_type)
    assert np.mean(d) == pytest.approx(r2["tw_quantile_score"] - r1["tw_quantile_score"], rel=1e-9)
    # full-resampling path as well
    f1 = xr.DataArray(fc1, dims=["sample", "ensemble"])
    o = xr.DataArray(obs, dims="sample")
    assert es._compute_single_score("tw_quantile_score", f1, o, thr, event_type) == \
        pytest.approx(r1["tw_quantile_score"])


def test_fair_crps_numpy_matches_library():
    fc, obs, _ = _case("above")
    lib = float(crps_for_ensemble(xr.DataArray(fc, dims=["sample", "ensemble"]),
                                  xr.DataArray(obs, dims="sample"),
                                  ensemble_member_dim="ensemble", method="fair"))
    assert es._fair_crps_numpy(fc, obs) == pytest.approx(lib, rel=1e-10)


@pytest.mark.parametrize("event_type", ["above", "below"])
def test_twcrps_per_station_matches_library_for_constant_threshold(event_type):
    fc, obs, _ = _case(event_type)
    T = float(np.quantile(obs, 0.9 if event_type == "above" else 0.1))
    thr = np.full(N, T)
    df = _df(fc, fc, obs, thr)
    r = es.calculate_ensemble_scores(df, thr, event_type, ["twCRPS"], "fc1")
    lib = float(tail_tw_crps_for_ensemble(
        xr.DataArray(fc, dims=["sample", "ensemble"]), xr.DataArray(obs, dims="sample"),
        ensemble_member_dim="ensemble", threshold=T,
        tail="upper" if event_type == "above" else "lower", method="fair"))
    assert r["twCRPS"] == pytest.approx(lib, rel=1e-10)
    comp = r["twCRPS_hits"] + r["twCRPS_misses"] + r["twCRPS_FA"]
    assert comp == pytest.approx(r["twCRPS"], rel=1e-9)
    assert r["twCRPS_accuracy"] - r["twCRPS_spread"] == pytest.approx(r["twCRPS"], rel=1e-9)


def test_spread_skill_ratio_is_one_for_perfect_ensemble():
    n, m = 200_000, 10
    mu = RNG.normal(0, 1, n)
    fc = mu[:, None] + RNG.normal(size=(n, m))
    obs = mu + RNG.normal(size=n)
    assert es._spread_skill_ratio(fc, obs) == pytest.approx(1.0, abs=0.01)


def test_selected_scores_follow_alpha_set_not_config_names():
    cfg = {"ensemble": ["twCRPS", "tw_quantile_score", "tw_quantile_score_q099",
                        "tw_quantile_score_q0995", "tw_quantile_score_q0999", "Brier"]}
    assert es._resolve_selected_scores(cfg, "above") == [
        "twCRPS", "tw_quantile_score", "tw_quantile_score_q090",
        "tw_quantile_score_q095", "tw_quantile_score_q098", "Brier"]
    cfg["tw_qs_alphas"] = {"above": [0.9], "below": [0.02, 0.05, 0.10]}
    assert es._resolve_selected_scores(cfg, "below")[1:5] == [
        "tw_quantile_score", "tw_quantile_score_q002", "tw_quantile_score_q005",
        "tw_quantile_score_q010"]


# ---------------------------------------------------------------------------
# Climatological references for BSS / CRPSS (Quaver: SS = 1 - mean(S)/mean(S_clim))
# ---------------------------------------------------------------------------

def test_quantile_crps_matches_library_ecdf():
    q = np.sort(RNG.normal(size=(500, 99)), axis=1)
    y = RNG.normal(size=500)
    lib = crps_for_ensemble(xr.DataArray(q, dims=["sample", "ensemble"]),
                            xr.DataArray(y, dims="sample"), ensemble_member_dim="ensemble",
                            method="ecdf", preserve_dims=["sample"]).values
    np.testing.assert_allclose(es._quantile_crps_per_case(q, y), lib, rtol=1e-10)


@pytest.mark.parametrize("event_type", ["above", "below"])
def test_bss_crpss_use_climatological_reference(event_type):
    fc1, obs, thr = _case(event_type)
    fc2 = fc1 + 0.3
    df = _df(fc1, fc2, obs, thr)
    df["_bss_pclim"] = 0.1
    clim = np.abs(RNG.normal(1.0, 0.2, N))
    clim[:7] = np.nan                                    # unmatched stations
    df["_crps_clim"] = clim
    r1 = es.calculate_ensemble_scores(df, thr, event_type, ["BSS", "CRPSS", "Brier"], "fc1")
    r2 = es.calculate_ensemble_scores(df, thr, event_type, ["BSS", "CRPSS", "Brier"], "fc2")
    o = (obs >= thr) if event_type == "above" else (obs <= thr)
    assert r1["BSS"] == pytest.approx(1 - r1["Brier"] / np.mean((0.1 - o) ** 2))
    ok = np.isfinite(clim)
    assert r1["CRPSS"] == pytest.approx(
        1 - np.mean(es._fair_crps_per_case(fc1[ok], obs[ok])) / np.mean(clim[ok]))
    # the bootstrap tests the same difference as reported
    for name in ("BSS", "CRPSS"):
        s1, s2, ref = es._skill_ratio_terms(name, df, [c for c in df if c.startswith("fc1_member_")],
                                            [c for c in df if c.startswith("fc2_member_")],
                                            thr, event_type)
        assert (s1.mean() - s2.mean()) / ref.mean() == pytest.approx(r2[name] - r1[name])
    df["date"] = np.repeat(np.arange(30), N // 30)
    sig, lo, hi = es.bootstrap_paired_significance(df, thr, event_type, "CRPSS", n_bootstrap=200)
    assert lo <= r2["CRPSS"] - r1["CRPSS"] <= hi


def test_local_clim_quantiles_same_station_as_threshold():
    import threshold as thr_mod
    root = Path(__file__).resolve().parents[1]
    cfg = {"threshold": {"method": "local_obs_climatology", "event_type": "above",
                         "local_obs_climatology": {"path": str(root / "obs_clim_local"),
                                                   "parameter": "mx2t", "percentile": 99}}}
    clim, _ = thr_mod._load_clim_file_for_month(str(root / "obs_clim_local"), "mx2t", 1, 2,
                                                20, "2005", "2024", 65)
    st = clim.dropna(subset=["q1", "q99"]).iloc[:5]
    # init 28 Jan + 120 h -> valid 2 Feb: the February file must be used
    df = pd.DataFrame({"lat": st["latitude"].astype(float).values + 0.01,
                       "lon": st["longitude"].astype(float).values,
                       "date": "20260128", "step": 120})
    q = thr_mod.local_clim_quantiles(cfg, df)
    np.testing.assert_allclose(q[:, -1], st["q99"].values, rtol=1e-6)
    np.testing.assert_allclose(q[:, 0], st["q1"].values, rtol=1e-6)
    t = thr_mod._compute_local_obs_climatology_threshold(cfg, df.assign(station_id=range(5)))
    np.testing.assert_allclose(t.values, q[:, -1], rtol=1e-6)

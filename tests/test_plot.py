"""Colours, days and titles of the scorecards."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import plot  # noqa: E402
import plot_paper  # noqa: E402

NAMES = {'fc1_name': 'REF', 'fc2_name': 'NEW'}


def _results(scores, days=(1, 3, 5), n=2):
    out = []
    for k in range(n):
        table = pd.DataFrame({'forecast_day': days, 'lead_time': [24 * d - 9 + k for d in days],
                              'n_exceedances': 10, 'threshold': 1.0 + k})
        for s, (a, b) in scores.items():
            table[f'{s}_fc1'], table[f'{s}_fc2'], table[f'{s}_diff'] = a, b, b - a
            table[f'{s}_is_significant'] = [True, np.nan, False][:len(days)]
        out.append({'orog_type': ['flat', 'hilly'][k], 'season': 'JJA', 'data': None,
                    'results': {'by_leadtime': table}, 'overall_scores': {}})
    return out


@pytest.mark.parametrize('score, fc1, fc2', [
    ('twCRPS', 1.0, 0.8), ('ETS', 0.3, 0.4), ('bias', -2.0, 0.5), ('FAR', 0.5, 0.4), ('BSS', 0.1, 0.2),
    ('spread_skill_ratio', 0.7, 0.9), ('tw_quantile_score_q097', 1.0, 0.9)])
def test_blue_when_model_2_is_better(score, fc1, fc2):
    for style in ('smooth', 'normal'):
        for a, b, blue in ((fc1, fc2, True), (fc2, fc1, False)):
            fig, ax = matplotlib.pyplot.subplots()
            image, _ = plot.draw_scorecard(ax, _results({score: (a, b)}), score, style=style)
            r, _, bl, _ = image.cmap(image.norm(image.get_array()[0, 0]))
            assert (bl > r) == blue, (score, style)
            matplotlib.pyplot.close(fig)


def test_significance_border_only_when_true():
    fig, ax = matplotlib.pyplot.subplots()
    plot.draw_scorecard(ax, _results({'ETS': (0.3, 0.4)}), 'ETS')
    assert len(ax.patches) == 2 + 1             # one significant day per condition + the frame
    assert not any('nan' in t.get_text() for t in ax.texts)
    matplotlib.pyplot.close(fig)


def test_days_of_lead_times_by_number_not_position():
    table = _results({'ETS': (0.3, 0.4)})[0]['results']['by_leadtime']
    kept = plot.restrict_days(table, {'filter': {'lead_times': [72, 120]}, 'forecast_days': [1, 3, 5]})
    assert kept['forecast_day'].tolist() == [3, 5]


def test_titles():
    config = {'threshold': {'method': 'local_obs_climatology', 'local_obs_climatology': {'percentile': 99}}}
    assert plot.threshold_title(config, 'tp24') == ' - p99 obs climatology (per station)'
    assert plot.threshold_title({'threshold': {'method': 'fixed', 'fixed': {'value': 30}}}, 'tp24') == ' - thr: 30.0mm'
    assert plot.models_title(NAMES) == 'NEW vs REF'


@pytest.mark.parametrize('style, n, expected', [
    ('smooth', 2, 'heatmap_smooth_twCRPS_10ff_REF_vs_NEW_all_conditions.png'),
    ('normal', 2, 'heatmap_twCRPS_10ff_REF_vs_NEW_all_conditions.png'),
    ('normal', 1, 'heatmap_twCRPS_10ff_REF_vs_NEW_flat.png')])
def test_step9_files(tmp_path, style, n, expected):
    results = _results({'twCRPS': (1.0, 0.8), 'tw_quantile_score_q095': (1., .9), 'tw_quantile_score_q098': (1., .9)}, n=n)
    config = {'variable': '10ff', 'mode': 'ensemble', 'plot': {'heatmap_style': style, 'dpi': 60},
              'threshold': {'method': 'fixed', 'fixed': {'value': 8}}}
    plot.run_step9(config, results, tmp_path, NAMES)
    assert (tmp_path / expected).exists()
    assert (tmp_path / 'heatmap_smooth_panel_10ff_REF_vs_NEW_all_conditions.png').exists() == (style == 'smooth')
    assert plot_paper.create_paper_heatmap(results, '10ff', tmp_path, NAMES, 'twCRPS', config=config)

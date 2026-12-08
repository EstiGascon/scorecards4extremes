#!/usr/bin/env python
"""
Line plots of scores from an existing results directory.
========================================================
Reads every ``scores_by_leadtime_*.csv`` written by Step 8 and draws, for each
score, both models as lines (no recomputation, no extracted data needed):

  lines_vs_leadtime_<score>_<tag>   score vs forecast day;
                                    rows = terrain class, columns = season
  lines_vs_season_<score>_<tag>     score vs season;
                                    rows = terrain class, columns = forecast day

The model2 marker is filled where the model2 - model1 difference is
significant and open otherwise. New pipeline runs draw the same figures in
Step 9 (plot.line_plots); this script re-plots results that already exist.
The plotting code lives in src/line_plots.py. Originally contributed on the
cams branch.

Usage
-----
    python diagnostics/verification/plot_score_lines.py <results_dir> \
        [--config cfg.yaml] [--variable mx2t] [--names ifs aifs] \
        [--scores twCRPS BSS ... | --scores all] [--season-days 1 3 5] \
        [--format png] [--dpi 150] [--outdir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import line_plots  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", type=Path)
    p.add_argument("--config", type=Path,
                   help="pipeline YAML (model names, variable, mode, area, lead_times, "
                        "plot.line_plots)")
    p.add_argument("--variable")
    p.add_argument("--names", nargs=2, metavar=("FC1", "FC2"))
    p.add_argument("--scores", nargs="+",
                   help="score names, or 'all' (default: short list for the mode)")
    p.add_argument("--season-days", nargs="+", type=int,
                   help="forecast days shown in the score-vs-season figure "
                        f"(default {line_plots.DEFAULT_SEASON_PLOT_DAYS})")
    p.add_argument("--format", default="png")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--outdir", type=Path)
    a = p.parse_args(argv)

    names, variable, area, mode, lead_times, lcfg = ["fc1", "fc2"], a.variable, None, None, None, {}
    if a.config:
        import yaml
        cfg = yaml.safe_load(a.config.read_text())
        rd = cfg.get("read_data", {})
        names = [rd.get("forecast_model1", {}).get("name", "fc1"),
                 rd.get("forecast_model2", {}).get("name", "fc2")]
        variable = variable or cfg.get("variable")
        mode = cfg.get("mode")
        area = (cfg.get("filter") or {}).get("area")
        lead_times = (cfg.get("filter") or {}).get("lead_times")
        lcfg = (cfg.get("plot") or {}).get("line_plots") or {}
    if a.names:
        names = list(a.names)

    df = line_plots.load_csvs(a.results_dir, variable, lead_times)
    if df.empty:
        sys.exit(f"No scores_by_leadtime_*.csv found in {a.results_dir}")

    outdir = a.outdir or a.results_dir / "line_plots"
    for (var, thr), g in df.groupby(["_var", "_thr"], dropna=False):
        print(f"{var} {'' if thr != thr else thr}: seasons={line_plots.season_sort(g['_season'])}, "
              f"terrain={line_plots.orog_sort(g['_orog'])}, "
              f"days={sorted(int(d) for d in g['forecast_day'].unique())}")
    written = line_plots.make_line_plots(
        df, names, outdir, scores=a.scores or lcfg.get("scores"), mode=mode, area=area,
        season_plot_days=a.season_days or lcfg.get("season_plot_days"),
        fmt=a.format, dpi=a.dpi)
    print(f"Wrote {len(written)} figures to {outdir}")


if __name__ == "__main__":
    main()

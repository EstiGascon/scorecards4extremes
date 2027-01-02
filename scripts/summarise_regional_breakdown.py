#!/usr/bin/env python
"""Summarise a regional breakdown (scripts/make_regional_breakdown.py) of one score.

For each terrain class and region: model scores, % difference as in the combined
grid ((fc2 - fc1) / fc1 for error scores; positive = model 2 worse), significance,
observed events, samples, and the region's share of the domain-wide difference
N_r (fc2_r - fc1_r) / (N (fc2 - fc1)) -- exact for mean scores such as twMAE,
whose domain value is the sample-weighted mean of the regional values. The last
row per terrain class re-aggregates the regions and should match the domain run.

With --plot, also draws the % differences as a grid in the style of the combined
twMAE grid (rows = domain and regions, columns = terrain class, black box =
significant, n = observed events) to results/_regional/<base>_by_region/scorecard_day<N>_<score>_grid.png.

Usage: python scripts/summarise_regional_breakdown.py <domain_config.yaml> [--score twMAE]
       [--region europe=<config.yaml>]  (a region already scored elsewhere)
       [--plot] [--limit 30] [--title "..."]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
REGION_LABELS = {"DOMAIN": None, "europe": "Europe", "north_america": "North America",
                 "asia": "Asia", "other": "Other"}
DOMAIN_LABELS = {"nh_extratropics": "NH extratropics"}


def plot_grid(out, cfg, score, base, limit, title):
    """Region x terrain grid of the % difference, via plot_combined_variables."""
    sys.path.insert(0, str(REPO / "scripts"))
    sys.path.insert(0, str(REPO / "src"))
    import matplotlib
    matplotlib.use("Agg")
    import plot_combined_variables as pcv
    dom_label = DOMAIN_LABELS.get(cfg["extract_points"].get("area"), "Domain")
    order = ["DOMAIN"] + [r for r in REGION_LABELS if r != "DOMAIN"] \
        + sorted(set(out["region"]) - set(REGION_LABELS) - {"sum of regions"})
    cols, pct, sig, nexc = [], [], [], []
    for region in order:
        for orog in dict.fromkeys(out["orog"]):
            r = out[(out["region"] == region) & (out["orog"] == orog)]
            if r.empty or "pct" not in r or pd.isna(r["pct"].iloc[0]):
                continue
            label = dom_label if region == "DOMAIN" else REGION_LABELS.get(region, region)
            cols.append({"label": label, "orog": orog})
            pct.append(float(r["pct"].iloc[0]))
            sig.append(bool(r["sig"].iloc[0]))
            nexc.append(int(r["n_events"].iloc[0]))
    out_dir = REPO / "results" / "_regional" / f"{base}_by_region"
    day = (cfg.get("forecast_days") or [""])[0]
    pcv._plot_single_score_grid({"title": title, "show_counts": True}, score, cols, pct, sig, nexc,
                                limit, day, out_dir)
    if title:   # add the title to the saved figures
        import matplotlib.pyplot as plt
        import textwrap
        img = plt.imread(out_dir / f"scorecard_day{day}_{score}_grid.png")
        w, h = img.shape[1] / 300, img.shape[0] / 300
        lines = textwrap.wrap(title, width=int(w * 9))
        top = 0.25 + 0.22 * len(lines)
        fig = plt.figure(figsize=(w, h + top))
        fig.text(0.5, 1 - (top / 2) / (h + top), "\n".join(lines), ha="center", va="center",
                 fontsize=11, linespacing=1.3)
        ax = fig.add_axes([0, 0, 1, h / (h + top)])
        ax.imshow(img); ax.axis("off")
        fig.savefig(out_dir / f"scorecard_day{day}_{score}_grid.png", dpi=300)
        plt.close(fig)
    out.to_csv(out_dir / f"regional_breakdown_{score}.csv", index=False)
    print(f"table written to {out_dir / f'regional_breakdown_{score}.csv'}")


def _csv(cfg_path, var, orog):
    cfg = yaml.safe_load(open(cfg_path))
    d = REPO / cfg["save"]["output_directory"]
    files = sorted(d.glob(f"scores_by_leadtime_{var}*_{orog}.csv"))
    return pd.read_csv(files[0]).iloc[0] if len(files) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain_config")
    ap.add_argument("--score", default="twMAE")
    ap.add_argument("--region", action="append", default=[], help="name=config.yaml")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--limit", type=float, default=30)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    dom = Path(args.domain_config)
    cfg = yaml.safe_load(dom.read_text())
    var, s = cfg["variable"], args.score
    base = dom.stem.removeprefix("config_")
    regions = {p.stem.split("__")[1]: p for p in sorted((REPO / "configs" / "_regional").glob(f"{base}__*.yaml"))}
    regions.update({k: Path(v) for k, v in (r.split("=", 1) for r in args.region)})
    rows = []
    for orog in cfg["filter"].get("orography_type") or ["all"]:
        tot = _csv(dom, var, orog)
        d_tot = tot["n_samples"] * (tot[f"{s}_fc2"] - tot[f"{s}_fc1"])
        agg = {"n": 0, "f1": 0.0, "f2": 0.0, "nexc": 0}
        for name, path in [*sorted(regions.items()), ("DOMAIN", dom)]:
            r = tot if name == "DOMAIN" else _csv(path, var, orog)
            if r is None:
                rows.append({"orog": orog, "region": name, "note": "not scored yet"})
                continue
            n = int(r["n_samples"])
            if name != "DOMAIN":
                agg["n"] += n
                agg["f1"] += n * r[f"{s}_fc1"]
                agg["f2"] += n * r[f"{s}_fc2"]
                agg["nexc"] += int(r["n_exceedances"])
            rows.append({"orog": orog, "region": name, f"{s}_ifs": r[f"{s}_fc1"], f"{s}_iekm": r[f"{s}_fc2"],
                         "pct": 100 * (r[f"{s}_fc2"] - r[f"{s}_fc1"]) / r[f"{s}_fc1"],
                         "sig": bool(r.get(f"{s}_is_significant", False)),
                         "n_events": int(r["n_exceedances"]), "n_samples": n,
                         "share_of_diff_pct": 100 * n * (r[f"{s}_fc2"] - r[f"{s}_fc1"]) / d_tot})
        if agg["n"]:
            f1, f2 = agg["f1"] / agg["n"], agg["f2"] / agg["n"]
            rows.append({"orog": orog, "region": "sum of regions", f"{s}_ifs": f1, f"{s}_iekm": f2,
                         "pct": 100 * (f2 - f1) / f1, "n_events": agg["nexc"], "n_samples": agg["n"]})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if args.plot:
        plot_grid(out, cfg, s, base, args.limit, args.title)


if __name__ == "__main__":
    main()

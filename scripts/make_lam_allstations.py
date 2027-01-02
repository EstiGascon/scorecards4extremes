#!/usr/bin/env python
"""Generate deterministic configs: the scorecards of the chain IFS -> Global DT -> LAM
(see plot_lam_summary.py) with all the stations: the coastal ones also for temperature and
precipitation, and the WOW citizen stations with the fixed thresholds.

Each config is the existing one with its own output directory (suffix _allstations) and:
  coastal : filter.remove_coastal_stations = false. The extractions contain the coastal
            stations, which are removed when scoring, so the extraction is the same.
  WOW     : read_data.harp_sqlite.exclude_wow = false and its own extraction (suffix _wow), for
            the fixed thresholds of 2t and 10 m wind of November 2024. The observation tables have
            no WOW stations for July 2025 and summer 2026, there is no climatology at the WOW
            stations for the p99 and p1 thresholds, and their precipitation has no 24 h totals
            (counter reset at 00 UTC: the report of that hour is always missing).
            The wind with WOW is only made to show the effect of these stations: they measure less than
            half of the wind of the standard stations nearby, so the figures use the wind without WOW.
Scorecards that do not change (10 m wind, except the fixed threshold of November 2024) are not
repeated: the wind configs already keep the coastal stations.

The WOW rows of the yearly observation table are slow to read one hour at a time, so the hours of
the long run are first copied to WORK/obstables_202411 with --copy-obs (all stations and columns).

Usage: python scripts/make_lam_allstations.py [--copy-obs]
       (after make_lam_vs_gdt_longrun.py, make_lam_heatwave_summer26.py and make_gdt_vs_ifs_lamset.py)
Writes configs/deterministic/config_<name of the existing config>_allstations.yaml
Run:   sbatch scripts/submit_job.sh <config>, job ids in configs/_lam_allstations_launch_jobids.txt.
       With WOW, the Global DT vs IFS configs need the HAR_v5 vs Global DT extraction (same sample).
       Figures: plot_lam_summary.py, plot_chain_slides.py, make_lam_results_pptx.py with --all-stations.
"""
import argparse
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from make_lam_vs_gdt_longrun import OBS, WORK
from plot_lam_summary import EXPERIMENTS, MODELS, OPTIONS, REPO, has_wow, result_dir

OBS_WOW = f"{WORK}/obstables_202411"


def copy_obs():
    """SYNOP rows from 31 October to 3 December 2024 (runs of November, 48 h), same table and index."""
    src = f"file:{OBS}/OBSTABLE_2024.sqlite?mode=ro&immutable=1"
    t0, t1 = (int(datetime(2024, m, d, tzinfo=timezone.utc).timestamp()) for m, d in ((10, 31), (12, 4)))
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:      # SQLite locks do not work well on NFS
        f = Path(tmp) / "OBSTABLE_2024.sqlite"
        con = sqlite3.connect(f"file:{f}", uri=True)
        con.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;")
        con.execute("ATTACH ? AS src", (src,))
        table, index = (con.execute("SELECT sql FROM src.sqlite_master WHERE name=?", (n,)).fetchone()[0] for n in ("SYNOP", "idx_synop_dt_sid"))
        con.execute(table)
        con.execute("INSERT INTO SYNOP SELECT * FROM src.SYNOP NOT INDEXED WHERE valid_dttm>=? AND valid_dttm<? ORDER BY valid_dttm, SID", (t0, t1))
        con.commit()
        con.execute(index)
        con.commit()
        print(con.execute("SELECT count(*), count(DISTINCT valid_dttm), sum(SID BETWEEN 4200000000 AND 4299999999) FROM SYNOP").fetchone(), "rows, hours, WOW rows")
        con.close()
        Path(OBS_WOW).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, f"{OBS_WOW}/{f.name}")
    print(f"{OBS_WOW}/OBSTABLE_2024.sqlite")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy-obs", action="store_true", help="copy the observations of November 2024 instead of writing the configs")
    if ap.parse_args().copy_obs:
        raise SystemExit(copy_obs())
    OPTIONS["wow_wind"] = True
    for exp, (_, rows) in EXPERIMENTS.items():
        for c, _ in rows:
            wow = has_wow(exp, c)
            if c.startswith("mx10ff") and not wow:
                continue
            for step, m in [("gdt", k) for k in (MODELS if exp == "heatwaveSummer26" else [None])] + [("lam", k) for k in MODELS]:
                name = result_dir(exp, c, step, m, all_stations=False).name
                cfg = yaml.safe_load((REPO / f"configs/deterministic/config_{name}.yaml").read_text())
                cfg["filter"]["remove_coastal_stations"] = False
                cfg["save"]["output_directory"] = f"./results/{name}_allstations"
                if wow:
                    h = cfg["read_data"]["harp_sqlite"]
                    h["exclude_wow"], h["obs_path"] = False, OBS_WOW
                    if "match_extraction" in h:
                        h["match_extraction"] += "_wow"
                    cfg["extract_points"]["output_path"] += "_wow"
                f = REPO / f"configs/deterministic/config_{name}_allstations.yaml"
                f.write_text("# Generated by scripts/make_lam_allstations.py -- edit the generator, not this file.\n"
                             f"# As config_{name}.yaml, with the coastal stations{' and the WOW stations' if wow else ''} included.\n" + yaml.safe_dump(cfg, sort_keys=False))
                print(f.relative_to(REPO))

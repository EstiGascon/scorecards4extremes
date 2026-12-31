#!/usr/bin/env python
"""Split a full-year extraction config into N date-range chunks for parallel
SLURM extraction, then (later) merge the results back together.

Rationale: quaver_extract.run_step3 processes dates strictly serially within
one job (per-date MARS/STVL retrieval). A single ~8-9 month job can exceed the
48h wall-clock limit. Splitting the date range into N independent chunks —
each writing to its own extraction directory — lets them run as N parallel
SLURM jobs, cutting wall-clock time by ~N (subject to instantaneous cluster
availability / MARS server rate limits).

Usage:
    # 1) Generate N chunk configs + submit them
    python scripts/chunk_extraction.py split <base_config.yaml> --n-chunks 4 --submit

    # 2) After all chunk jobs complete, merge the per-day parquet files into
    #    the base config's extract_points.output_path
    python scripts/chunk_extraction.py merge <base_config.yaml> --n-chunks 4
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import extraction_cache  # noqa: E402
CHUNK_CONFIG_DIR = REPO_ROOT / "configs" / "_chunks"


def _load(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def _chunk_date_ranges(start_date, end_date, n_chunks):
    dates = pd.date_range(start_date, end_date, freq="24h")
    n = len(dates)
    chunk_size = -(-n // n_chunks)  # ceil division
    ranges = []
    for i in range(n_chunks):
        lo = i * chunk_size
        hi = min((i + 1) * chunk_size, n)
        if lo >= n:
            break
        ranges.append((dates[lo].strftime("%Y-%m-%d"), dates[hi - 1].strftime("%Y-%m-%d")))
    return ranges


def cmd_split(args):
    base_config_path = Path(args.config)
    base_name = base_config_path.stem
    config = _load(base_config_path)

    start_date = args.resume_from or config["start_date"]
    ranges = _chunk_date_ranges(start_date, config["end_date"], args.n_chunks)
    print(f"Chunking period {start_date} -> {config['end_date']} "
          f"(base config spans {config['start_date']} -> {config['end_date']}): "
          f"{len(ranges)} chunk(s)")

    base_output_path = config["extract_points"]["output_path"]

    chunk_dir = CHUNK_CONFIG_DIR / base_name
    chunk_dir.mkdir(parents=True, exist_ok=True)

    chunk_config_paths = []
    for i, (chunk_start, chunk_end) in enumerate(ranges):
        chunk_config = dict(config)
        chunk_config["start_date"] = chunk_start
        chunk_config["end_date"] = chunk_end
        chunk_config["extraction_only"] = True
        chunk_config["extract_points"] = dict(config["extract_points"])
        chunk_config["extract_points"]["output_path"] = f"{base_output_path}_chunk{i}"

        chunk_config_path = chunk_dir / f"{base_name}_chunk{i}.yaml"
        with open(chunk_config_path, "w") as f:
            yaml.safe_dump(chunk_config, f, sort_keys=False)
        chunk_config_paths.append(chunk_config_path)
        print(f"  chunk{i}: {chunk_start} -> {chunk_end}  ->  {chunk_config_path}")

    if args.submit:
        job_ids = []
        for chunk_config_path in chunk_config_paths:
            result = subprocess.run(
                ["sbatch", str(REPO_ROOT / "scripts" / "submit_job_quaver.sh"), str(chunk_config_path)],
                cwd=REPO_ROOT, capture_output=True, text=True, check=True,
            )
            print(result.stdout.strip())
            job_id = result.stdout.strip().split()[-1]
            job_ids.append(job_id)
        jobs_file = chunk_dir / "job_ids.txt"
        jobs_file.write_text("\n".join(job_ids) + "\n")
        print(f"\nSubmitted {len(job_ids)} job(s): {', '.join(job_ids)}")
        print(f"Job IDs saved to {jobs_file}")


def cmd_merge(args):
    config = _load(args.config)
    name1 = config["read_data"]["forecast_model1"]["name"]
    name2 = config["read_data"]["forecast_model2"]["name"]
    base = f"{config['variable']}_{name1}_vs_{name2}" + ("_ens" if config.get("mode") == "ensemble" else "")
    output_path = Path(config["extract_points"]["output_path"])

    chunk_dirs = [Path(f"{output_path}_chunk{i}") for i in range(args.n_chunks)]
    files = {d: {int(p.stem.rsplit("_day", 1)[1]): p for p in d.glob(f"{base}_day*.parquet")} for d in chunk_dirs}
    empty = [str(d) for d in chunk_dirs if not files[d]]
    if empty:
        sys.exit("No extracted files in:\n  " + "\n  ".join(empty) + "\nNothing was merged.")
    days = sorted(set().union(*files.values()))
    absent = [f"{d} day {day}" for d in chunk_dirs for day in days if day not in files[d]]
    if absent:
        sys.exit("Forecast days missing in some chunks:\n  " + "\n  ".join(absent) + "\nNothing was merged.")

    # The same date in two chunks (chunks of an earlier split) would be counted twice
    dates = {d: set(pd.read_parquet(files[d][days[0]], columns=["date"])["date"].astype(str)) for d in chunk_dirs}
    for i, a in enumerate(chunk_dirs):
        for b in chunk_dirs[i + 1:]:
            if dates[a] & dates[b]:
                sys.exit(f"{a} and {b} have {len(dates[a] & dates[b])} dates in common. Nothing was merged.")

    stored = [extraction_cache.file_settings(files[d][days[0]]) for d in chunk_dirs]
    metadata = None
    if all(stored):
        for d, s in zip(chunk_dirs, stored):
            diff = extraction_cache.differences(stored[0]["settings"], s["settings"])
            if diff:
                sys.exit(f"{d} was extracted with other settings than {chunk_dirs[0]}:\n  " + "\n  ".join(diff))
        metadata = {"settings": stored[0]["settings"],
                    "dates": sorted(x for s in stored for x in s["dates"]),
                    "missing_dates": sorted(x for s in stored for x in s["missing_dates"])}

    output_path.mkdir(parents=True, exist_ok=True)
    for day in days:
        final = output_path / f"{base}_day{day}.parquet"
        rows = extraction_cache.merge_files([files[d][day] for d in chunk_dirs], final, metadata)
        print(f"  day {day}: {len(chunk_dirs)} chunks, {rows:,} rows -> {final}")
    print("The chunk folders are kept; remove them when the result has been checked.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("split", help="Generate + optionally submit N chunk configs")
    p_split.add_argument("config", help="Base full-year config yaml")
    p_split.add_argument("--n-chunks", type=int, default=4)
    p_split.add_argument("--submit", action="store_true", help="sbatch each chunk config immediately")
    p_split.add_argument("--resume-from", default=None,
                          help="Only the dates from this one to the end of the period")
    p_split.set_defaults(func=cmd_split)

    p_merge = sub.add_parser("merge", help="Merge completed chunk extraction outputs into the base output_path")
    p_merge.add_argument("config", help="Base full-year config yaml")
    p_merge.add_argument("--n-chunks", type=int, default=4)
    p_merge.set_defaults(func=cmd_merge)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())

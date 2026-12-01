"""Sanity checks on Data/Processed before anything is published to the website.

Exit code 1 (and a list of errors) blocks the commit and the website sync in the
weekly workflow; warnings are printed but do not block.

Checks:
  * every file the website reads exists and is not empty
  * the long score table has the expected columns and scores lie in 0..1000
  * the current season did not lose leagues or shrink sharply vs. last commit
  * frozen past seasons did not change size
  * warnings: duplicate player rows, many missing ages

Usage: python pipeline/validate_outputs.py [--baseline-ref HEAD]
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "Data" / "Processed"
LONG = "player_scores_all_seasons_long.csv"

WEB_FILES = [
    LONG,
    "player_scores_agg_by_player.csv",
    "squad_scores_all_seasons.csv",
    "player_market_values.csv",
    "player_sofa_metrics.csv",
]
REQUIRED_COLUMNS = ["Player", "Squad", "Comp", "Pos", "Age", "Min", "Season"]
SCORE_COLUMNS = ["OffScore_abs", "MidScore_abs", "DefScore_abs", "IntensityScore_abs", "GKScore_abs"]

MAX_SEASON_SHRINK = 0.15      # current season may not lose more than 15 % of rows
MAX_LEAGUE_SHRINK = 0.30      # nor any single league more than 30 %
MAX_FROZEN_CHANGE = 0.01      # past seasons are frozen: ±1 %
WARN_MISSING_AGE = 0.20
WARN_DUPLICATE_ROWS = 0.005


@dataclass
class Result:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _season_key(s: str) -> int:
    try:
        return int(str(s)[:4])
    except ValueError:
        return -1


def validate(current: pd.DataFrame, previous: pd.DataFrame | None, processed_dir: Path | None = None) -> Result:
    res = Result()

    if processed_dir is not None:
        for name in WEB_FILES:
            p = processed_dir / name
            if not p.exists() or p.stat().st_size == 0:
                res.errors.append(f"missing or empty: {name}")

    missing = [c for c in REQUIRED_COLUMNS if c not in current.columns]
    if missing:
        res.errors.append(f"{LONG}: missing columns {missing}")
        return res
    if current.empty:
        res.errors.append(f"{LONG}: no rows")
        return res

    for col in SCORE_COLUMNS:
        if col not in current.columns:
            continue
        vals = pd.to_numeric(current[col], errors="coerce").dropna()
        bad = vals[(vals < 0) | (vals > 1000)]
        if len(bad):
            res.errors.append(f"{col}: {len(bad)} values outside 0..1000 (e.g. {bad.iloc[0]:.1f})")

    seasons = sorted(current["Season"].dropna().unique(), key=_season_key)
    latest = seasons[-1]
    cur_latest = current[current["Season"] == latest]

    key = ["Player", "Squad", "Pos", "Season"]
    dup = int(current.duplicated(key).sum())
    if dup and dup / len(current) > WARN_DUPLICATE_ROWS:
        res.warnings.append(f"{dup} duplicate Player/Squad/Pos/Season rows")
    elif dup:
        res.warnings.append(f"{dup} duplicate Player/Squad/Pos/Season rows (namesakes at the same club?)")

    age_missing = cur_latest["Age"].isna().mean()
    if age_missing > WARN_MISSING_AGE:
        res.warnings.append(f"{latest}: age missing for {age_missing:.0%} of rows")

    if previous is None or previous.empty or "Season" not in previous.columns:
        res.warnings.append("no baseline to compare against; size checks skipped")
        return res

    prev_counts = previous.groupby("Season").size()
    cur_counts = current.groupby("Season").size()

    lost = sorted(set(prev_counts.index) - set(cur_counts.index), key=_season_key)
    if lost:
        res.errors.append(f"seasons disappeared: {lost}")

    prev_latest = sorted(prev_counts.index, key=_season_key)[-1]
    for season, n_prev in prev_counts.items():
        if season not in cur_counts:
            continue
        n_cur = int(cur_counts[season])
        if season in (latest, prev_latest):
            if n_cur < n_prev * (1 - MAX_SEASON_SHRINK):
                res.errors.append(f"{season}: rows dropped {n_prev} -> {n_cur}")
        elif abs(n_cur - n_prev) > n_prev * MAX_FROZEN_CHANGE:
            res.errors.append(f"{season} (frozen): rows changed {n_prev} -> {n_cur}")

    if latest == prev_latest:
        prev_l = previous[previous["Season"] == latest].groupby("Comp").size()
        cur_l = cur_latest.groupby("Comp").size()
        for comp, n_prev in prev_l.items():
            n_cur = int(cur_l.get(comp, 0))
            if n_cur == 0:
                res.errors.append(f"{latest}: league disappeared: {comp}")
            elif n_cur < n_prev * (1 - MAX_LEAGUE_SHRINK):
                res.errors.append(f"{latest}: {comp} rows dropped {n_prev} -> {n_cur}")
    return res


def load_baseline(ref: str) -> pd.DataFrame | None:
    rel = f"Data/Processed/{LONG}"
    try:
        blob = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=ROOT, check=True,
                              capture_output=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return pd.read_csv(io.BytesIO(blob), low_memory=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-ref", default="HEAD")
    ap.add_argument("--processed-dir", default=str(PROCESSED))
    args = ap.parse_args(argv)

    processed = Path(args.processed_dir)
    long_path = processed / LONG
    if not long_path.exists():
        print(f"[VALIDATE] ERROR: {long_path} not found")
        return 1
    current = pd.read_csv(long_path, low_memory=False)
    res = validate(current, load_baseline(args.baseline_ref), processed)

    lines = [f"Validation of {processed} ({len(current)} rows)"]
    lines += [f"ERROR: {e}" for e in res.errors]
    lines += [f"WARN:  {w}" for w in res.warnings]
    lines.append("RESULT: " + ("OK" if res.ok else "BLOCKED, nothing will be published"))
    print("\n".join(lines))

    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("### Data validation\n\n```\n" + "\n".join(lines) + "\n```\n")
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())

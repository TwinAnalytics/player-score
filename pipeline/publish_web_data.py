"""Copy the website CSVs from Data/Processed into the web repo's public/data.

Compared with a plain `cp` this
  * rounds floats (scores carry 15 decimals in the pipeline, 2 are plenty),
    which cuts the main score table by about a quarter, and
  * splits the Sofascore metrics into one file per season, so the player
    profile loads ~1–2 MB for the season shown instead of 9 MB.

Usage: python pipeline/publish_web_data.py /path/to/playerscore-web/public/data
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "Data" / "Processed"

ROUNDED = {  # file -> decimals
    "player_scores_all_seasons_long.csv": 2,
    "player_scores_agg_by_player.csv": 2,
    "squad_scores_all_seasons.csv": 2,
}
SOFA = "player_sofa_metrics.csv"
SOFA_DECIMALS = 3
COPIED = ["player_market_values.csv", "_last_update.txt"]
COPIED_GLOBS = ["player_shots-*.csv", "player_gk_shots-*.csv", "player_heat-*.csv"]


def _round(df: pd.DataFrame, decimals: int) -> pd.DataFrame:
    floats = df.select_dtypes("float").columns
    df[floats] = df[floats].round(decimals)
    return df


def publish(dest: Path, src: Path = PROCESSED) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    for name, dec in ROUNDED.items():
        df = _round(pd.read_csv(src / name, low_memory=False), dec)
        df.to_csv(dest / name, index=False)
        written.append(name)

    sofa = _round(pd.read_csv(src / SOFA, low_memory=False), SOFA_DECIMALS)
    for season, part in sofa.groupby("Season", sort=True):
        name = f"player_sofa_metrics-{season}.csv"
        part.to_csv(dest / name, index=False)
        written.append(name)
    # the old all-seasons file is no longer read by the site
    (dest / SOFA).unlink(missing_ok=True)

    for name in COPIED:
        if (src / name).exists():
            shutil.copy2(src / name, dest / name)
            written.append(name)
    for pattern in COPIED_GLOBS:
        for f in sorted(src.glob(pattern)):
            shutil.copy2(f, dest / f.name)
            written.append(f.name)
    return written


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for n in publish(Path(sys.argv[1])):
        print(f"[PUBLISH] {n}")

"""Exports and the Transfermarkt step used by the weekly Sofascore run.

Extracted from legacy/run_multi_season_pipeline.py so the weekly entry point no
longer imports the FBref-era runner (which moved to legacy/ and pulls in the
FBref scrapers at import time).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.multi_season import load_all_seasons, aggregate_player_scores
from src.squad import compute_squad_scores

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TM_RAW_DIR = (PROJECT_ROOT / "Data" / "Raw" / "Transfermarkt").resolve()
PROCESSED_DIR = (PROJECT_ROOT / "Data" / "Processed").resolve()


def _env_flag(name: str, default: bool = True) -> bool:
    v = os.getenv(name, "")
    if not v.strip():
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def export_multi_season_tables(processed_dir: Path = PROCESSED_DIR) -> None:
    """Write the long, per-player aggregate and squad tables the website reads."""
    df_all = load_all_seasons(processed_dir)
    if df_all.empty:
        print("[WARN] df_all is empty, skipping exports.")
        return

    out_long = processed_dir / "player_scores_all_seasons_long.csv"
    df_all.to_csv(out_long, index=False)
    print(f"[SAVE] {out_long}")

    df_agg = aggregate_player_scores(df_all)
    out_agg = processed_dir / "player_scores_agg_by_player.csv"
    df_agg.to_csv(out_agg, index=False)
    print(f"[SAVE] {out_agg}")

    df_squad = compute_squad_scores(df_all)
    out_squad = processed_dir / "squad_scores_all_seasons.csv"
    df_squad.to_csv(out_squad, index=False)
    print(f"[SAVE] {out_squad}")


def _load_player_universe(processed_dir: Path) -> pd.DataFrame:
    """Player universe (Player, Squad, Season) from the per-season score CSVs."""
    frames = []
    for f in sorted(processed_dir.glob("player_scores-*.csv")):
        try:
            frames.append(pd.read_csv(f, usecols=lambda c: c in ("Player", "Squad", "Season")))
        except Exception:  # noqa: BLE001
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_transfermarkt_block() -> None:
    """Download Transfermarkt market values and match them to our players."""
    if not _env_flag("SCRAPE_TRANSFERMARKT", True):
        print("[TM] SCRAPE_TRANSFERMARKT=false, skipping.")
        return

    from src.scraping_transfermarkt_values import run_pipeline as scrape_transfermarkt
    from src.match_transfermarkt import build_market_value_lookup

    print("=" * 80)
    print("Transfermarkt market value download + matching")
    print("=" * 80)

    try:
        scrape_transfermarkt(output_folder=TM_RAW_DIR)
    except Exception as e:  # noqa: BLE001
        print(f"[TM ERROR] Download failed: {e}")
        return

    universe = _load_player_universe(PROCESSED_DIR)
    if universe.empty:
        print("[TM WARN] No processed player data found. Matching skipped.")
        return

    try:
        build_market_value_lookup(TM_RAW_DIR, PROCESSED_DIR, universe)
    except Exception as e:  # noqa: BLE001
        print(f"[TM ERROR] Matching failed: {e}")

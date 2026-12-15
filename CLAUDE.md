# CLAUDE.md

Guidance for Claude Code and the agent team (see `AGENTS.md`) in this repository.

## Project

PlayerScore: transparent, role-aware football player scores (0–1000), live at
player-score.eu. Data comes from **Sofascore** (season stats, shots, heatmaps,
profiles) and **Transfermarkt** (market values). FBref was used until 2024/25;
those seasons are frozen and FBref is no longer scraped. The old Streamlit app
is replaced by the React website.

## Layout

- `pipeline/run_weekly_sofa.py` – weekly entry point (scrape → score → export)
- `pipeline/validate_outputs.py` – checks `Data/Processed` against the last commit; blocks publishing on errors
- `pipeline/publish_web_data.py` – copies website CSVs (rounded, Sofascore metrics split per season)
- `pipeline/tests/` – pytest: scoring formula/bands, validation, publish, entry-point imports
- `pipeline/src/` – active modules
  - `scraping_sofascore*.py`, `scraping_transfermarkt_values.py` – scrapers
  - `processing_sofa.py`, `pipeline_sofa.py` – season table in the FBref-era schema
  - `scoring_sofa.py` + `sofa_benchmarks.json` – weights, proxies, benchmarks
  - `scoring.py` – shared formula `compute_score_absolute`, bands `score_band_5`
  - `league_strength.py`, `squad.py`, `multi_season.py`, `similar_players.py`
  - `export_*_frontend.py` – lean CSVs for the website
  - `db_sync.py` – loads `Data/Processed` into Supabase Postgres, one table per CSV (`SUPABASE_DB_URL`)
  - `weekly_exports.py` – long/agg/squad exports + Transfermarkt step used by the weekly run
  - `scraping_fbref_*.py`, `fbref_browser.py`, `pipeline.py`, `processing.py` – FBref era, kept for reference
- `pipeline/legacy/` – Streamlit `app.py`, FBref multi-season runner, one-off generators
- `Data/Raw/` (not in git, on the runner a symlink to `~/playerscore-data/Raw`), `Data/Processed/` (committed)
- `frontend/` – separate repo `TwinAnalytics/playerscore-web` (React 19, Vite, Tailwind v4, Recharts) on Vercel; reads static CSVs from `public/data/`
- `project/`, `marketing/`, `notebooks/` – docs, content, side work

## Commands

```bash
source .venv/bin/activate
pip install -r pipeline/requirements.txt          # legacy tools: pipeline/legacy/requirements-legacy.txt
python pipeline/run_weekly_sofa.py      # env: DO_SCRAPE, DO_PROCESS, SOFA_DELAY, SCRAPE_TRANSFERMARKT
python -m pytest -q pipeline/tests
python pipeline/validate_outputs.py
python pipeline/src/db_sync.py --dry-run   # or no flag (load), --export-tableau (CSV to Drive)
cd pipeline && python -m src.scoring_sofa   # regenerate benchmarks
cd frontend && npm run dev | npm run build | npm run lint | npm test | npm run test:e2e
```

Python modules resolve the repo root with `Path(__file__).resolve().parents[2]`;
keep that depth when moving files.

## Scoring

`score = Σ(weight × min(feature / benchmark, 1)) / Σweights × 1000`.
Bands: Exceptional ≥900, World Class 750–899, Top Starter 400–749,
Solid Squad Player 200–399, Below Big-5 Level <200. Roles FW, Off_MF, MF,
Def_MF, DF plus GK (since 2025/26). Benchmarks are p95 of players with ≥1350
minutes over 2022/23–2024/25.

**Scoring weights and benchmarks change only with a ticket, a before/after
comparison and Stefan's OK.**

## CI/CD

`.github/workflows/playerscore-weekly-current-season.yml` runs Tuesday 09:00 UTC
on a self-hosted macOS runner (a late scheduled run is skipped if a run
already succeeded that week; Chrome opens minimized, `SOFA_WINDOW=normal` shows it): unit tests, the weekly pipeline, data validation,
writes `Data/Processed/_last_update.txt`, commits `Data/Processed`, then publishes
the website CSVs into `playerscore-web/public/data/` (Vercel deploys from there).
A failed run opens a `weekly-run-failed` issue. Runbook: `project/runbook-weekly-run.md`.
The website repo has its own CI (lint, unit tests, build with player-page prerender, Playwright smoke).

## Rules

- Work on branches and open pull requests; only Stefan merges to `main`.
- Never commit `.env` or keys. Secrets go in `.env` (template: `.env.example`).
- Never delete `Data/Raw` or the runner's `~/playerscore-data`.
- Nothing is posted or published without Stefan's approval.
- No personal name, address or contact details on the website (Stefan's decision, Dec 2026).

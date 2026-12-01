# PlayerScore

Transparent, role-aware football player scores (0–1000) for the Big-5 leagues
and 13 further leagues, updated every week. Live at **[player-score.eu](https://player-score.eu)**.

No ML black box: every score is a weighted sum of per-90 metrics against
published benchmarks, so every number can be traced back.

## How it works

```
Sofascore + Transfermarkt  (Playwright / Patchright scraping)
  → Data/Raw/                         raw season stats, shots, heatmaps, profiles
  → pipeline/src/processing_sofa.py   per-90 features, positions
  → pipeline/src/scoring_sofa.py      role scores 0–1000 + bands
  → Data/Processed/*.csv              scores, squads, market values, exports
  → frontend (separate repo)          React site on Vercel, reads the CSVs
```

A GitHub Actions workflow runs every **Tuesday 09:00 UTC** on a self-hosted
Mac, commits `Data/Processed/` and syncs the website data.

**Scores:** Offense, Midfield, Defense, Intensity and (since 2025/26) Goalkeeper.
Formula: `Σ(weight × min(metric / benchmark, 1)) / Σweights × 1000`.

| Score | Band |
|-------|------|
| ≥ 900 | Exceptional |
| 750–899 | World Class |
| 400–749 | Top Starter |
| 200–399 | Solid Squad Player |
| < 200 | Below Big-5 Level |

Seasons 2017/18–2024/25 were computed from FBref data and are frozen; from
2025/26 on everything comes from Sofascore.

## Folder overview

| Folder | What's in it |
|---|---|
| `pipeline/` | Data pipeline. `run_weekly_sofa.py` is the weekly entry point, modules in `src/` |
| `pipeline/legacy/` | FBref-era scripts and the old Streamlit app (not used by the weekly run) |
| `Data/` | `Raw/` (not in git), `Processed/` (published CSVs), `Exports/`, `Assets/club_crests/` |
| `frontend/` | Website, its own repo `TwinAnalytics/playerscore-web` (ignored here) |
| `docs/` | Static project page (GitHub Pages) |
| `notebooks/` | Exploratory notebooks (not in git) |
| `project/` | Concept, tickets, plans, briefs, architecture docs, archive |
| `marketing/` | LinkedIn posts, graphic scripts, visuals, videos, brand assets |
| `experiments/` | Side experiments, e.g. the API-Football explorer |

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r pipeline/requirements.txt
pip install playwright && python -m playwright install chromium
cp .env.example .env   # only needed for experiments/
python pipeline/run_weekly_sofa.py          # DO_SCRAPE=false to only reprocess
```

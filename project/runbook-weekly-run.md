# Runbook: weekly data run

The weekly run (`.github/workflows/playerscore-weekly-current-season.yml`) is the only
thing that keeps player-score.eu current. It depends on two things that can each stop it:
the self-hosted Mac runner and the Patchright/Chrome pass through Sofascore's Cloudflare
check. This page says how to notice a failure and what to do.

## How a failure shows up

- The workflow opens a GitHub issue labelled `weekly-run-failed` (or comments on the open
  one). GitHub sends that as an e-mail/app notification. Close the issue once a run passes.
- The website footer shows "Data updated <date>". Older than 8 days means a missed run.
- A run that finishes but whose data looks wrong stops at **Validate processed data**:
  nothing is committed or published, last week's data stays live, and the step summary
  lists what failed (missing files, scores outside 0–1000, a league or frozen season
  that changed size).

## Plan B by cause

| Cause | Symptom | What to do |
| --- | --- | --- |
| Mac asleep, offline or runner stopped | Job queued for hours, never starts | Wake the Mac, check `~/actions-runner` service (`./svc.sh status`), re-run via *Run workflow* |
| Runner lost mid-run | "runner lost communication" | Check power settings and the keep-awake step, re-run with `do_scrape=false` to publish what was scraped |
| Cloudflare blocks Sofascore (403) | Scrape steps fail, Big-5 stats missing | Update Chrome and `patchright` on the Mac, run once locally (`python pipeline/run_weekly_sofa.py`) to refresh the cookie, then re-run |
| Transfermarkt layout change | Warning in the log, market values unchanged | Non-blocking; fix `src/scraping_transfermarkt_values.py` when convenient |
| Validation blocks publish | Step summary shows ERROR lines | Look at the named file or league; if the change is real (e.g. a league added on purpose) publish manually with `python pipeline/publish_web_data.py <web repo>/public/data` |
| Vercel deploy blocked | Web repo got the commit, site unchanged | Commit author e-mail must match the GitHub account connected to Vercel |

## Running it without the Mac runner

Everything runs on any Mac or Linux machine with Chrome:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r pipeline/requirements.txt && pip install playwright && python -m playwright install chromium
python pipeline/run_weekly_sofa.py
python pipeline/validate_outputs.py
python pipeline/publish_web_data.py ../playerscore-web/public/data
```

Raw data lives only on the runner (`~/playerscore-data/Raw`, not in git). Back it up
regularly (e.g. Time Machine or a monthly `tar` to cloud storage): without it, shotmaps,
heatmaps and profiles of past seasons would have to be scraped again.

A GitHub-hosted runner is not an option today because Sofascore's Cloudflare check blocks
data-centre IPs; that is why the run is on a home Mac.

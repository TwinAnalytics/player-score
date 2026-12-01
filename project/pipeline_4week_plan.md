# PlayerScore → Club-Grade Data Pipeline + Market Map

**4-week plan to close the exact gap Hudl named:**
> "…continuing to build your familiarity with the broader competitive landscape and technical data pipelines for clubs will make your skill set even more formidable."

Two workstreams run in parallel:
- **A) Technical pipeline** — turn PlayerScore from a script into a proper end-to-end data pipeline (the "how data flows inside a club" story).
- **B) Market map** — a clear view of the football-data vendor landscape (the "competitive landscape" story).

Realistic budget: ~6–8h/week. Everything below builds on what you already have (PlayerScore, StatsBomb API, Python, SQL, Tableau, Databricks).

---

## Workstream A — Build a real pipeline

### Week 1 — Ingest + store
- Pull **StatsBomb open data** (free, no credentials) with `statsbombpy` — competitions, matches, lineups, events, 360 frames.
- Design a simple schema and load raw data into a database: **DuckDB** or **Postgres** locally (or **BigQuery** free tier).
- Wrap the pull in a parametrised Python script (competition + season as arguments).
- **Deliverable:** reproducible ingestion script + a database populated with StatsBomb open data.

### Week 2 — Transform + model
- Build a transformation layer (SQL views, or **dbt**) that turns raw events into per-90 metrics, xG aggregates and player-season tables — reuse your existing PlayerScore scoring logic, now database-backed.
- Add basic **data-quality checks** (row counts, null checks, duplicates). This mirrors Hudl's "fix data within 24h" quality mindset — good to mention.
- **Deliverable:** a modeled analytics layer + a short data-model doc.

### Week 3 — Multi-source integration + dashboard
- Add a **second data type**: **SkillCorner open tracking data**. Relate it to event data at match/player level (this is exactly what clubs do — event + tracking together).
- Build a **Tableau/Power BI** dashboard on the warehouse: player profiles, team comparison, one opposition-analysis view.
- **Deliverable:** an integrated event+tracking dataset + a published **Tableau Public** dashboard.

### Week 4 — Orchestration + write-up
- Add light **scheduling/orchestration** so it's a pipeline, not a one-off — reuse the **GitHub Actions** you already run for PlayerScore.
- Write a clear **README + architecture diagram**: source → database → transform → dashboard.
- **Deliverable:** polished repo + architecture diagram + a short LinkedIn/blog post describing it.

---

## Workstream B — Football data vendor landscape (≈2h/week)

Build a one-page comparison you can also use as interview prep. Cover, per vendor: data type, strengths, typical customer, business model.

- **Event data:** StatsBomb (Hudl), Opta / Stats Perform, Impect
- **Tracking data:** SkillCorner, Second Spectrum (Genius Sports), Signality
- **Physical / GPS:** Catapult, STATSports
- **Scouting / video:** Wyscout (Hudl), Driblab, Sportlogiq

Then:
- Note recent **M&A and positioning** (e.g. Hudl's StatsBomb & Wyscout acquisitions, Genius Sports / Second Spectrum). **Verify current details yourself** — that research *is* the exercise.
- Ask **2–3 club contacts** (your Hertha and Red Bull contacts) which tools they use and why. Turn answers into notes.
- **Deliverable:** a clean "Football Data Vendor Landscape" one-pager.

---

## Portfolio outcomes (what you'll have after 4 weeks)
1. A **GitHub repo**: club-grade pipeline (ingest → warehouse → transform → dashboard) with README + architecture diagram.
2. A **published Tableau dashboard**.
3. A **vendor-landscape one-pager**.
4. A **LinkedIn post** describing the build — visibility, networking, and it feeds your "building relationships in the German football-data scene" story.

## How to talk about it later
> "After my last process I built out an end-to-end pipeline: StatsBomb and SkillCorner data into a warehouse, transformed into an analytics layer, feeding a dashboard for opposition analysis. It gave me hands-on familiarity with the technical data pipelines clubs run, and a clear map of the vendor landscape."

That sentence answers, almost word for word, the two things Hudl said would make you "even more formidable" — ready for the future opening they mentioned (or Impect, Catapult, and co.).

---

## Key resources
- **StatsBomb open data:** github.com/statsbomb/open-data · `statsbombpy`
- **SkillCorner open data:** github.com/SkillCorner/opendata
- **Stack:** DuckDB / Postgres / BigQuery · dbt · Tableau Public / Power BI · GitHub Actions
- **Reading:** StatsBomb blog, Hudl blog, Stats Perform / Opta, Impect, SkillCorner blogs

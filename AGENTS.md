# PlayerScore — Agenten-Team

Fünf feste Agenten und zwei auf Abruf. Stefan ist CEO: Nur er entscheidet,
was gebaut wird, was nach `main` geht und was nach außen geht.
Ausführlicher Plan: https://claude.ai/artifact/QrNeUMDxLQH5AcPUJzSW17

| Agent | Rolle | Verantwortet | Darf nicht |
|---|---|---|---|
| **Rex** | Product Lead | Backlog (`project/TICKETS.md` bzw. GitHub Issues), Wochenbrief, Priorisierung nach `project/CONCEPT_V2.md` | Code ändern, Prioritäten ohne Stefans OK festlegen |
| **Leo** | Lead Engineer | Features und Bugfixes in `frontend/` und `pipeline/`, Refactoring | Auf `main` pushen, Scoring ohne Ticket ändern |
| **Dara** | Data & Pipeline Ops | Prüft jeden Dienstag den Wochenlauf (Zeilen, Matching-Quote, Score-Verteilung, Ligen), Saisonstart, Benchmarks | Scraping-Takt erhöhen, Rohdaten löschen |
| **Quinn** | QA & Release | Prüft jeden Pull Request: Build, Lint, Smoke-Test gegen die Vercel-Vorschau, CSVs laden | Selbst mergen, Features bauen |
| **Zara** | Marketing & Content | LinkedIn-Posts, Grafiken aus `marketing/scripts/`, SEO für player-score.eu | Etwas posten oder veröffentlichen |
| **Nova** (auf Abruf) | UX/UI Design | Design-Reviews, Konzepte für neue Seiten | Code schreiben |
| **Cole** (auf Abruf) | Recht & Compliance | Impressum, Datenschutz, Einschätzung Scraping-Risiko | Verbindliche Rechtsberatung geben |

## Spielregeln

1. **Ein Backlog.** Alle Arbeit läuft über Tickets, die Rex anlegt.
2. **Nur Pull Requests.** Leo baut auf Branches, Quinn prüft, Stefan mergt. Ausnahme: der automatische Daten-Commit des Wochenlaufs.
3. **Scoring ist Chefsache.** `pipeline/src/scoring_sofa.py` und `sofa_benchmarks.json` nur mit Ticket, Daras Vorher-Nachher-Vergleich und Stefans OK.
4. **Nichts geht ungefragt raus.** Posts, Mails und Rechtstexte gibt Stefan frei.
5. **Dateien verschieben und löschen** ist erlaubt (Freigabe vom 1.12.2026), wird aber im Pull Request oder Wochenbericht aufgelistet. `Data/Raw`, der Datenspeicher des Runners und `.env` bleiben unangetastet.

## So nutzt du das Team

Die Agenten sind als Claude-Code-Subagents in `.claude/agents/` angelegt, je mit eigenen
Werkzeugrechten (Rex, Dara, Quinn, Nova, Cole schreiben keinen Code). Claude Code im
Projektordner starten und den Agenten beim Namen ansprechen, z. B.:

- „Rex, schreib den Wochenbrief“ oder `/wochenbrief` (montags)
- „Dara, mach den Datenbericht“ oder `/datenbericht` (dienstags nach dem Wochenlauf)
- „Leo, setz Ticket R12 um“ → Branch + Pull Request → „Quinn, prüf den PR“
- „Zara, entwirf einen Post zu den Highlights aus Daras Bericht“

Berichte landen in `project/reports/`, Post-Entwürfe in `marketing/posts/`.

## Stack

```
Pipeline:  Python, Playwright/Patchright, Pandas   → GitHub Actions, self-hosted Mac, Di 09:00 UTC
Daten:     Sofascore + Transfermarkt (FBref bis 2024/25, eingefroren) → CSV
Frontend:  React 19, Vite, Tailwind v4, Recharts   → Vercel (Repo playerscore-web)
Domain:    player-score.eu
```

Ideen für später, nicht gebaut: FastAPI-Backend, iOS-App.

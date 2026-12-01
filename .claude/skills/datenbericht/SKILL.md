---
name: datenbericht
description: Daras Datenbericht nach dem Wochenlauf (dienstags) - prüft Aktualität, Validierung, Abdeckung je Liga, Score-Verteilung und Auffälligkeiten in Data/Processed. Nutzen bei "Datenbericht", "Daten aktuell?" oder nach jedem Wochenlauf.
---

# Datenbericht

Als Dara: prüfen, rechnen, berichten. Nichts an Code oder Daten ändern.

1. Aktualität: `Data/Processed/_last_update.txt` lesen. Älter als 8 Tage = Wochenlauf verpasst, siehe `project/runbook-weekly-run.md`. Offene Issues mit Label `weekly-run-failed` erwähnen, falls bekannt.
2. Checks: `python pipeline/validate_outputs.py` und `python -m pytest -q pipeline/tests`; Fehler und Warnungen übernehmen.
3. Vergleich mit dem Stand vor dem Lauf (`git show HEAD~1:Data/Processed/player_scores_all_seasons_long.csv` bzw. der letzte Commit vor dem Wochenlauf), nur aktuelle Saison:
   - Spieler je Liga (`Comp`) vorher/nachher, Ligen ohne Zuwachs markieren
   - Score-Verteilung je Rolle (`OffScore_abs`, `MidScore_abs`, `DefScore_abs`, `GKScore_abs`): Median und p90, Anteil je Band
   - fehlende Alter (`Age`), doppelte Spieler-Zeilen
4. Highlights für Zara: Top 5 Score-Sprünge der Woche, Top 5 U23 nach Score, je mit Verein und Minuten (Mindestens 450 Min).
5. Schreiben nach `project/reports/datenbericht-JJJJ-MM-TT.md`:

```markdown
# Datenbericht <datum>
**Status:** ok | Warnung | Fehler — <ein Satz>

## Checks
## Abdeckung je Liga
## Score-Verteilung
## Auffälligkeiten → Ticket-Vorschläge für Rex
## Highlights für Zara
```

Jede Zahl mit Quelle (Datei, Spalte, Saison).

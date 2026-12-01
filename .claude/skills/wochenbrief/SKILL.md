---
name: wochenbrief
description: Rex' Wochenbrief für Stefan (montags) - was erledigt ist, was blockiert, Vorschlag für die Top 3 der Woche. Nutzen bei "Wochenbrief", "Was steht diese Woche an?" oder montags zum Start.
---

# Wochenbrief

Schreibe als Rex einen Brief, den Stefan in 5 Minuten liest und freigibt.

1. Sammeln:
   - `git log --since="8 days ago" --oneline` im Haupt-Repo und in `frontend/`
   - offene und erledigte Tickets in `project/TICKETS.md`
   - neuester Bericht in `project/reports/datenbericht-*.md`
   - Entwürfe in `marketing/posts/` mit Status `Entwurf`
2. Schreiben nach `project/reports/wochenbrief-JJJJ-MM-TT.md`:

```markdown
# Wochenbrief KW <nr> (<datum>)

## Erledigt
- <ticket>: <ein Satz> (PR/Commit)

## Blockiert oder wartet auf Stefan
- <was>, <wer wartet>, <was Stefan tun muss>

## Daten
- Wochenlauf: <ok/fehlgeschlagen>, <Datum aus _last_update.txt>, <1-2 Auffälligkeiten aus Daras Bericht>

## Vorschlag Top 3 für diese Woche
1. <ticket> – <warum jetzt> – Besitzer: <agent> – Aufwand S/M/L
2. ...
3. ...

## Zur Freigabe
- [ ] Top 3 freigeben
- [ ] <Entwurf / Scoring-Änderung / sonstige Entscheidung>
```

3. Höchstens eine Seite. Keine Prioritäten als freigegeben markieren, bevor Stefan zugestimmt hat.

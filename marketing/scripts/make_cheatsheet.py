# -*- coding: utf-8 -*-
"""One-page PlayerScore cheat sheet: Hidden Gems, Talent Tracker, Transfer Intel."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

# Brand palette
BG      = HexColor("#0D1117")
CARD    = HexColor("#161B22")
ACCENT  = HexColor("#00B8A9")
TEXT    = HexColor("#F9FAFB")
MUTED   = HexColor("#94A3B8")
BORDER  = HexColor("#21262D")
GREEN   = HexColor("#22c55e")
RED     = HexColor("#FF453A")
BLUE    = HexColor("#3b82f6")
PURPLE  = HexColor("#a855f7")
YELLOW  = HexColor("#eab308")
CODEBG  = HexColor("#0A1A2F")

W, H = A4
from pathlib import Path
OUT = str(Path(__file__).resolve().parents[1] / "brand" / "PlayerScore_CheatSheet.pdf")
c = canvas.Canvas(OUT, pagesize=A4)

# Background
c.setFillColor(BG)
c.rect(0, 0, W, H, fill=1, stroke=0)

MX = 14 * mm          # page margin
y = H - 16 * mm

# ---- Header ----
c.setFillColor(ACCENT)
c.circle(MX + 3*mm, y + 1*mm, 3*mm, fill=1, stroke=0)
c.setFillColor(TEXT)
c.setFont("Helvetica-Bold", 19)
c.drawString(MX + 9*mm, y - 1*mm, "PlayerScore — Scouting Cheat Sheet")
c.setFillColor(MUTED)
c.setFont("Helvetica", 8.5)
c.drawString(MX + 9*mm, y - 6.5*mm, "Drei Tools, drei Fragen: Preis-Leistung  ·  Entwicklung  ·  Transfer-Signale     player-score.eu")
y -= 13*mm

# Divider
c.setStrokeColor(BORDER); c.setLineWidth(0.8)
c.line(MX, y, W - MX, y)
y -= 5*mm

def card(title, accent, subtitle, height):
    """Draw a card container, return inner content top-y."""
    global y
    x0, x1 = MX, W - MX
    top = y
    bot = y - height
    c.setFillColor(CARD)
    c.roundRect(x0, bot, x1 - x0, height, 4, fill=1, stroke=0)
    # accent left bar
    c.setFillColor(accent)
    c.roundRect(x0, bot, 2.4*mm, height, 1.2, fill=1, stroke=0)
    # title
    c.setFillColor(accent)
    c.setFont("Helvetica-Bold", 12.5)
    c.drawString(x0 + 7*mm, top - 7*mm, title)
    c.setFillColor(MUTED)
    c.setFont("Helvetica-Oblique", 8)
    c.drawString(x0 + 7*mm, top - 11.5*mm, subtitle)
    y = bot - 4*mm
    return top

def line(tx, label, label_col, text, ty, lx=MX + 7*mm):
    c.setFillColor(label_col)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(lx, ty, label)
    c.setFillColor(TEXT)
    c.setFont("Helvetica", 8.5)
    c.drawString(lx + tx, ty, text)

def code(text, ty, lx=MX + 7*mm, w=None):
    if w is None:
        w = W - MX - lx - 3*mm
    c.setFillColor(CODEBG)
    c.roundRect(lx, ty - 1.5*mm, w, 5.2*mm, 2, fill=1, stroke=0)
    c.setFillColor(ACCENT)
    c.setFont("Courier-Bold", 8.3)
    c.drawString(lx + 2.5*mm, ty + 0.4*mm, text)

# ================= HIDDEN GEMS =================
top = card("Hidden Gems", GREEN, "Frage: Wer liefert die meiste Leistung pro Euro?", 41*mm)
ty = top - 16*mm
line(20*mm, "Kennzahl", GREEN, "GemScore (0–10) — Perzentil des Preis-Leistungs-Verhaeltnisses", ty)
ty -= 6.5*mm
code("VFM = Score / Marktwert(Mio)      GemScore = Perzentil(VFM) / 10", ty)
ty -= 7*mm
line(20*mm, "Filter", GREEN, "Saison, Position, Liga, Score-Min, Marktwert-Range, Alter, Min 90s", ty)
ty -= 5.5*mm
line(20*mm, "Liest sich", GREEN, "9.8 = preiswerter als ~98% der Auswahl = unterbewertet", ty)
ty -= 5.5*mm
c.setFillColor(MUTED); c.setFont("Helvetica-Oblique", 7.8)
c.drawString(MX + 7*mm, ty, "Marktwert Pflicht (sonst raus). Relativ zur Filterauswahl. Alter egal.")

# ================= TALENT TRACKER =================
top = card("Talent Tracker", BLUE, "Frage: Wer entwickelt sich nach oben?", 44*mm)
ty = top - 16*mm
line(20*mm, "Kennzahlen", BLUE, "vs Prior (Momentum) · Growth/yr (Trend) · AAP (Alters-Perzentil)", ty)
ty -= 6.5*mm
code("vs Prior = Score - Vorsaison      Growth/yr = (letzt - erst) / Jahre", ty)
ty -= 7*mm
line(20*mm, "Filter", BLUE, "Max Age U21/U23/U25, Position, Min 90s — nur aktuelle Saison", ty)
ty -= 5.5*mm
line(20*mm, "Tabs", BLUE, "All Talents  /  Breakout +100 (Score-Sprung >= 100 zur Vorsaison)", ty)
ty -= 5.5*mm
line(20*mm, "AAP", BLUE, "'Top X% U20' — Vergleich nur mit gleichaltrigen, gleicher Position", ty)
ty -= 5.5*mm
c.setFillColor(MUTED); c.setFont("Helvetica-Oblique", 7.8)
c.drawString(MX + 7*mm, ty, "Braucht mehrere Saisons. Marktwert egal. Alter ist zentral.")

# ================= TRANSFER INTEL =================
top = card("Transfer Intelligence", ACCENT, "Frage: Welche Transfer-Anlaesse gibt es diese Saison? (Top 10 je Panel)", 50*mm)
ty = top - 15.5*mm
# three sub-signals
line(24*mm, "Undervalue", GREEN, "uv = MarktwertRang - ScoreRang   (hoch + = Markt unterschaetzt)", ty, lx=MX + 7*mm)
ty -= 6*mm
line(24*mm, "Exit Risk", RED, "0–100 Risiko: >=30J & Score faellt (+30), <14x90 (+25),", ty, lx=MX + 7*mm)
ty -= 4.6*mm
c.setFillColor(TEXT); c.setFont("Helvetica", 8.5)
c.drawString(MX + 31*mm, ty, "Marktwert -20% (+25), Score-Einbruch <-50 (+20)  ·  Anzeige ab 40")
ty -= 6*mm
line(24*mm, "Breakthrough", BLUE, "bt = delta / erwartet   erwartet: <21=60 <24=40 <27=20 sonst 10", ty, lx=MX + 7*mm)
ty -= 4.6*mm
c.setFillColor(MUTED); c.setFont("Helvetica", 8)
c.drawString(MX + 31*mm, ty, "Score-Sprung >=80; altersnormiert -> aelterer Aufsteiger rankt hoeher")
ty -= 6.5*mm
c.setFillColor(MUTED); c.setFont("Helvetica-Oblique", 7.8)
c.drawString(MX + 7*mm, ty, "Schwellen sind handgesetzte Heuristiken — Signale, keine Wahrheiten.")

# ---- Footer: Perzentil vs Score ----
y -= 1*mm
c.setStrokeColor(BORDER); c.setLineWidth(0.8)
c.line(MX, y, W - MX, y)
y -= 5*mm
c.setFillColor(YELLOW); c.setFont("Helvetica-Bold", 8.5)
c.drawString(MX, y, "Perzentil  vs  Score:")
c.setFillColor(TEXT); c.setFont("Helvetica", 8.2)
c.drawString(MX + 30*mm, y, "Perzentil = Rang relativ zur Gruppe (aendert sich mit Filter).")
y -= 4.6*mm
c.drawString(MX + 30*mm, y, "PlayerScore 0–1000 = absolut, jede Metrik vs. festem Benchmark = p95 der Big-5-Ligen, gekappt bei 1.0.")

# bottom strip
c.setFillColor(MUTED); c.setFont("Helvetica", 7)
c.drawRightString(W - MX, 10*mm, "PlayerScore · transparentes, rollen-adjustiertes Scoring · player-score.eu")

c.showPage()
c.save()
print("written", OUT)

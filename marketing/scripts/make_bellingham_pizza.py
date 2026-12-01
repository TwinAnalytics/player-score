"""Render a two-pizza (radar) Bellingham comparison graphic as a crisp 2x PNG.

Each pizza has the 16 PlayerScore sofa dimensions, grouped and coloured exactly
like the app (Possession / Attacking / Defending), radius = percentile. The two
different shapes are the point: Jobe leans defensive (green), Jude attacking
(blue). Percentiles are the verified MID-peer values, 2026-27, 900+ min.
"""
import base64
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "visuals"  # marketing/visuals
LOGO = HERE.parent / "brand" / "official_player_score_logo.png"
OUT = HERE / "Bellingham_v5_pizza.png"
BLUE, PURPLE, BG = "#0A84FF", "#BF5AF2", "#111113"
G = {"Possession": "#64D2FF", "Attacking": "#0A84FF", "Defending": "#30D158"}
LOGO_B64 = base64.b64encode(LOGO.read_bytes()).decode()

# (label, group) in display order, then per-player percentiles
DIMS = [
    ("Dribbles", "Possession"), ("Pass Cmp%", "Possession"), ("Final 3rd", "Possession"),
    ("Long Balls", "Possession"), ("Touches", "Possession"),
    ("Goals", "Attacking"), ("Assists", "Attacking"), ("Shots on T.", "Attacking"),
    ("Key Passes", "Attacking"), ("Big Chances", "Attacking"),
    ("Tackles Won", "Defending"), ("Interceptions", "Defending"), ("Clearances", "Defending"),
    ("Recoveries", "Defending"), ("Aerials Won", "Defending"), ("Ground Duels", "Defending"),
]
JOBE = [46, 40, 33, 22, 52, 30, 89, 42, 60, 71, 85, 97, 84, 75, 70, 45]
JUDE = [98, 80, 78, 79, 68, 91, 90, 94, 89, 89, 81, 52, 20, 78, 51, 100]

CX = CY = 250.0
R = 140.0
STEP = 2 * math.pi / 16
PAD = math.radians(0.8)
# Minimum radius for a number badge so the 16 badges never pile up / overlap
# at the centre (2*pi*r/16 must stay wider than a badge).
BADGE_MIN_R = 76.0


def pt(theta, r):
    return CX + r * math.sin(theta), CY - r * math.cos(theta)


def pizza_svg(values):
    parts = [f'<svg viewBox="-46 0 592 500" xmlns="http://www.w3.org/2000/svg">']
    # grid rings
    for frac in (0.25, 0.5, 0.75, 1.0):
        parts.append(f'<circle cx="{CX}" cy="{CY}" r="{R*frac:.1f}" fill="none" '
                     f'stroke="#2A2A30" stroke-width="1" '
                     f'{"stroke-dasharray=\"3 4\"" if frac < 1 else ""}/>')
    # wedges
    for i, ((label, grp), v) in enumerate(zip(DIMS, values)):
        t0, t1 = i * STEP + PAD, (i + 1) * STEP - PAD
        r = max(R * v / 100.0, 4)
        x0, y0 = pt(t0, r)
        x1, y1 = pt(t1, r)
        col = G[grp]
        # faint full-size ghost wedge for the 100 ceiling
        gx0, gy0 = pt(t0, R)
        gx1, gy1 = pt(t1, R)
        parts.append(f'<path d="M{CX},{CY} L{gx0:.1f},{gy0:.1f} A{R},{R} 0 0 1 {gx1:.1f},{gy1:.1f} Z" '
                     f'fill="{col}" fill-opacity="0.06"/>')
        parts.append(f'<path d="M{CX},{CY} L{x0:.1f},{y0:.1f} A{r:.1f},{r:.1f} 0 0 1 {x1:.1f},{y1:.1f} Z" '
                     f'fill="{col}" fill-opacity="0.9"/>')
        # number badge: at the wedge tip when there is room, otherwise pushed
        # out to a fixed ring so the 16 badges never overlap near the centre.
        tm = (t0 + t1) / 2
        br = max(r - 16, BADGE_MIN_R)
        bx, by = pt(tm, br)
        parts.append(f'<rect x="{bx-14:.1f}" y="{by-11:.1f}" width="28" height="21" rx="6" '
                     f'fill="#0C0C0E" fill-opacity="0.85"/>')
        parts.append(f'<text x="{bx:.1f}" y="{by+5:.1f}" text-anchor="middle" '
                     f'font-size="13.5" font-weight="800" fill="#F9FAFB">{v}</text>')
        # label outside
        lx, ly = pt(tm, R + 24)
        s = math.sin(tm)
        anchor = "middle" if abs(s) < 0.35 else ("start" if s > 0 else "end")
        words = label.split(" ")
        if len(label) > 9 and len(words) > 1:
            mid = len(words) // 2
            l1, l2 = " ".join(words[:mid]), " ".join(words[mid:])
            parts.append(f'<text x="{lx:.1f}" y="{ly-6:.1f}" text-anchor="{anchor}" '
                         f'font-size="13.5" font-weight="600" fill="#AEB4BE">{l1}'
                         f'<tspan x="{lx:.1f}" dy="16">{l2}</tspan></text>')
        else:
            parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                         f'font-size="13.5" font-weight="600" fill="#AEB4BE">{label}</text>')
    parts.append("</svg>")
    return "".join(parts)


legend = "".join(
    f'<span style="display:inline-flex;align-items:center;gap:8px;margin-right:26px">'
    f'<span style="width:12px;height:12px;border-radius:3px;background:{c}"></span>{n}</span>'
    for n, c in G.items())

HTML = f"""<!doctype html><html><head><meta charset="utf-8"><style>
 *{{margin:0;padding:0;box-sizing:border-box;}}
 html,body{{width:1200px;height:1200px;}}
 body{{background:{BG};color:#F9FAFB;font-family:-apple-system,'Segoe UI',Inter,Roboto,sans-serif;
  -webkit-font-smoothing:antialiased;padding:80px 80px 64px;display:flex;flex-direction:column;}}
 .kicker{{font-size:19px;letter-spacing:.22em;font-weight:700;color:#6B7280;text-transform:uppercase;}}
 h1{{font-size:50px;line-height:1.1;font-weight:800;margin-top:16px;letter-spacing:-.015em;max-width:1000px;}}
 .legend{{margin-top:20px;font-size:18px;font-weight:600;color:#C7CBD1;}}
 .pair{{display:flex;gap:24px;margin-top:22px;flex:1;align-items:center;}}
 .pz{{flex:1;display:flex;flex-direction:column;align-items:center;}}
 .pzHead{{display:flex;align-items:baseline;gap:12px;}}
 .pzName{{font-size:28px;font-weight:700;}}
 .pzScore{{font-size:28px;font-weight:800;}}
 .pzTeam{{font-size:17px;color:#9CA3AF;margin-top:2px;margin-bottom:2px;}}
 .pz svg{{width:545px;height:auto;margin-top:10px;overflow:visible;}}
 .foot{{margin-top:auto;display:flex;align-items:center;justify-content:space-between;padding-top:20px;}}
 .note{{font-size:16px;color:#6B7280;line-height:1.5;max-width:640px;}}
 .foot img{{height:104px;width:104px;}}
</style></head><body>
 <div class="kicker">Double pivot &middot; 2026&#8209;27</div>
 <h1>Same position, opposite shapes</h1>
 <div class="legend">{legend}</div>
 <div class="pair">
  <div class="pz">
    <div class="pzHead"><span class="pzName">Jobe Bellingham</span>
      <span class="pzScore" style="color:{BLUE}">642</span></div>
    <div class="pzTeam">Dortmund &middot; Top Starter</div>
    {pizza_svg(JOBE)}
  </div>
  <div class="pz">
    <div class="pzHead"><span class="pzName">Jude Bellingham</span>
      <span class="pzScore" style="color:{PURPLE}">901</span></div>
    <div class="pzTeam">Real Madrid &middot; Exceptional</div>
    {pizza_svg(JUDE)}
  </div>
 </div>
 <div class="foot">
   <div class="note">Each wedge is a percentile vs 2026&#8209;27 top&#8209;division midfielders (900+ min).<br>
     Longer wedge = better. Jobe fills the green, Jude fills the blue.</div>
   <img src="data:image/png;base64,{LOGO_B64}" alt="PlayerScore"></div>
</body></html>"""

html_path = HERE / "_bg_pizza.html"
html_path.write_text(HTML, encoding="utf-8")

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    from patchright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1200, "height": 1200}, device_scale_factor=2)
    pg.goto(html_path.as_uri())
    pg.wait_for_timeout(350)
    pg.screenshot(path=str(OUT), clip={"x": 0, "y": 0, "width": 1200, "height": 1200})
    b.close()
print("wrote", OUT)

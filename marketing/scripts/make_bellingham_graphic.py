"""Render the Bellingham double-pivot LinkedIn graphic to a crisp 2x PNG.

Minimalist butterfly/diverging bar chart: Jobe (blue) left, Jude (purple) right.
Percentiles are the exact PlayerScore sofa-pizza values (MID peers, 2026-27,
900+ min), already verified against the live compare page.
"""
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "visuals"  # marketing/visuals
LOGO = HERE.parent / "brand" / "official_player_score_logo.png"
OUT = HERE / "Bellingham_DoublePivot.png"

BLUE = "#0A84FF"    # Jobe (Player 1 colour on the compare page)
PURPLE = "#BF5AF2"  # Jude (Player 2 colour)
BG = "#111113"      # matches the logo's own background so it blends seamlessly

# (metric, Jobe pct, Jude pct) ordered top -> bottom as the game shifts from
# Jobe's strengths (winning the ball) to Jude's (making things happen).
METRICS = [
    ("Clearances", 84, 20),
    ("Interceptions", 97, 52),
    ("Key passes", 60, 89),
    ("Shots on target", 42, 94),
    ("Dribbles", 46, 98),
    ("Goals", 30, 91),
]

MAXBAR = 300  # px at 1x for a 100th-percentile bar


def bar_rows():
    rows = []
    for name, j, u in METRICS:
        jw = j / 100 * MAXBAR
        uw = u / 100 * MAXBAR
        rows.append(f"""
        <div class="row">
          <div class="side left">
            <span class="num" style="color:{BLUE}">{j}</span>
            <div class="bar" style="width:{jw}px;background:{BLUE}"></div>
          </div>
          <div class="metric">{name}</div>
          <div class="side right">
            <div class="bar" style="width:{uw}px;background:{PURPLE}"></div>
            <span class="num" style="color:{PURPLE}">{u}</span>
          </div>
        </div>""")
    return "".join(rows)


logo_b64 = base64.b64encode(LOGO.read_bytes()).decode()

HTML = f"""<!doctype html><html><head><meta charset="utf-8"><style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  html,body {{ width:1200px; height:1200px; }}
  body {{
    background:{BG}; color:#F9FAFB;
    font-family:-apple-system,'Segoe UI',Inter,Roboto,sans-serif;
    padding:84px 88px 72px; display:flex; flex-direction:column;
    -webkit-font-smoothing:antialiased;
  }}
  .kicker {{ font-size:19px; letter-spacing:.22em; font-weight:700;
    color:#6B7280; text-transform:uppercase; }}
  h1 {{ font-size:54px; line-height:1.12; font-weight:800; margin-top:18px;
    letter-spacing:-.015em; max-width:960px; }}
  .sub {{ font-size:23px; color:#9CA3AF; margin-top:20px; font-weight:400; }}

  .players {{ display:flex; gap:28px; margin-top:52px; }}
  .pcard {{ flex:1; background:#17171B; border:1px solid #232329; border-radius:18px;
    padding:28px 30px; display:flex; align-items:center; gap:18px; }}
  .dot {{ width:14px; height:14px; border-radius:50%; flex:none; }}
  .pname {{ font-size:28px; font-weight:700; }}
  .pteam {{ font-size:18px; color:#9CA3AF; margin-top:3px; }}
  .pscore {{ margin-left:auto; text-align:right; }}
  .snum {{ font-size:40px; font-weight:800; line-height:1; }}
  .sband {{ font-size:15px; font-weight:600; margin-top:7px; letter-spacing:.02em; }}

  .chart {{ margin-top:62px; display:flex; flex-direction:column; gap:34px; }}
  .chead {{ display:flex; align-items:center; margin-bottom:6px; }}
  .chside {{ flex:1; font-size:17px; letter-spacing:.14em; font-weight:700;
    text-transform:uppercase; }}
  .chside.left {{ text-align:right; }}
  .chside.right {{ text-align:left; }}
  .row {{ display:flex; align-items:center; }}
  .side {{ flex:1; display:flex; align-items:center; gap:14px; }}
  .side.left {{ justify-content:flex-end; }}
  .side.right {{ justify-content:flex-start; }}
  .bar {{ height:26px; border-radius:7px; }}
  .num {{ font-size:25px; font-weight:800; width:40px; }}
  .side.left .num {{ text-align:right; }}
  .side.right .num {{ text-align:left; }}
  .metric {{ width:228px; flex:none; text-align:center; font-size:21px;
    font-weight:600; color:#D1D5DB; }}

  .foot {{ margin-top:auto; display:flex; align-items:center;
    justify-content:space-between; padding-top:40px; }}
  .note {{ font-size:17px; color:#6B7280; line-height:1.5; max-width:620px; }}
  .foot img {{ height:116px; width:116px; opacity:.98; }}
</style></head><body>

  <div class="kicker">Double pivot &middot; 2026&#8209;27</div>
  <h1>Could the Bellingham brothers be the perfect pivot?</h1>
  <div class="sub">Same position, same season, two opposite profiles.</div>

  <div class="players">
    <div class="pcard">
      <div class="dot" style="background:{BLUE}"></div>
      <div>
        <div class="pname">Jobe Bellingham</div>
        <div class="pteam">Dortmund</div>
      </div>
      <div class="pscore">
        <div class="snum" style="color:{BLUE}">642</div>
        <div class="sband" style="color:{BLUE}">Top Starter</div>
      </div>
    </div>
    <div class="pcard">
      <div class="dot" style="background:{PURPLE}"></div>
      <div>
        <div class="pname">Jude Bellingham</div>
        <div class="pteam">Real Madrid</div>
      </div>
      <div class="pscore">
        <div class="snum" style="color:{PURPLE}">901</div>
        <div class="sband" style="color:{PURPLE}">Exceptional</div>
      </div>
    </div>
  </div>

  <div class="chart">
    <div class="chead">
      <div class="chside left" style="color:{BLUE}">Wins the ball</div>
      <div class="metric"></div>
      <div class="chside right" style="color:{PURPLE}">Makes things happen</div>
    </div>
    {bar_rows()}
  </div>

  <div class="foot">
    <div class="note">Percentile vs 2026&#8209;27 top&#8209;division midfielders, 900+ minutes.<br>
      0 = lowest, 100 = best in the group. PlayerScore above each name.</div>
    <img src="data:image/png;base64,{logo_b64}" alt="PlayerScore">
  </div>

</body></html>"""

html_path = HERE / "_bellingham_graphic.html"
html_path.write_text(HTML, encoding="utf-8")

# Render at 2x with Playwright (patchright or playwright, whichever is present)
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    from patchright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1200, "height": 1200}, device_scale_factor=2)
    pg.goto(html_path.as_uri())
    pg.wait_for_timeout(400)
    pg.screenshot(path=str(OUT), clip={"x": 0, "y": 0, "width": 1200, "height": 1200})
    b.close()

print(f"wrote {OUT}")

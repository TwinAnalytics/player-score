"""Render three alternative Bellingham double-pivot graphic designs to 2x PNGs.

B = split identity columns, C = dumbbell/gap chart, D = big-stat minimal.
Same verified PlayerScore percentiles (MID peers, 2026-27, 900+ min).
"""
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "visuals"  # marketing/visuals
LOGO = HERE.parent / "brand" / "official_player_score_logo.png"
BLUE, PURPLE, BG = "#0A84FF", "#BF5AF2", "#111113"
LOGO_B64 = base64.b64encode(LOGO.read_bytes()).decode()

HEAD = f"""<!doctype html><html><head><meta charset="utf-8"><style>
 *{{margin:0;padding:0;box-sizing:border-box;}}
 html,body{{width:1200px;height:1200px;}}
 body{{background:{BG};color:#F9FAFB;
  font-family:-apple-system,'Segoe UI',Inter,Roboto,sans-serif;
  -webkit-font-smoothing:antialiased;padding:84px 88px 72px;
  display:flex;flex-direction:column;}}
 .kicker{{font-size:19px;letter-spacing:.22em;font-weight:700;color:#6B7280;text-transform:uppercase;}}
 h1{{font-size:52px;line-height:1.12;font-weight:800;margin-top:18px;letter-spacing:-.015em;max-width:980px;}}
 .sub{{font-size:22px;color:#9CA3AF;margin-top:18px;}}
 .foot{{margin-top:auto;display:flex;align-items:center;justify-content:space-between;padding-top:40px;}}
 .note{{font-size:17px;color:#6B7280;line-height:1.5;max-width:640px;}}
 .foot img{{height:112px;width:112px;}}
</style></head><body>"""

FOOT = f"""<div class="foot">
  <div class="note">Percentile vs 2026&#8209;27 top&#8209;division midfielders, 900+ minutes.<br>
   0 = lowest, 100 = best in the group.</div>
  <img src="data:image/png;base64,{LOGO_B64}" alt="PlayerScore"></div>
</body></html>"""


def render(name, inner_css, body):
    html = HEAD.replace("</style>", inner_css + "</style>") + body + FOOT
    path = HERE / f"_bg_{name}.html"
    path.write_text(html, encoding="utf-8")
    return path


# ---------------------------------------------------------------- Design B
def design_B():
    css = """
 .cols{display:flex;gap:30px;margin-top:48px;flex:1;}
 .col{flex:1;border-radius:20px;padding:44px 34px;border:1px solid #232329;display:flex;flex-direction:column;justify-content:center;}
 .cHead{display:flex;align-items:baseline;justify-content:space-between;}
 .cName{font-size:30px;font-weight:700;}
 .cTeam{font-size:18px;color:#9CA3AF;margin-top:4px;}
 .cScore{font-size:46px;font-weight:800;line-height:1;}
 .cBand{font-size:15px;font-weight:600;margin-top:16px;letter-spacing:.02em;}
 .cTag{font-size:17px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;margin:30px 0 26px;}
 .stat{margin-bottom:28px;}
 .stat:last-child{margin-bottom:0;}
 .statTop{display:flex;justify-content:space-between;align-items:baseline;font-size:20px;}
 .statName{color:#D1D5DB;font-weight:600;}
 .statNum{font-weight:800;font-size:24px;}
 .track{height:10px;border-radius:5px;background:#26262C;margin-top:9px;overflow:hidden;}
 .fill{height:100%;border-radius:5px;}
"""
    def stat(n, pct, color):
        return f"""<div class="stat"><div class="statTop">
          <span class="statName">{n}</span><span class="statNum" style="color:{color}">{pct}</span></div>
          <div class="track"><div class="fill" style="width:{pct}%;background:{color}"></div></div></div>"""
    jobe = "".join(stat(n, p, BLUE) for n, p in
                   [("Interceptions", 97), ("Tackles won", 85), ("Clearances", 84), ("Recoveries", 75)])
    jude = "".join(stat(n, p, PURPLE) for n, p in
                   [("Dribbles", 98), ("Shots on target", 94), ("Goals", 91), ("Key passes", 89)])
    body = f"""
 <div class="kicker">Double pivot &middot; 2026&#8209;27</div>
 <h1>Two brothers, two different midfielders</h1>
 <div class="cols">
  <div class="col" style="background:rgba(10,132,255,.07);border-color:rgba(10,132,255,.35)">
    <div class="cHead"><div><div class="cName">Jobe Bellingham</div><div class="cTeam">Dortmund</div></div>
      <div style="text-align:right"><div class="cScore" style="color:{BLUE}">642</div>
      <div class="cBand" style="color:{BLUE}">Top Starter</div></div></div>
    <div class="cTag" style="color:{BLUE}">Wins the ball</div>{jobe}</div>
  <div class="col" style="background:rgba(191,90,242,.07);border-color:rgba(191,90,242,.35)">
    <div class="cHead"><div><div class="cName">Jude Bellingham</div><div class="cTeam">Real Madrid</div></div>
      <div style="text-align:right"><div class="cScore" style="color:{PURPLE}">901</div>
      <div class="cBand" style="color:{PURPLE}">Exceptional</div></div></div>
    <div class="cTag" style="color:{PURPLE}">Makes things happen</div>{jude}</div>
 </div>"""
    return render("B", css, body)


# ---------------------------------------------------------------- Design C
def design_C():
    css = f"""
 .legend{{display:flex;gap:28px;margin-top:40px;font-size:19px;font-weight:600;}}
 .legend .d{{display:inline-block;width:13px;height:13px;border-radius:50%;margin-right:9px;vertical-align:middle;}}
 .dumb{{margin-top:30px;display:flex;flex-direction:column;gap:30px;}}
 .drow{{display:flex;align-items:center;}}
 .dlabel{{width:230px;flex:none;font-size:21px;font-weight:600;color:#D1D5DB;}}
 .dtrack{{position:relative;flex:1;height:34px;}}
 .dbase{{position:absolute;top:50%;left:0;right:0;height:3px;background:#26262C;transform:translateY(-50%);border-radius:2px;}}
 .dseg{{position:absolute;top:50%;height:4px;background:#3A3A42;transform:translateY(-50%);border-radius:2px;}}
 .dot{{position:absolute;top:50%;width:26px;height:26px;border-radius:50%;transform:translate(-50%,-50%);}}
 .dnum{{position:absolute;top:-6px;font-size:16px;font-weight:800;transform:translateX(-50%);}}
"""
    rows = [("Clearances", 84, 20), ("Interceptions", 97, 52), ("Tackles won", 85, 81),
            ("Key passes", 60, 89), ("Shots on target", 42, 94), ("Dribbles", 46, 98), ("Goals", 30, 91)]
    body_rows = ""
    for n, j, u in rows:
        lo, hi = min(j, u), max(j, u)
        body_rows += f"""<div class="drow"><div class="dlabel">{n}</div>
         <div class="dtrack"><div class="dbase"></div>
          <div class="dseg" style="left:{lo}%;width:{hi-lo}%"></div>
          <div class="dnum" style="left:{j}%;color:{BLUE}">{j}</div>
          <div class="dnum" style="left:{u}%;color:{PURPLE}">{u}</div>
          <div class="dot" style="left:{j}%;background:{BLUE}"></div>
          <div class="dot" style="left:{u}%;background:{PURPLE}"></div></div></div>"""
    body = f"""
 <div class="kicker">Double pivot &middot; 2026&#8209;27</div>
 <h1>Could the Bellingham brothers be the perfect pivot?</h1>
 <div class="sub">Same position, opposite strengths. The gap tells the story.</div>
 <div class="legend">
   <span><span class="d" style="background:{BLUE}"></span>Jobe &middot; 642</span>
   <span><span class="d" style="background:{PURPLE}"></span>Jude &middot; 901</span></div>
 <div class="dumb">{body_rows}</div>"""
    return render("C", css, body)


# ---------------------------------------------------------------- Design D
def design_D():
    css = f"""
 .names{{display:flex;gap:30px;margin-top:40px;}}
 .nm{{flex:1;}}
 .nm .n{{font-size:28px;font-weight:700;}}
 .nm .t{{font-size:18px;color:#9CA3AF;margin-top:3px;}}
 .nm .s{{font-size:22px;font-weight:800;margin-top:10px;}}
 .hero{{display:flex;gap:30px;margin-top:40px;flex:1;}}
 .hcol{{flex:1;border-radius:20px;padding:40px 36px;display:flex;flex-direction:column;justify-content:center;gap:34px;}}
 .htag{{font-size:19px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;}}
 .big{{display:flex;align-items:baseline;gap:16px;}}
 .bignum{{font-size:92px;font-weight:800;line-height:.9;letter-spacing:-.02em;}}
 .bigsub{{font-size:22px;color:#D1D5DB;font-weight:600;line-height:1.2;}}
 .bigsub small{{display:block;color:#6B7280;font-size:16px;font-weight:500;margin-top:4px;}}
"""
    def hero(tag, items, color, bg):
        rows = "".join(f"""<div class="big"><div class="bignum" style="color:{color}">{num}</div>
          <div class="bigsub">{name}<small>percentile</small></div></div>""" for num, name in items)
        return f"""<div class="hcol" style="background:{bg};border:1px solid {color}55">
          <div class="htag" style="color:{color}">{tag}</div>{rows}</div>"""
    jobe = hero("Wins the ball", [("97", "Interceptions"), ("84", "Clearances")], BLUE, "rgba(10,132,255,.07)")
    jude = hero("Makes things happen", [("98", "Dribbles"), ("91", "Goals")], PURPLE, "rgba(191,90,242,.07)")
    body = f"""
 <div class="kicker">Double pivot &middot; 2026&#8209;27</div>
 <h1>One wins the ball. The other wins the game.</h1>
 <div class="names">
   <div class="nm"><div class="n">Jobe Bellingham</div><div class="t">Dortmund</div>
     <div class="s" style="color:{BLUE}">PlayerScore 642</div></div>
   <div class="nm"><div class="n">Jude Bellingham</div><div class="t">Real Madrid</div>
     <div class="s" style="color:{PURPLE}">PlayerScore 901</div></div></div>
 <div class="hero">{jobe}{jude}</div>"""
    return render("D", css, body)


# --------------------------------------------------------------- render all
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    from patchright.sync_api import sync_playwright

jobs = [("Bellingham_v2_columns.png", design_B()),
        ("Bellingham_v3_dumbbell.png", design_C()),
        ("Bellingham_v4_bigstat.png", design_D())]

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1200, "height": 1200}, device_scale_factor=2)
    for out, html_path in jobs:
        pg.goto(html_path.as_uri())
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(HERE / out), clip={"x": 0, "y": 0, "width": 1200, "height": 1200})
        print("wrote", out)
    b.close()

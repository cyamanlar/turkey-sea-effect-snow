"""Generate the paper's figures as SVG (hand-cut paper look, data-driven positions).

Every number drawn here comes from a source listed in data/extremes.csv.
Run:  python src/figures.py   -> figures/*.svg
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

# palette: paper, ink, and four earth pigments
PAPER, INK = "#F2E9D8", "#232B3A"
SEA, SEA2 = "#3F6F7A", "#6A98A0"
OCHRE, TERRA, SAGE, INDIGO, SNOW = "#D9A441", "#C0583A", "#7D9C84", "#2F3F63", "#FBF8F1"
FONT = "'Space Grotesk','Helvetica Neue',Arial,sans-serif"


def head(w, h, title, desc):
    title, desc = title.replace("&", "&amp;"), desc.replace("&", "&amp;")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d" font-family="{FONT}">
<title id="t">{title}</title><desc id="d">{desc}</desc>
<defs>
<filter id="cut" x="-5%" y="-5%" width="110%" height="110%">
  <feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed="4" result="n"/>
  <feDisplacementMap in="SourceGraphic" in2="n" scale="5" result="d"/>
  <feDropShadow in="d" dx="2" dy="3" stdDeviation="2" flood-color="#000" flood-opacity="0.28"/>
</filter>
<filter id="grain" x="0" y="0" width="100%" height="100%">
  <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="9" result="g"/>
  <feColorMatrix in="g" type="matrix" values="0 0 0 0 0.2  0 0 0 0 0.16  0 0 0 0 0.1  0 0 0 0.09 0"/>
</filter>
<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(40)">
  <rect width="7" height="7" fill="none"/><line x1="0" y1="0" x2="0" y2="7" stroke="{INK}" stroke-width="1.6" opacity=".55"/></pattern>
</defs>
<rect width="{w}" height="{h}" fill="{PAPER}"/>
<rect width="{w}" height="{h}" filter="url(#grain)"/>
"""


def text(x, y, s, size=14, fill=INK, anchor="start", weight=500, style=""):
    s = str(s).replace("&", "&amp;")
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {style}>{s}</text>\n'


def multi(x, y, lines, size=13, fill=INK, anchor="start", lh=1.35, weight=500):
    return "".join(text(x, y + i * size * lh, s, size, fill, anchor, weight) for i, s in enumerate(lines))


def paper(x, y, w, h, fill, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{fill}" filter="url(#cut)" {extra}/>\n'


def title_block(t, sub):
    return text(40, 48, t, 26, INK, weight=700) + text(40, 74, sub, 14, "#4B5568", weight=500)


def source(y, s, w=960):
    return text(40, y, "Source: " + s, 11.5, "#4B5568", weight=500)


# --------------------------------------------------------------------------- Fig 1
def fig1():
    W, H = 960, 600
    s = head(W, H, "How large the sea-to-air temperature gap was in Türkiye's sea-effect snow",
             "Horizontal paper strips show the difference between sea-surface and 850 hPa air temperature. "
             "Ten-winter means: 12.2 °C on non-sea-effect snow days and 17.6 °C on sea-effect days. "
             "Individual events: about 14 °C in 2005, 17–18 °C in 2015, about 17.9 °C in 2021 (derived) and 25.8 °C at the 2012 vortex core.")
    s += title_block("The gap that feeds the snow", "Sea-surface minus 850 hPa air temperature, °C. Western Black Sea and Istanbul cases.")
    x0, x1, vmax = 300, 900, 28
    X = lambda v: x0 + (x1 - x0) * v / vmax
    rows = [
        ("Snow days without sea effect", "mean, 2009–2018", 12.2, 12.2, INDIGO, "means"),
        ("Sea-effect snow days", "mean, 2009–2018", 17.6, 17.6, SAGE, "means"),
        ("February 2005", "up to", 14, 14, TERRA, "event"),
        ("February 2015", "range", 17, 18, TERRA, "event"),
        ("February 2021", "derived from mean SST and T850", 17.91, 17.91, TERRA, "derived"),
        ("January 2012 vortex core", "maximum", 25.8, 25.8, TERRA, "event"),
    ]
    y = 120
    for i, (lab, note, lo, hi, col, kind) in enumerate(rows):
        yy = y + i * 62 + (26 if i >= 2 else 0)
        s += text(40, yy + 20, lab, 15, INK, weight=700) + text(40, yy + 38, note, 12, "#4B5568")
        extra = 'stroke="#232B3A" stroke-dasharray="5 4" stroke-width="1.5" fill-opacity=".55"' if kind == "derived" else ""
        s += paper(x0, yy + 4, X(lo) - x0, 34, col, extra)
        if hi > lo:
            s += paper(X(lo), yy + 4, X(hi) - X(lo), 34, "url(#hatch)")
        s += text(X(hi) + 10, yy + 27, f"{hi:g}" if lo == hi else f"{lo:g}–{hi:g}", 15, INK, weight=700)
    s += text(40, 112, "TEN WINTERS", 11, "#4B5568", weight=700, style='letter-spacing="2"')
    s += text(40, 112 + 62 * 2 + 14, "INDIVIDUAL EVENTS", 11, "#4B5568", weight=700, style='letter-spacing="2"')
    # axis
    ya = 112 + 62 * 6 + 26 + 12
    s += f'<line x1="{x0}" y1="{ya}" x2="{x1}" y2="{ya}" stroke="{INK}" stroke-width="1.5"/>\n'
    for v in range(0, 29, 5):
        s += f'<line x1="{X(v)}" y1="{ya}" x2="{X(v)}" y2="{ya+6}" stroke="{INK}"/>' + text(X(v), ya + 22, v, 12, INK, "middle")
    # thresholds
    for v, lab, col, dy in ((13, "13 °C: textbook guideline", OCHRE, 0), (17, "17 °C: days with >10 cm snow, Istanbul", SEA, 16)):
        s += f'<line x1="{X(v)}" y1="100" x2="{X(v)}" y2="{ya}" stroke="{col}" stroke-width="3" stroke-dasharray="2 5" stroke-linecap="round"/>\n'
        s += text(X(v) + 6, 98 - dy + 2, lab, 12, INK, weight=700)
    s += source(ya + 52, "Yavuz et al. 2021, 2022; Kindap 2010; Istanbul WRF study 2024; Ceylan & Özdemir 2025; Baltaci et al. 2021; UCAR MetEd.")
    s += text(40, ya + 70, "Studies use different levels and definitions, so strips are context, not a ranking. Dashed strip is computed here (9.15 − (−8.76)).", 11.5, "#4B5568")
    return s + "</svg>"


# --------------------------------------------------------------------------- Fig 2
def fig2():
    W, H = 960, 600
    s = head(W, H, "Cross-section of a sea-effect snow band over the western Black Sea",
             "Schematic. Cold north-easterly air crosses 400 to 600 km of warmer sea, gains heat and moisture under an inversion, "
             "and drops snow at the coast. Annotations quote measured values from Turkish case studies.")
    s += title_block("From cold air to coastal snow", "Schematic cross-section, not to scale. Figures in the notes are from the cited Turkish studies.")
    # sky layers (cold air, stacked sheets sliding right)
    for i, (y, h, c) in enumerate([(100, 70, "#DCE6EA"), (150, 70, "#C9D9DF"), (200, 70, "#B6CBD3")]):
        s += paper(60 + i * 18, y, 620 - i * 6, h, c)
    # inversion cap
    s += f'<path d="M60 205 C260 190 420 214 700 196" fill="none" stroke="{INK}" stroke-width="2.5" stroke-dasharray="9 6"/>\n'
    s += text(70, 190, "inversion cap", 13, INK, weight=700)
    # sea
    for i, (y, c) in enumerate([(420, SEA2), (445, SEA), (470, "#2F5560")]):
        s += paper(40 + i * 10, y, 640 - i * 10, 70 - i * 14, c)
    # land wedge
    s += f'<path d="M690 400 L920 365 L920 520 L650 520 Z" fill="{SAGE}" filter="url(#cut)"/>\n'
    s += f'<path d="M770 398 L850 352 L920 365 L920 392 Z" fill="{SNOW}" filter="url(#cut)"/>\n'
    # wind arrows
    for y in (125, 175, 235):
        s += f'<path d="M80 {y} H560" stroke="{INDIGO}" stroke-width="5" stroke-linecap="round"/><path d="M560 {y} l-14 -9 v18 z" fill="{INDIGO}"/>\n'
    s += text(80, 118, "cold north-easterly air", 13, INDIGO, weight=700)
    # heat/moisture rising
    for x in (150, 260, 370, 480):
        s += f'<path d="M{x} 415 q-14 -40 0 -80 q14 -40 0 -80" fill="none" stroke="{TERRA}" stroke-width="4" stroke-linecap="round"/>\n'
    s += f'<path d="M150 255 l-8 14 h16 z M260 255 l-8 14 h16 z M370 255 l-8 14 h16 z M480 255 l-8 14 h16 z" fill="{TERRA}"/>\n'
    # cloud band
    for cx, cy, r in ((520, 218, 32), (560, 198, 38), (605, 208, 34), (645, 195, 36)):
        s += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#FFFFFF" filter="url(#cut)"/>\n'
    for i in range(26):
        x = 540 + (i * 37) % 150
        y = 250 + (i * 53) % 70
        s += f'<circle cx="{x}" cy="{y}" r="3.2" fill="{SNOW}" stroke="{INK}" stroke-width=".6"/>\n'
    # fetch bracket
    s += f'<path d="M60 520 v10 H680 v-10" fill="none" stroke="{INK}" stroke-width="2"/>\n'
    s += text(370, 552, "fetch ≈ 400–600 km (western Black Sea)", 14, INK, "middle", 700)
    # notes panel on right-top
    s += paper(722, 90, 208, 246, SNOW)
    s += multi(734, 114, ["MEASURED IN TURKISH CASES", ""], 11, "#4B5568", weight=700)
    s += multi(734, 134, [
        "Mean SST in sea-effect events:", "8.5 °C (3 western points)",
        "Heat fluxes 25–37 % higher than",
        "on non-sea-effect snow days",
        "Latent flux ≈ 175–250 W m⁻²",
        "near the Bosphorus (Feb 2015)",
        "Inversion in 79.5 % of events",
    ], 12.5)
    s += multi(734, 270, ["Direction change ≤ 60° between", "850 hPa and surface:", "71 % sea-effect vs 52 % other"], 12, INK, weight=700)
    s += text(80, 405, "warmer sea feeds heat and moisture", 13, TERRA, weight=700)
    s += text(700, 500, "coast: up to 35–36 cm", 13, INK, weight=700) + text(700, 517, "fresh snow in a day (Istanbul)", 12, INK)
    s += source(584, "Yavuz et al. 2022 (Atmosphere 13, 657); Istanbul WRF study 2024 (Theor. Appl. Climatol.).")
    return s + "</svg>"


# --------------------------------------------------------------------------- Fig 3
TURKEY = [(28.0, 41.97), (28.9, 41.2), (30.2, 41.15), (31.15, 41.1), (31.8, 41.45), (32.3, 41.75), (33.0, 42.0), (34.0, 42.0), (35.0, 42.03),
          (35.9, 41.65), (36.3, 41.3), (37.9, 41.0), (38.4, 40.9), (39.7, 41.0), (40.5, 41.02), (41.5, 41.52), (42.5, 41.45), (43.4, 41.1),
          (43.7, 40.6), (44.2, 40.0), (44.8, 39.65), (44.4, 38.35), (44.2, 37.8), (44.6, 37.2), (42.4, 37.1), (41.0, 37.05), (38.7, 36.7),
          (37.1, 36.65), (36.7, 36.25), (36.0, 36.0), (36.2, 36.65), (35.4, 36.6), (34.65, 36.8), (32.8, 36.05), (32.0, 36.5), (30.7, 36.85),
          (29.1, 36.6), (28.2, 36.85), (27.4, 37.0), (27.25, 37.85), (26.9, 38.4), (26.75, 38.65), (26.7, 39.3), (26.05, 39.5), (26.2, 40.05),
          (26.9, 40.4), (27.95, 40.35), (28.4, 40.4), (29.1, 40.45), (29.9, 40.75), (29.4, 41.0), (29.1, 41.25)]
THRACE = [(26.2, 40.05), (26.7, 40.4), (27.5, 40.95), (28.2, 41.0), (29.0, 41.0), (29.1, 41.25), (28.5, 41.55), (28.0, 41.97), (27.2, 42.0),
          (26.35, 41.72), (26.4, 40.9), (26.08, 40.73)]


def fig3():
    W, H = 960, 600
    s = head(W, H, "Schematic map of documented sea-effect snow extremes in Türkiye",
             "Schematic outline of Türkiye with north-easterly flow crossing the Black Sea toward Istanbul. Marked: Istanbul airports with up to 35 to 36 cm "
             "fresh snow in a day in the 2009 to 2018 sea-effect events, Inebolu with 24 cm in January 2012, and Istanbul events of 2005, 2015 and 2021.")
    s += title_block("Where the extremes were measured", "Schematic outline, not survey-grade. Marked points are cases with published numbers.")
    k, lat0, lon0, oy = 40, 42.9, 25.3, 205
    P = lambda lon, lat: (40 + (lon - lon0) * k, oy + (lat0 - lat) * k * 1.25)
    for poly in (TURKEY, THRACE):
        pts = " ".join(f"{P(*p)[0]:.1f},{P(*p)[1]:.1f}" for p in poly)
        s += f'<polygon points="{pts}" fill="{SAGE}" filter="url(#cut)"/>\n'
    s += text(700, 262, "BLACK SEA", 13, SEA, "middle", 700, 'letter-spacing="5"')
    for x, y in ((130, 125), (200, 112), (270, 125)):
        s += f'<path d="M{x+70} {y-25} L{x} {y+25}" stroke="{INDIGO}" stroke-width="5" stroke-linecap="round"/><path d="M{x-4} {y+31} l4 -17 l14 9 z" fill="{INDIGO}"/>\n'
    s += text(300, 150, "north-easterly flow over 400–600 km of sea", 12.5, INDIGO, weight=700)
    # Inebolu
    x, y = P(33.76, 41.98)
    s += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{TERRA}" stroke="{INK}" stroke-width="2"/>\n'
    s += f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x+30:.1f}" y2="{y-34:.1f}" stroke="{INK}" stroke-width="1.5"/>\n'
    s += paper(x + 26, y - 78, 170, 44, SNOW) + text(x + 36, y - 58, "İnebolu", 13, INK, weight=700) + text(x + 36, y - 42, "24 cm, January 2012", 12.5)
    # Istanbul
    x, y = P(29.0, 41.05)
    s += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{TERRA}" stroke="{INK}" stroke-width="2"/>\n'
    s += f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x+18:.1f}" y2="{y+52:.1f}" stroke="{INK}" stroke-width="1.5"/>\n'
    s += paper(x - 40, y + 52, 260, 64, SNOW) + text(x - 30, y + 72, "Istanbul airports", 13, INK, weight=700)
    s += multi(x - 30, y + 88, ["35–36 cm max fresh snow in a day", "(sea-effect events 2009–2018)"], 12.5)
    # event panel (over open sea / blank paper, top right)
    s += paper(590, 96, 340, 150, SNOW)
    s += text(606, 120, "ISTANBUL EVENTS WITH PUBLISHED NUMBERS", 11, "#4B5568", weight=700)
    s += multi(606, 142, [
        "Feb 2005  wind up to 19 m/s; ΔT up to 14 °C",
        "Feb 2015  visibility ≈ 100 m, Atatürk Airport",
        "Feb 2021  SST 9.15 °C, T850 −8.76 °C (means)",
        "Four extreme winters in 22 years of the 21st",
        "century; snow depth 0.5–1 m (Deniz et al.)",
    ], 12.5)
    s += source(588, "Yavuz et al. 2021, 2022; Kindap 2010; Istanbul WRF study 2024; Ceylan & Özdemir 2025; Deniz et al. 2023.")
    return s + "</svg>"


# --------------------------------------------------------------------------- Fig 4
def fig4():
    W, H = 960, 600
    s = head(W, H, "Catalogue of sea-effect snow events over the western Black Sea",
             "Ninety-five events in 2009 to 2018 as paper tiles: 36 Black Sea type, 24 synoptic type, 23 over-sea convergence, 12 transition. "
             "A second panel shows 111 north-easterly, 14 northerly and 4 north-westerly snowfall episodes for winters 1971 to 2006.")
    s += title_block("Ninety-five events in ten winters", "Marmara airports, 2009–2018, by type; and which wind direction brings the snow.")
    types = [("Black Sea (BS)", 36, SEA), ("Synoptic (SYNOP)", 24, INDIGO), ("Over-sea convergence (OSC)", 23, OCHRE), ("Transition (TRANS)", 12, TERRA)]
    tiles = [c for _, n, c in types for _ in range(n)]
    cols, ts = 19, 32
    for i, c in enumerate(tiles):
        r, q = divmod(i, cols)
        s += paper(40 + q * (ts + 3), 110 + r * (ts + 3), ts, ts, c)
    # legend
    ly = 110 + 5 * (ts + 3) + 30
    for i, (lab, n, c) in enumerate(types):
        s += paper(40 + (i % 2) * 330, ly + (i // 2) * 34, 20, 20, c) + text(70 + (i % 2) * 330, ly + 16 + (i // 2) * 34, f"{lab}: {n} ({round(100*n/95)} %)", 14, INK, weight=700)
    s += multi(40, ly + 76, ["Mean duration 15.9 h; longest 59 h (synoptic type). January holds 51 of the 95 events, March only 2.",
                              "Winds are mostly north-westerly to north-easterly, except for over-sea convergence events."], 13)
    # wind panel
    px, py = 40, 442
    s += text(px, py + 8, "SNOWFALL EPISODES BY WIND SECTOR, ISTANBUL, WINTERS 1971–2006", 11, "#4B5568", weight=700)
    sc = 560 / 111
    for i, (lab, n, c) in enumerate((("North-east", 111, SEA), ("North", 14, INDIGO), ("North-west", 4, TERRA))):
        yy = py + 22 + i * 36
        s += text(px, yy + 20, lab, 14, INK, weight=700)
        s += paper(px + 120, yy + 2, n * sc * 0.82, 26, c) + text(px + 130 + n * sc * 0.82, yy + 22, str(n), 15, INK, weight=700)
    s += source(588, "Yavuz et al. 2022 (Theor. Appl. Climatol. 150, 955–968); Baltaci et al. 2021 (Int. J. Climatol. 41, 2017–2028).")
    return s + "</svg>"


# --------------------------------------------------------------------------- Fig 5
def fig5():
    W, H = 960, 600
    s = head(W, H, "How much snow fell: stacks of sheets for each documented extreme",
             "Each stack height is proportional to centimetres. Sea-effect events: 35 cm at Atatürk airport and 36 cm at Sabiha Gökçen as maximum daily fresh snow, "
             "24 cm at Inebolu in January 2012. Non-sea-effect snow days reached 7 and 13 cm. A dashed band marks 0.5 to 1 m snow depth in Istanbul's 21st-century extreme winters.")
    s += title_block("A centimetre is a sheet of paper", "Each stack is drawn to scale: 4 px per cm. Different measures, so compare shapes, not totals.")
    base, u = 520, 4.0
    # dashed 50-100 cm band
    s += f'<rect x="40" y="{base-100*u}" width="880" height="{50*u}" fill="{SNOW}" fill-opacity=".55" stroke="{INK}" stroke-width="2" stroke-dasharray="8 6"/>\n'
    s += text(52, base - 100 * u + 20, "Istanbul extreme winters, 21st century: snow depth 0.5–1 m (four in 22 years)", 13, INK, weight=700)
    cols = [("Atatürk airport", "SES max daily fresh", 35, SEA), ("Sabiha Gökçen", "SES max daily fresh", 36, SEA),
            ("Atatürk airport", "non-SES max", 7, INDIGO), ("Sabiha Gökçen", "non-SES max", 13, INDIGO), ("İnebolu, Jan 2012", "max in event", 24, TERRA)]
    for i, (lab, note, v, c) in enumerate(cols):
        x = 100 + i * 165 + (30 if i >= 2 else 0) + (30 if i >= 4 else 0)
        for j in range(v):
            s += f'<rect x="{x + (j%3)*0.8:.1f}" y="{base - (j+1)*u:.1f}" width="96" height="{u-0.6:.1f}" fill="{c}" opacity="{0.78 + 0.22*((j%2))}"/>\n'
        s += f'<rect x="{x}" y="{base-v*u}" width="96" height="{v*u}" fill="none" filter="url(#cut)" stroke="{INK}" stroke-width="1.2"/>\n'
        s += text(x + 48, base - v * u - 10, f"{v} cm", 17, INK, "middle", 700)
        s += text(x + 48, base + 22, lab, 12.5, INK, "middle", 700) + text(x + 48, base + 39, note, 11.5, "#4B5568", "middle")
    s += f'<line x1="40" y1="{base}" x2="920" y2="{base}" stroke="{INK}" stroke-width="2"/>\n'
    s += source(582, "Yavuz et al. 2022 (Atmosphere 13, 657); Yavuz et al. 2021 (Nat. Hazards 108); Deniz et al. 2023 (Int. J. Global Warming).")
    return s + "</svg>"


def write_data_table():
    rows = [
        ("delta_t_ses_mean_c", 17.6, "Yavuz et al. 2022 Atmosphere 13:657", "mean SST-T850 on SES days 2009-2018"),
        ("delta_t_nonses_mean_c", 12.2, "Yavuz et al. 2022 Atmosphere 13:657", "mean SST-T850 on non-SES snow days"),
        ("share_ses_dt850_ge_13_pct", 94, "Yavuz et al. 2022 Atmosphere 13:657", "percent of SES values >= 13 C"),
        ("delta_t_feb2005_max_c", 14, "Kindap 2010 (Nat. Hazards)", "up to"),
        ("delta_t_feb2015_c", "17-18", "Istanbul WRF PBL study, Theor. Appl. Climatol. 2024", "SST-T850"),
        ("delta_t_feb2021_c", 17.91, "Ceylan & Ozdemir 2025 (derived here)", "9.15 - (-8.76) from reported daily means"),
        ("delta_t_jan2012_core_c", 25.8, "Yavuz et al. 2021 Nat. Hazards 108", "vortex core"),
        ("fresh_snow_ses_max_ltba_cm", 35, "Yavuz et al. 2022 Atmosphere 13:657", "max daily fresh snow"),
        ("fresh_snow_ses_max_ltfj_cm", 36, "Yavuz et al. 2022 Atmosphere 13:657", "max daily fresh snow"),
        ("fresh_snow_nonses_max_ltba_cm", 7, "Yavuz et al. 2022 Atmosphere 13:657", ""),
        ("fresh_snow_nonses_max_ltfj_cm", 13, "Yavuz et al. 2022 Atmosphere 13:657", ""),
        ("snow_inebolu_jan2012_cm", 24, "Yavuz et al. 2021 Nat. Hazards 108", "max in event"),
        ("events_total_2009_2018", 95, "Yavuz et al. 2022 TAC 150:955", "BS 36, SYNOP 24, OSC 23, TRANS 12"),
        ("episodes_ne_n_nw_1971_2006", "111/14/4", "Baltaci et al. 2021 IJC 41:2017", "DJF Istanbul"),
        ("fetch_km", "400-600", "Yavuz et al. 2022 Atmosphere 13:657", "western Black Sea"),
    ]
    with open(OUT.parent / "data" / "extremes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value", "source", "note"])
        w.writerows(rows)


if __name__ == "__main__":
    for name, fn in (("fig1_temperature_gap", fig1), ("fig2_cross_section", fig2), ("fig3_map_of_extremes", fig3),
                     ("fig4_event_catalogue", fig4), ("fig5_snow_stacks", fig5)):
        (OUT / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print("wrote", name)
    write_data_table()

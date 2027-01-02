#!/usr/bin/env python
"""Slides of the results IFS -> Global DT -> limited-area models (LAMs) in the ECMWF PowerPoint template.

Figures come from results/lam_vs_gdt_summary (plot_chain_slides.py, plot_lam_summary.py) and from the result
folder of each scorecard; the tables are read from the scorecard CSVs. The template is taken from an
existing presentation (--template), whose slides are removed.

With --all-stations the results and figures with the coastal and WOW stations are used (see plot_lam_summary.py).

Usage: python scripts/make_lam_results_pptx.py [--all-stations] [--template FILE.pptx] [--out FOLDER] [--name FILE.pptx]
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from scipy.spatial import cKDTree

from plot_chain_slides import HEAD, LONGRUNS, SDFOR, compare, daily, mean_change, station_errors
from plot_lam_summary import BIAS_LIMIT, CMAP, MODELS, OPTIONS, OUT, REPO, TERRAIN, add_arguments, load, output_folder, plt, result_dir

FIG = REPO / OUT                            # changed by --all-stations and --out
TEMPLATE = "/etc/ecmwf/nfs/dh1_2_perm_a/moeg/EMS/EMS2019/EMS2019_EGascon.pptx"
RED = RGBColor(0xC0, 0, 0)
BLUE, LIGHT_BLUE, LIGHT_RED, GREY = "#7FA8E0", "#D3E3F5", "#F6D3CB", "#E9E9E9"
SYSTEMS = ["IFS", "Global DT", *MODELS.values()]


def station_figure(f):
    """Map of the wind stations of November 2024 by terrain class."""
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    x = daily("202411", "mx10ff_hourly_fixed12", "lam", "HAR").drop_duplicates(["lat", "lon"])
    fig = plt.figure(figsize=(5.6, 6))
    ax = fig.add_subplot(projection=ccrs.LambertConformal(8, 49))
    ax.set_extent([-3, 18.5, 41.5, 59], ccrs.PlateCarree())
    ax.add_feature(cf.LAND.with_scale("50m"), fc="#f2f2f2")
    ax.add_feature(cf.COASTLINE.with_scale("50m"), lw=0.6)
    for (t, (lo, hi)), c in zip(SDFOR.items(), ("tab:green", "tab:orange", "tab:purple")):
        g = x[(x["sdfor"] >= lo) & (x["sdfor"] < hi)]
        ax.scatter(g["lon"], g["lat"], s=11, c=c, transform=ccrs.PlateCarree(), label=f"{t} ({len(g)})", zorder=4)
    ax.legend(loc="upper left", fontsize=11, markerscale=1.8)
    fig.savefig(f, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grid_figure(f, n):
    """Square with n x n grid boxes."""
    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    for k in range(n + 1):
        ax.plot([k, k], [0, n], c="#064E83", lw=1.8 if n < 10 else 0.8)
        ax.plot([0, n], [k, k], c="#064E83", lw=1.8 if n < 10 else 0.8)
    ax.set(xlim=(0, n), ylim=(0, n), facecolor="#D3E3F5")
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), n, n, fc="#EEF4FB", zorder=0))
    fig.savefig(f, dpi=200, facecolor="white")
    plt.close(fig)


def terrain_figure(f):
    """Schematic profiles of flat, hilly and complex terrain, with the colours of the station map."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 1.5))
    x = np.linspace(0, 1, 400)
    profile = [0.12 + 0.02 * np.sin(9 * x), 0.25 + 0.12 * np.sin(17 * x) + 0.05 * np.sin(31 * x + 1),
               0.2 + 0.7 * np.interp(x, [0, .12, .2, .34, .42, .55, .63, .78, .86, 1], [.1, .6, .35, 1, .5, .85, .3, .95, .45, .2])]
    for ax, y, c in zip(axes, profile, ("tab:green", "tab:orange", "tab:purple")):
        ax.fill_between(x, 0, y, color=c, alpha=0.55, lw=0)
        ax.plot(x, y, c=c, lw=2)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, 0.12)
    fig.savefig(f, dpi=200, facecolor="white")
    plt.close(fig)


def verdicts():
    """Rows of the summary table: [event, then for Global DT vs IFS and LAMs vs Global DT, by terrain: symbol of ETS and of twMAE]."""
    groups = ([("gdt", None)], [("lam", m) for m in MODELS])
    keys = [(e, c, s, m, k) for _, e, rows in LONGRUNS for c, *_ in rows for g in groups for s, m in g for k in ("ETS", "twMAE")]
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(compare, keys))

    def symbol(cells, better):
        v, need = [c[0] for c in cells], min(2, len(cells))
        up, down = (sum(c[1] and k * c[0] > 0 for c in cells) for k in (better, -better))
        if not up and not down:
            return "="
        if (up and down) or up + down < need:
            return "+/−"
        return ("+" if up else "−") * (1 if abs(np.mean(v)) < 10 else 2)

    return [[f"{name}, {head}"] + [symbol([res[(e, c, s, m, k)][t] for s, m in g], b) for g in groups for t in TERRAIN for k, b in (("ETS", 1), ("twMAE", -1))]
            for head, e, rows in LONGRUNS for c, name, _ in rows]


def five(exp, cfg, terrain, score):
    """Mean of forecast days 1 and 2 for IFS, Global DT and the three LAMs."""
    g = load(exp, cfg, "gdt", None, terrain)
    return [g[score + "_fc1"].mean(), g[score + "_fc2"].mean()] + [load(exp, cfg, "lam", m, terrain)[score + "_fc2"].mean() for m in MODELS]


def sample(exp, cfgs, model):
    """(start dates, number of stations as text) of the LAM vs Global DT comparisons cfgs."""
    x = [daily(exp, c, "lam", model) for c in cfgs]
    n = sorted({k.groupby(["lat", "lon"]).ngroups for k in x})
    return str(max(k["date"].nunique() for k in x)), str(n[0]) if len(n) == 1 else f"{n[0]}-{n[-1]}"


def wow_effect():
    """ETS differences (%) of strong wind, November 2024, as (value, significant): {(comparison, terrain): (without WOW, with WOW)}."""
    res = {}
    for name, s, m in [("Global DT vs IFS", "gdt", None)] + [(f"{n} vs Global DT", "lam", k) for k, n in MODELS.items()]:
        both = []
        for OPTIONS["wow_wind"] in (False, True):
            both.append(compare(("202411", "mx10ff_hourly_fixed12", s, m))[1])
        OPTIONS["wow_wind"] = False
        res.update({(name, t): tuple(b[t][:2] for b in both) for t in TERRAIN})
    return res


def wow_neighbours(cfg, km=10):
    """WOW stations and the nearest standard station within km, same dates: number of WOW stations and the mean
    daily value observed at the standard and WOW stations, and forecast by the Global DT at both."""
    OPTIONS["wow_wind"] = True
    x = daily("202411", cfg, "gdt", None)
    OPTIONS["wow_wind"] = False
    wow = pd.to_numeric(x["id"]).between(4_200_000_000, 4_299_999_999)
    x = x.merge(x.loc[wow, ["date", "day"]].drop_duplicates())
    st = x.drop_duplicates("id")
    wow = pd.to_numeric(st["id"]).between(4_200_000_000, 4_299_999_999)
    a, b = (np.radians(st.loc[k, ["lat", "lon"]].to_numpy(float)) for k in (wow, ~wow))
    d, i = cKDTree(xyz(b)).query(xyz(a))
    pairs = pd.DataFrame({"id": st.loc[wow, "id"].to_numpy()[6371 * d <= km], "near": st.loc[~wow, "id"].to_numpy()[i[6371 * d <= km]]})
    p = x.merge(pairs, on="id").merge(x[["id", "date", "day", "o", "b"]].rename(columns={"id": "near", "o": "o2", "b": "b2"}), on=["near", "date", "day"])
    return p["id"].nunique(), p["o2"].mean(), p["o"].mean(), p["b2"].mean(), p["b"].mean()


def xyz(p):
    return np.column_stack([np.cos(p[:, 0]) * np.cos(p[:, 1]), np.cos(p[:, 0]) * np.sin(p[:, 1]), np.sin(p[:, 0])])


def sign(v):
    r = f"{v:+.1f}".replace("-", "−")
    return "0.0" if r[1:] == "0.0" else r


class Slides:
    def __init__(self, template):
        self.p = Presentation(template)
        ids = self.p.slides._sldIdLst
        for e in list(ids):
            self.p.part.drop_rel(e.rId)
            ids.remove(e)
        self.layout = {l.name: l for l in self.p.slide_layouts}
        for e in self.layout["Title Slide"]._element.iter(qn("a:t")):       # date of the old presentation
            if e.text and e.text.strip()[-4:].isdigit():
                e.text = f"© ECMWF {datetime.now():%B} {datetime.now().day}, {datetime.now().year}" if "ECMWF" in e.text else f"{datetime.now():%B} {datetime.now().day}, {datetime.now().year}"

    def add(self, title, bullets=None, pos=(0.6, 1.1, 12.0, 5.5), size=20):
        """bullets: list of strings; a leading '- ' makes a second level, **text** is bold red."""
        s = self.p.slides.add_slide(self.layout["Title and Content narrow margins"])
        t = s.shapes.title
        t.left, t.top, t.width, t.height = (Inches(v) for v in (0.6, 0.3, 12.0, 0.55))
        t.text_frame.text = title
        body = next(p for p in s.placeholders if p.placeholder_format.idx == 14)
        if bullets:
            body.left, body.top, body.width, body.height = (Inches(v) for v in pos)
            self.fill(body.text_frame, bullets, size)
        else:
            body._element.getparent().remove(body._element)
        num = next(p for p in s.slide_layout.placeholders if p.placeholder_format.idx == 10)
        s.shapes._spTree.append(copy.deepcopy(num._element))
        return s

    def fill_box(self, s, bullets, pos, size):
        """Bullets in the text placeholder of the layout, on a slide that was made without them."""
        ph = next(p for p in s.slide_layout.placeholders if p.placeholder_format.idx == 14)
        s.shapes.clone_placeholder(ph)
        body = next(p for p in s.placeholders if p.placeholder_format.idx == 14)
        body.left, body.top, body.width, body.height = (Inches(v) for v in pos)
        self.fill(body.text_frame, bullets, size)

    @staticmethod
    def fill(tf, bullets, size):
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            sub = b.startswith("- ")
            p.level = int(sub)
            p.space_before = Pt(4 if sub else 10)
            for k, part in enumerate((b[2:] if sub else b).split("**")):
                if part:
                    r = p.add_run()
                    r.text = part
                    r.font.size = Pt(size - 2 if sub else size)
                    if k % 2:
                        r.font.bold = True
                        r.font.color.rgb = RED

    @staticmethod
    def text(s, x, y, w, h, t, size=14, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        b.text_frame.word_wrap = True
        b.text_frame.vertical_anchor = anchor
        for i, line in enumerate(t.split("\n")):
            p = b.text_frame.paragraphs[0] if i == 0 else b.text_frame.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.size = Pt(size)
            r.font.bold = bold
        return b

    @staticmethod
    def box(s, x, y, w, h, t, fill, size=16, bold=False, colour="#000000", line=None, width=1):
        """Plain rectangle with centred text."""
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        b.shadow.inherit = False
        b.fill.solid()
        b.fill.fore_color.rgb = RGBColor.from_string(fill.lstrip("#").upper())
        if line:
            b.line.color.rgb = RGBColor.from_string(line.lstrip("#").upper())
            b.line.width = Pt(width)
        else:
            b.line.fill.background()
        tf = b.text_frame
        tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        for i, row in enumerate(t.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            q = p.add_run()
            q.text, q.font.size, q.font.bold, q.font.color.rgb = row, Pt(size), bold, RGBColor.from_string(colour.lstrip("#").upper())

    @staticmethod
    def arrow(s, x, y, w=0.4, h=0.3):
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        a.shadow.inherit = False
        a.fill.solid()
        a.fill.fore_color.rgb = RGBColor(0x06, 0x4E, 0x83)
        a.line.fill.background()

    def chain(self, s, y, steps, fill, label=None, x=0.6, total=12.1, h=0.8, size=16):
        """Row of boxes joined by arrows, with an optional label at the left."""
        if label:
            self.text(s, x, y, 1.6, h, label, size, True, anchor=MSO_ANCHOR.MIDDLE)
            x, total = x + 1.65, total - 1.65
        w = (total - 0.6 * (len(steps) - 1)) / len(steps)
        for i, t in enumerate(steps):
            self.box(s, x + i * (w + 0.6), y, w, h, t, fill if isinstance(fill, str) else fill[i], size)
            if i:
                self.arrow(s, x + i * (w + 0.6) - 0.5, y + h / 2 - 0.15)

    @staticmethod
    def picture(s, path, x, y, w, h, alt, crop=(0, 0)):
        """Picture fitted and centred in the box; crop = fraction removed at the top and at the bottom."""
        W, H = Image.open(path).size
        ratio = W / (H * (1 - sum(crop)))
        pw, ph = (w, w / ratio) if w / h < ratio else (h * ratio, h)
        p = s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
        p.crop_top, p.crop_bottom = crop
        p._element.nvPicPr.cNvPr.set("descr", alt)

    @staticmethod
    def table(s, x, y, widths, heights, rows, size=16, red=(), fills={}, bold=(), head=None):
        """Standard PowerPoint table; red: cells (row, column) in bold red; bold: cells in bold; head: size of the header row; fills: {(row, column): (cell colour, text colour)}."""
        t = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(sum(heights))).table
        for j, w in enumerate(widths):
            t.columns[j].width = Inches(w)
        for i, (h, row) in enumerate(zip(heights, rows)):
            t.rows[i].height = Inches(h)
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                for k, line in enumerate(v.split("\n")):
                    p = c.text_frame.paragraphs[0] if k == 0 else c.text_frame.add_paragraph()
                    p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                    r = p.add_run()
                    r.text = line
                    r.font.size = Pt(head if head and i == 0 else size)
                    if (i, j) in bold:
                        r.font.bold = True
                    if (i, j) in red:
                        r.font.bold = True
                        r.font.color.rgb = RED
                    if (i, j) in fills:
                        r.font.color.rgb = RGBColor.from_string(fills[i, j][1].lstrip("#").upper())
                if (i, j) in fills:
                    c.fill.solid()
                    c.fill.fore_color.rgb = RGBColor.from_string(fills[i, j][0].lstrip("#").upper())

    def save(self, f):
        c = self.p.core_properties
        c.title = "Extreme events in the IFS, the Global DT and limited-area models"
        c.author = c.last_modified_by = "Estibaliz Gascon"
        c.subject = c.keywords = c.comments = c.category = ""
        c.created = c.modified = datetime.now()
        c.revision = 1
        rels = self.p.part.package._rels
        for k, r in list(rels.items()):                                    # properties and preview picture of the old presentation
            if r.reltype.endswith(("/extended-properties", "/thumbnail", "/custom-properties")):
                rels.pop(k)
        self.p.save(f)


def build(template, out):
    d = Slides(template)
    station_figure(FIG / "stations_terrain.png")
    terrain_figure(FIG / "scheme_terrain.png")
    for n in (2, 4, 24):
        grid_figure(FIG / f"scheme_grid{n}.png", n)

    s = d.p.slides.add_slide(d.layout["Title Slide"])
    for ph in list(s.placeholders):
        t = {10: "Extreme events in the IFS, the Global DT and limited-area models", 11: "Verification against station observations", 12: "Estíbaliz Gascón", 13: "ECMWF"}.get(
            ph.placeholder_format.idx)
        if t is None:
            ph._element.getparent().remove(ph._element)
            continue
        ph.text_frame.text = t
        y, h = {10: (1.3, 1.3), 11: (2.85, 0.5), 12: (3.85, 0.45), 13: (4.35, 0.45)}[ph.placeholder_format.idx]
        ph.left, ph.top, ph.width, ph.height = Inches(1.3), Inches(y), Inches(10.7), Inches(h)

    s = d.add("1. Motivation", ["How much do we gain in each step?", "Same stations and dates in both (long runs)", "Results for flat, hilly and complex terrain"],
              (0.6, 4.8, 6.7, 1.7))
    for x, n, name, res in ((0.7, 2, "IFS", "about 9 km"), (3.05, 4, "Global DT", "about 4.4 km"), (5.4, 24, "LAMs", "down to 500-750 m")):
        d.text(s, x - 0.3, 0.95, 2.3, 0.4, name, 18, True, PP_ALIGN.CENTER)
        d.picture(s, FIG / f"scheme_grid{n}.png", x, 1.4, 1.7, 1.7, f"Grid boxes of the {name}")
        d.text(s, x - 0.3, 3.12, 2.3, 0.35, res, 14, align=PP_ALIGN.CENTER)
    for x in (2.52, 4.87):
        d.arrow(s, x, 2.1)
    d.box(s, 1.4, 3.6, 2.45, 0.42, "Step 1: Global DT vs IFS", HEAD[0], 12, True, "#FFFFFF")
    d.box(s, 3.95, 3.6, 2.5, 0.42, "Step 2: LAMs vs Global DT", HEAD[1], 12, True, "#FFFFFF")
    d.text(s, 0.4, 4.15, 7.0, 0.35, "LAMs: HARMONIE-AROME, AROME and ALARO (grid of the heatwave runs)", 12, align=PP_ALIGN.CENTER)
    d.picture(s, FIG / "stations_terrain.png", 7.5, 0.95, 5.3, 5.4, "Map of the stations by terrain class")
    d.text(s, 7.5, 6.35, 5.3, 0.4, "Stations used for wind, November 2024", 14, align=PP_ALIGN.CENTER)

    s = d.add("2. Data")
    jul, nov = ([c for c, *_ in rows] for _, _, rows in LONGRUNS)
    hw = {m: sample("heatwaveSummer26", jul[:2], m) for m in MODELS}
    d.table(s, 0.6, 1.1, [3.9, 1.25, 1.35, 1.12, 1.12, 1.12, 1.12, 1.12], [0.62] + [0.46] * 5,
            [["", "Start dates", "Stations", "Tmax\n≥ 30 °C", "Tmin\n≥ 20 °C", "Tmin\n≤ -5 °C", "Wind\n≥ 12 m/s", "Rain\n≥ 30 mm"],
             ["Long run July 2025", *sample("202507", jul, "HAR"), "x", "x", "", "x", "x"], ["Long run November 2024", *sample("202411", nov, "HAR"), "", "", "x", "x", ""],
             ["Heatwaves 2026 HARMONIE-AROME", *hw["HAR"], "x", "x", "", "", ""], ["Heatwaves 2026 AROME", *hw["ARO"], "x", "x", "", "", ""],
             ["Heatwaves 2026 ALARO", *hw["ALA"], "x", "x", "", "", ""]], 14)
    d.chain(s, 4.6, ["Forecasts from\n00 UTC, days 1-2", "Daily max. and min.,\nrain in 24 h", "2 m temperature\ncorrected for height", "Comparison with\nstations"], LIGHT_BLUE, h=0.95)
    d.text(s, 0.6, 5.75, 12.1, 0.7 if OPTIONS["all_stations"] else 0.4, "Coastal stations included.\nWOW (citizen) stations included for Tmin in November 2024 (11 complete days), not used for wind. No WOW data for 2025 and 2026." if OPTIONS["all_stations"]
           else "WOW stations not used. Coastal stations not used for temperature and rain.", 14)

    s = d.add("3. Scores")
    for x, title in ((0.6, "ETS: event detected?"), (4.75, "twMAE: how large is the error?"), (8.9, "Maps: mean absolute error")):
        d.text(s, x, 0.95, 4.0, 0.4, title, 16, True)
    d.table(s, 0.6, 1.4, [1.4, 1.15, 1.25], [0.38] * 3, [["", "Observed", "Not obs."], ["Forecast", "hit", "false alarm"], ["Not forec.", "miss", "-"]], 13,
            fills={(1, 1): (BLUE, "#000000"), (1, 2): (LIGHT_RED, "#000000"), (2, 1): (LIGHT_RED, "#000000")})
    d.table(s, 4.75, 1.4, [1.45, 0.75, 0.75, 0.85], [0.38] * 4, [["T ≥ 30 °C", "Obs.", "Forec.", "Error"], ["Hit", "32", "35", "3"], ["Miss", "32", "28", "2"], ["False alarm", "28", "31", "1"]], 13)
    d.table(s, 8.9, 1.4, [1.45, 0.75, 0.75, 0.85], [0.38] * 3, [["All days", "Obs.", "Forec.", "Error"], ["Day 1", "31", "28", "3"], ["Day 2", "25", "26", "1"]], 13)
    for x, a, b in ((0.6, "Difference in %:\n(new - reference) / (1 - reference)", "Positive is better"), (4.75, "Only the part above the threshold counts\n(new - reference) / reference", "Negative is better"),
                    (8.9, "Difference in %:\n(new - reference) / reference", "Negative is better")):
        d.text(s, x, 2.93, 4.0, 0.52, a, 12)
        d.text(s, x, 3.42, 4.0, 0.38, b, 15, True).text_frame.paragraphs[0].runs[0].font.color.rgb = RED
    d.text(s, 0.6, 3.95, 1.7, 0.5, "Colours", 18, True, anchor=MSO_ANCHOR.MIDDLE)
    d.box(s, 2.4, 3.95, 3.2, 0.5, "better than the reference", BLUE)
    d.box(s, 5.9, 3.95, 3.2, 0.5, "worse than the reference", "#E58B78")
    d.box(s, 9.4, 3.95, 3.2, 0.5, "significant (95 %)", "#FFFFFF", line="#000000", width=3)
    d.text(s, 0.6, 4.95, 1.7, 0.9, "Terrain", 18, True, anchor=MSO_ANCHOR.MIDDLE)
    d.picture(s, FIG / "scheme_terrain.png", 2.4, 4.75, 10.2, 1.27, "Schematic profiles of flat, hilly and complex terrain")
    for x, a in ((2.4, "Flat: < 40 m"), (5.9, "Hilly: 40-120 m"), (9.4, "Complex: ≥ 120 m")):
        d.text(s, x, 6.02, 3.2, 0.38, a, 16, align=PP_ALIGN.CENTER)
    d.text(s, 2.4, 6.38, 10.2, 0.32, "Standard deviation of the sub-grid orography", 12, align=PP_ALIGN.CENTER)

    def figure(title, f, alt, crop=(0, 0), y=0.9, h=5.9):
        s = d.add(title)
        d.picture(s, FIG / f, 0.4, y, 12.6, h, alt, crop)
        return s

    figure("4. Long runs: difference in ETS (%), days 1-2", "slide_heatmap_longruns.png", "Difference in ETS by event and terrain", (0.145, 0))
    figure("4. Long runs: difference in twMAE (%), days 1-2", "slide_heatmap_twmae_longruns.png", "Difference in twMAE by event and terrain", (0.145, 0))
    figure("Daily maximum wind, November 2024", "slide_map_wind.png", "Difference in wind error at each station", (0.148, 0))
    figure("Daily maximum wind, November 2024: by terrain", "slide_map_terrain_wind.png", "Difference in wind error by terrain", (0.125, 0))

    if OPTIONS["all_stations"]:
        s = d.add("Why are the WOW stations not used for wind?")
        e = wow_effect()
        names = list(dict.fromkeys(k[0] for k in e))
        rows, fills, bold = [["ETS difference (%)"] + ["without", "with WOW"] * 3], {}, []
        for i, n in enumerate(names, 1):
            rows.append([n])
            for k, t in enumerate(TERRAIN):
                for w, (v, sig) in enumerate(e[n, t]):
                    rgb = CMAP(0.5 + 0.5 * np.clip(v / 20, -1, 1))[:3]
                    rows[-1].append("0" if abs(v) < 0.5 else f"{v:+.0f}".replace("-", "−"))
                    fills[i, 1 + 2 * k + w] = "#" + "".join(f"{round(255 * q):02X}" for q in rgb), "#FFFFFF" if np.dot(rgb, (0.3, 0.59, 0.11)) < 0.5 else "#000000"
                    if sig:
                        bold.append((i, 1 + 2 * k + w))
        for k, t in enumerate(TERRAIN):
            d.box(s, 4.2 + 2.84 * k, 0.95, 2.8, 0.36, t.capitalize(), HEAD[1], 14, True, "#FFFFFF")
        d.table(s, 0.6, 1.33, [3.6] + [1.42] * 6, [0.36] * 5, rows, 14, fills=fills, bold=bold)
        d.text(s, 0.6, 3.14, 12.1, 0.32, "Wind ≥ 12 m/s, November 2024, days 1-2. Bold: significant (95 %)", 11)
        (n, w2, w1, g2, g1), (n2, t2, t1, h2, h1) = wow_neighbours("mx10ff_hourly_fixed12"), wow_neighbours("mn2t_hourly_fixedm5")
        d.table(s, 0.6, 3.6, [4.6, 2.2, 2.2], [0.58] + [0.4] * 4,
                [["WOW and nearest standard station\n(less than 10 km, same days)", "Standard", "WOW"], ["Observed maximum wind (m/s)", f"{w2:.1f}", f"{w1:.1f}"],
                 ["Global DT maximum wind (m/s)", f"{g2:.1f}", f"{g1:.1f}"], ["Observed minimum temperature (°C)", f"{t2:.1f}", f"{t1:.1f}"], ["Global DT minimum temperature (°C)", f"{h2:.1f}", f"{h1:.1f}"]],
                14, red={(1, 2)})
        print(f"WOW pairs: wind {n} stations, temperature {n2} stations")
        d.text(s, 0.6, 5.8, 9.0, 0.32, f"{n} WOW stations for wind and {n2} for temperature", 11)
        d.box(s, 9.9, 3.6, 2.8, 1.0, "WOW wind is less than half\nof the wind measured nearby", LIGHT_RED, 13)
        d.box(s, 9.9, 4.75, 2.8, 1.0, "WOW temperature agrees\nwith the stations nearby", LIGHT_BLUE, 13)
        d.fill_box(s, ["WOW stations **not used for wind**, but kept for minimum temperature"], (0.6, 6.15, 12.1, 0.5), 18)

    def pct(v):
        return [f"{100 * k:.0f}" if 100 * k >= 0.5 else "< 1" for k in v]

    wind = ("202411", "mx10ff_hourly_fixed12", "complex")
    s = d.add("Why is the wind better in complex terrain?")
    d.table(s, 0.6, 1.2, [4.1, 1.35, 1.6, 2.35, 1.35, 1.35], [0.44] * 5,
            [["Wind ≥ 12 m/s, November 2024", *SYSTEMS], ["Events detected (%)", *pct(five(*wind, "POD"))], ["False alarms (%)", "*", "*", *pct(five(*wind, "FAR")[2:])],
             ["Mean error (m/s)", *[sign(v) for v in five(*wind, "bias")]], ["twMAE (m/s)", *[f"{v:.2f}" for v in five(*wind, "twMAE")]]])
    d.text(s, 0.6, 3.42, 8, 0.35, "* very few events forecast", 12)
    d.chain(s, 3.95, ["Wind about 2 m/s\ntoo weak", "12 m/s almost\nnever forecast", "Events not\ndetected"], LIGHT_RED, "IFS and\nGlobal DT", h=0.95)
    d.chain(s, 5.25, ["Wind about 1 m/s\ntoo weak", "12 m/s forecast\nmore often", "Around 20 % detected, but\ntwMAE almost the same"], LIGHT_BLUE, "LAMs", h=0.95)

    figure("Daily maximum temperature, July 2025", "slide_map_heat.png", "Difference in maximum temperature error at each station", (0.148, 0))
    figure("Daily maximum temperature, July 2025: by terrain", "slide_map_terrain_heat.png", "Difference in maximum temperature error by terrain", (0.125, 0))

    hot = ("202507", "mx2t_hourly_fixed30")
    s = d.add("Hot days (Tmax ≥ 30 °C), July 2025")
    d.table(s, 0.6, 1.0, [4.1, 1.35, 1.6, 2.35, 1.35, 1.35], [0.38] * 8,
            [["", *SYSTEMS]] + [[f"{t.capitalize()}: {n}", *(pct if sc != "bias" else lambda q: [sign(k) for k in q])(five(*hot, t, sc))]
                                for t in ("flat", "complex") for sc, n in (("POD", "events detected (%)"), ("FAR", "false alarms (%)"))]
            + [["Flat: mean error (°C)", *[sign(k) for k in five(*hot, "flat", "bias")]]]
            + [[f"{t.capitalize()}: twMAE (°C)", *[f"{k:.2f}" for k in five(*hot, t, "twMAE")]] for t in ("flat", "complex")], 15, red={(2, 3), (2, 4), (6, 3), (6, 4)})
    lam = pct(five(*hot, "complex", "POD")[2:])
    d.chain(s, 4.25, ["HARMONIE-AROME and\nAROME too warm", "Almost half of the forecast\nevents are false alarms", "ETS and twMAE worse\nthan the Global DT"], LIGHT_RED, "Flat", h=0.85)
    d.chain(s, 5.3, ["Global DT misses half\nof the hot days", f"LAMs detect {min(lam)}-{max(lam)} %,\nwith more false alarms", "ETS better,\nbut twMAE worse"], [LIGHT_BLUE, LIGHT_BLUE, GREY], "Complex", h=0.85)

    figure("Daily minimum temperature, November 2024", "slide_map_cold.png", "Difference in minimum temperature error at each station", (0.148, 0))
    figure("Daily minimum temperature, November 2024: by terrain", "slide_map_terrain_cold.png", "Difference in minimum temperature error by terrain", (0.125, 0))

    s = d.add("5. Heatwaves summer 2026: difference in ETS (%), days 1-2", ["Hot days in complex terrain: Global DT worse than the IFS, AROME and ALARO better than the Global DT",
                                                                          "Each LAM was run for different heatwaves and areas, so **they cannot be compared with each other**",
                                                                          "ALARO has only 7 dates. † Fewer than 50 observed events in one of the days"], (0.6, 5.1, 12.0, 1.7), 16)
    d.picture(s, FIG / "slide_heatmap_heatwaves.png", 0.6, 0.9, 12.1, 4.15, "Difference in ETS for hot days and warm nights in the heatwave forecasts", (0.145, 0.27))
    s = d.add("5. Heatwaves summer 2026: difference in twMAE (%), days 1-2", ["Hilly and complex terrain: AROME and ALARO also have smaller errors than the Global DT for hot days",
                                                                             "Here ETS and twMAE agree, but in the long run of July twMAE was worse for the three LAMs",
                                                                             "† Fewer than 50 observed events in one of the days"], (0.6, 5.1, 12.0, 1.7), 16)
    d.picture(s, FIG / "slide_heatmap_twmae_heatwaves.png", 0.6, 0.9, 12.1, 4.15, "Difference in twMAE for hot days and warm nights in the heatwave forecasts", (0.145, 0.27))

    s = d.add("6. Mean error (forecast - observation)")
    cases = [("202507", "mx2t_hourly_fixed30", "flat", "Tmax, July, flat (°C)"), ("202411", "mx10ff_hourly_fixed12", "complex", "Max wind, November, complex (m/s)"),
             ("202411", "mn2t_hourly_fixedm5", "complex", "Tmin, November, complex (°C)"), ("202507", "mn2t_hourly_fixed20", "complex", "Tmin, July, complex (°C)"),
             ("202507", "tp24_fixed30", "complex", "Rain 24 h, July, complex (mm)")]
    notes = ["LAMs too warm", "All too weak, LAMs less", "HARMONIE-AROME and AROME too cold", "LAMs too cold", "LAMs too dry"]
    values = [five(e, c, t, "bias") for e, c, t, _ in cases]
    fills = {}
    for i, row in enumerate(values, 1):
        for j, v in enumerate(row, 1):
            rgb = plt.cm.RdBu_r(0.5 + 0.5 * np.clip(v / BIAS_LIMIT, -1, 1))[:3]
            fills[i, j] = "#" + "".join(f"{round(255 * k):02X}" for k in rgb), "#FFFFFF" if np.dot(rgb, (0.3, 0.59, 0.11)) < 0.5 else "#000000"
    d.table(s, 0.6, 1.2, [3.2, 0.95, 1.25, 2.15, 1.05, 1.05, 2.45], [0.5] + [0.68] * 5,
            [["", *SYSTEMS, ""]] + [[c[3], *[sign(v) for v in row], n] for c, row, n in zip(cases, values, notes)], 14, fills=fills)
    d.box(s, 0.6, 5.45, 2.3, 0.45, "forecast too high", "#EF9B7A", 14)
    d.box(s, 3.1, 5.45, 2.3, 0.45, "forecast too low", "#87BEDA", 14)
    d.text(s, 5.6, 5.45, 7.1, 0.45, "Here the colours show the sign of the error, not better or worse", 14, anchor=MSO_ANCHOR.MIDDLE)

    s = d.add("Summary")
    shade = {"++": ("#5B87D6", "#FFFFFF"), "+": ("#C5D9F3", "#000000"), "=": ("#EFEFEF", "#000000"), "+/−": ("#FFFFFF", "#000000"), "−": ("#F6D3CB", "#000000"), "−−": ("#C8503C", "#FFFFFF")}
    rows = verdicts()
    for row in rows:
        print("  ".join(f"{k:12s}" for k in row))
    cw = 0.76
    for g, name in enumerate(("Global DT vs IFS", "LAMs vs Global DT")):
        d.box(s, 3.6 + 6 * cw * g, 0.9, 6 * cw - 0.04, 0.36, name, HEAD[g], 15, True, "#FFFFFF")
        for k, name in enumerate(TERRAIN):
            d.box(s, 3.6 + (6 * g + 2 * k) * cw, 1.29, 2 * cw - 0.04, 0.32, name, GREY, 13, True)
    d.table(s, 0.6, 1.64, [3.0] + [cw] * 12, [0.34] + [0.4] * 6, [[""] + ["ETS", "twMAE"] * 6] + rows, 14, head=10,
            fills={(i, j): shade[k] for i, row in enumerate(rows, 1) for j, k in enumerate(row) if j}, bold={(i, j) for i in range(1, 7) for j in range(1, 13)})
    for k, (a, name) in enumerate((("++", "better"), ("+", "slightly better"), ("=", "similar"), ("−", "slightly worse"), ("−−", "worse"), ("+/−", "mixed"))):
        d.box(s, 0.6 + 2.05 * k, 4.5, 0.5, 0.3, a, shade[a][0], 12, True, shade[a][1], line="#BBBBBB", width=0.5)
        d.text(s, 1.1 + 2.05 * k, 4.48, 1.5, 0.34, name, 12, anchor=MSO_ANCHOR.MIDDLE)
    d.text(s, 0.6, 4.83, 12.1, 0.3, "Days 1-2. Better / worse: significant, for the LAMs in at least two of the three. Slightly: less than 10 %. Similar: not significant. Mixed: one LAM or opposite signs.", 11)
    change = []                                                     # wind error of the LAMs in complex terrain
    for m in MODELS:
        g, x = (k[k["sdfor"] >= SDFOR["complex"][0]] for k in station_errors("202411", "mx10ff_hourly_fixed12", "lam", m))
        change.append(round(-mean_change(g, x)[0]))
    print("wind error of the LAMs in complex terrain, reduction in %:", change)
    lo, hi = min(change), max(change)
    d.fill_box(s, ["Hot days in complex terrain: the LAMs detect more events, but with larger errors in July. In the heatwaves AROME and ALARO are better in both scores",
                   f"Wind in complex terrain: more events detected, similar twMAE, mean absolute error {'30' if (lo, hi) == (29, 30) else lo if lo == hi else f'{lo}-{hi}'} % smaller (November)",
                   "To do: LAMs directly against the IFS, more months, effect of removing the mean error"], (0.6, 5.1, 12.1, 1.65), 16)

    # ------------------------------------------------------------------ extra slides
    d.add("Extra slides: original scorecards", ["Complete scorecards for July 2025, November 2024 and the heatwaves", "Mean errors", "ETS scorecards of each comparison"])
    figure("Scorecard July 2025", "lam_summary_202507.png", "Complete scorecard July 2025", (0.055, 0))
    figure("Scorecard November 2024", "lam_summary_202411.png", "Complete scorecard November 2024", (0.07, 0))
    figure("Scorecard heatwaves 2026", "lam_summary_heatwaveSummer26.png", "Complete scorecard of the heatwave forecasts", (0.09, 0))
    figure("Mean errors", "lam_summary_bias.png", "Mean errors of all periods", (0.07, 0))

    def one(exp, cfg, step, m):
        f, = result_dir(exp, cfg, step, m).glob("heatmap_smooth_ETS_*_all_conditions.png")
        return f

    chain = [("Global DT vs IFS", "gdt", None)] + [(f"{n} vs Global DT", "lam", m) for m, n in MODELS.items()]
    for title, exp, evs in (("ETS scorecards, July 2025", "202507", [("mx2t_hourly_fixed30", "Tmax ≥ 30 °C"), ("mn2t_hourly_fixed20", "Tmin ≥ 20 °C"), ("mx10ff_hourly_fixed12", "Wind ≥ 12 m/s"),
                                                                    ("tp24_fixed30", "Rain ≥ 30 mm")]),
                            ("ETS scorecards, November 2024", "202411", [("mn2t_hourly_fixedm5", "Tmin ≤ -5 °C"), ("mx10ff_hourly_fixed12", "Wind ≥ 12 m/s"), ("tp24_fixed30", "Rain ≥ 30 mm")])):
        s = d.add(title)
        h = 5.55 / len(evs)
        for j, (name, st, m) in enumerate(chain):
            d.text(s, 1.85 + j * 2.8, 0.88, 2.8, 0.35, name, 11, True, PP_ALIGN.CENTER)
            for i, (cfg, a) in enumerate(evs):
                d.picture(s, one(exp, cfg, st, m), 1.9 + j * 2.8, 1.25 + i * h, 2.7, h - 0.05, f"{a}, {name}")
        for i, (cfg, a) in enumerate(evs):
            d.text(s, 0.4, 1.25 + i * h, 1.5, h, a, 13, True, anchor=MSO_ANCHOR.MIDDLE)
    s = d.add("ETS scorecards, heatwaves 2026")
    hw = [(c, a, st) for c, a in (("mx2t_hourly_fixed30", "Tmax ≥ 30 °C"), ("mn2t_hourly_fixed20", "Tmin ≥ 20 °C")) for st in ("gdt", "lam")]
    for i, (c, a, st) in enumerate(hw):
        d.text(s, 0.4, 1.25 + i * 1.39, 2.4, 1.39, a + ("\nGlobal DT vs IFS" if st == "gdt" else "\nLAM vs Global DT"), 13, True, anchor=MSO_ANCHOR.MIDDLE)
    for j, (m, n) in enumerate(MODELS.items()):
        d.text(s, 2.9 + j * 3.3, 0.88, 3.2, 0.35, f"{n} events", 11, True, PP_ALIGN.CENTER)
        for i, (c, a, st) in enumerate(hw):
            d.picture(s, one("heatwaveSummer26", c, st, m), 2.9 + j * 3.3, 1.25 + i * 1.39, 3.2, 1.34, f"{a}, {n} events")
    d.save(out)
    print(out, f"{len(d.p.slides)} slides, {Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", default=TEMPLATE)
    ap.add_argument("--name", help="file name, default LAM_GlobalDT_IFS_extremes[_allstations]_v2.pptx")
    add_arguments(ap)
    a = ap.parse_args()
    FIG = output_folder(a)
    build(a.template, FIG / (a.name or f"LAM_GlobalDT_IFS_extremes{'_allstations' if a.all_stations else ''}_v2.pptx"))

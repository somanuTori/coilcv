"""Explanatory figures for the thesis and the repository (Ukrainian and English versions).

fig1_physical_setup   - the machine, camera, light and what is measured where (physical side)
fig2_program_levels   - the software pipeline split by measurement level (program side)
fig3_real_walkthrough - every stage of the tracker on a real recording (T02_15cm_003)

    python scripts/make_diagrams.py                # both languages, docs/figures/
    python scripts/make_diagrams.py --lang uk
Fig. 3 needs the raw video and the full track CSV (local only); it is skipped if they are missing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "figures"

LANG = "en"


def T(en: str, uk: str) -> str:
    return uk if LANG == "uk" else en


# colours
COPPER, BRASS, STEEL, FOAM = "#c27a3a", "#d4b13f", "#c9ccd1", "#2b2d33"
GREEN, RED, BLUE, PURPLE, GREY = "#1a9850", "#d73027", "#2c6fbb", "#7b3fa0", "#6b6b6b"
TRACK_C, GAP_C, SYS_C, PROC_C = "#e8f1fb", "#fdf0e3", "#eef7ee", "#f3ecf8"


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}_{LANG}.{ext}", dpi=200, bbox_inches="tight")
    # Title-free copy for the thesis (LaTeX adds its own "Рисунок N.M" caption).
    titles = [t for t in fig.texts + [a for ax in fig.axes for a in ax.texts]
              if t.get_text().startswith(("Fig. ", "Рис. ", "coilcv - "))]
    if fig._suptitle is not None and fig._suptitle.get_text().startswith(("Fig. ", "Рис. ", "coilcv - ")):
        titles.append(fig._suptitle)
    for t in titles:
        t.set_visible(False)
    fig.savefig(OUT / f"{name}_{LANG}_notitle.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}_{LANG}.png")


def arrow(ax, p0, p1, color="k", lw=1.2, style="-|>", ms=10, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def dim(ax, x0, x1, y, text, color="k", fs=8, above=True):
    """Horizontal dimension line with arrows on both ends."""
    arrow(ax, (x0, y), (x1, y), color=color, style="<|-|>", ms=7, lw=0.9)
    ax.text((x0 + x1) / 2, y + (0.8 if above else -0.8), text, ha="center", va="bottom" if above else "top",
            fontsize=fs, color=color)


# =====================================================================================
# Fig. 0 - system architecture (hardware groups + data interfaces)
# =====================================================================================

def fig0_architecture() -> None:
    fig = plt.figure(figsize=(15, 6.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 66)
    ax.axis("off")

    def group(x, y, w, h, title, color, icon):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6", fc=color + "12",
                                    ec=color, lw=1.8))
        ax.add_patch(FancyBboxPatch((x + 1.2, y + h - 4.6), len(title) * 1.05 + 3, 3.6,
                                    boxstyle="round,pad=0.2,rounding_size=0.8", fc=color, ec=color))
        ax.text(x + 2.3, y + h - 2.8, title, color="w", fontsize=10, weight="bold", va="center")

    def comp(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc="w", ec=color, lw=1.3))
        ax.add_patch(Rectangle((x - 0.3, y + h - 3.1), w + 0.6, 3.4, color=color, alpha=0.9))
        ax.text(x + 1, y + h - 1.4, title, fontsize=8.8, weight="bold", color="w", va="center")
        ax.text(x + 1, y + h - 4.3, "\n".join("- " + l for l in lines), fontsize=7.6, va="top", linespacing=1.35)

    def link(p0, p1, text, color="#444", rad=0.0, off=(0, 1.2), style="-|>"):
        arrow(ax, p0, p1, color=color, lw=1.3, ms=11, style=style, connectionstyle=f"arc3,rad={rad}")
        ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, fontsize=7.6, ha="center",
                color=color, bbox=dict(fc="w", ec="none", pad=0.6))

    M, C, P, O = "#b35806", "#2c6fbb", "#1a9850", "#7b3fa0"
    group(2, 6, 34, 54, T("Winding machine", "Намотувальний верстат"), M, "*")
    comp(5, 41, 28, 12, T("Spindle + bobbin", "Шпиндель + каркас"), [T("n = 150-300 rpm", "n = 150-300 об/хв"),
         T("slot L = 11.1 mm", "паз L = 11.1 мм")], M)
    comp(5, 25, 28, 12, T("Traverse + nozzle", "Траверса + сопло"), [T("brass wire guide", "латунний дротовід"),
         T("55.5 turns / layer", "55.5 витка / шар")], M)
    comp(5, 9, 28, 12, T("Wire feed", "Подача дроту"), [T("d_D = 0.2 mm", "d_D = 0.2 мм"),
         T("tensioner, counterTorque 40", "натяг, counterTorque 40")], M)
    link((19, 25), (19, 21.7), "", M, style="<|-")
    link((19, 41), (19, 37.7), "", M, style="<|-")

    group(44, 24, 26, 36, T("Camera rig", "Камера"), C, "o")
    comp(47, 41, 20, 12, T("Front camera", "Фронтальна камера"), [T("iPhone 15, 4K 60 fps", "iPhone 15, 4K 60 к/с"),
         T("15 cm, 90 / 75 deg", "15 см, 90 / 75°")], C)
    comp(47, 27, 20, 11, T("Light + background", "Світло + фон"), [T("lamp / side light", "лампа / бокове"),
         T("matte foam plate", "матовий поролон")], C)
    ax.add_patch(FancyBboxPatch((47, 8), 20, 9, boxstyle="round,pad=0.3,rounding_size=0.8", fc="w", ec=C, lw=1.2, ls="--"))
    ax.text(48, 15.5, T("Profile camera (planned)", "Камера профілю (план)"), fontsize=8.3, weight="bold", color=C, va="top")
    ax.text(48, 12.3, T("- k ~ 0.02 mm/px, N_D >= 10\n- enables the gap method", "- k ~ 0.02 мм/пікс, N_D >= 10\n- уможливлює метод зазорів"),
            fontsize=7.6, va="top")

    group(78, 6, 44, 54, T("Computer: coilcv", "Комп'ютер: coilcv"), P, ">")
    comp(81, 41, 18, 12, "coilcv.py assess", [T("reads setup table", "читає таблицю сетапу"), T("loops over videos", "цикл по відео")], P)
    comp(101, 41, 18, 12, T("Wire tracker", "Трекер дроту"), [T("wire x, lag, layers", "x дроту, відставання, шари"),
         T("displacement events", "події зміщення")], P)
    comp(81, 25, 18, 12, T("Process check", "Перевірка процесу"), [T("rpm, pitch,", "об/хв, крок,"), T("turns per layer", "витків на шар")], P)
    comp(101, 25, 18, 12, T("System params", "Параметри системи"), ["k, N_D, sigma_S", T("eq. (48)-(67)", "(48)-(67)")], P)
    comp(81, 9, 18, 12, T("Gap method", "Метод зазорів"), [T("eq. (10)-(47)", "(10)-(47)"), T("profile view only", "лише профіль")], P)
    comp(101, 9, 18, 12, T("Synthetic sim", "Синтетика"), [T("known ground truth", "відома істина"), T("validates both", "валідує обидва")], P)
    link((99, 47), (101, 47), "", P)
    link((110, 41), (110, 37.7), "", P)
    link((103, 41), (97, 37.7), "", P)

    group(128, 24, 20, 36, T("Outputs", "Результати"), O, "#")
    comp(130, 41, 16, 12, "report.md", [T("verdict per video", "висновок по відео"), T("what to change", "що змінити")], O)
    comp(130, 25, 16, 12, T("Tables + plots", "Таблиці + графіки"), ["summary.csv", "tracks, events"], O)
    ax.add_patch(FancyBboxPatch((130, 8), 16, 9, boxstyle="round,pad=0.3,rounding_size=0.8", fc="w", ec=O, lw=1.2, ls="--"))
    ax.text(131, 15.5, T("Project site", "Сайт проєкту"), fontsize=8.3, weight="bold", color=O, va="top")
    ax.text(131, 12.3, T("- results as JSON\n- setup planner", "- результати в JSON\n- планувальник сетапу"), fontsize=7.6, va="top")

    link((36, 47), (44, 47), T("image", "зображення"), "#555", off=(0, 1.6))
    link((70, 47), (78, 47), T("video\n.mov 4K 60 fps", "відео\n.mov 4K 60 к/с"), C, off=(0, 2.2))
    link((36, 20), (78, 20), T("machine program -> setup.csv\n(rpm, turns/layer, wire, slot, ROI)",
                               "програма верстата -> setup.csv\n(об/хв, витки/шар, дріт, паз, ROI)"), M, off=(0, -0.6))
    link((122, 47), (128, 47), "", O)
    link((122, 31), (128, 31), "", O)
    link((138, 24), (138, 17.5), T("JSON export", "експорт JSON"), O, off=(5.5, 0))
    ax.text(75, 63.5, T("coilcv - system architecture: hardware groups and the data that flows between them",
                        "coilcv - архітектура системи: апаратні групи і дані між ними"),
            ha="center", fontsize=12.5, weight="bold")
    ax.text(75, 1.2, T("Solid = used in this work; dashed = planned. Arrows are labelled with what flows along them.",
                       "Суцільна лінія - використано в роботі; пунктир - заплановано. Стрілки підписано даними, що по них передаються."),
            ha="center", fontsize=8, color=GREY)
    save(fig, "fig0_architecture")


# =====================================================================================
# Fig. 1 - physical setup
# =====================================================================================

def fig1_physical_setup() -> None:
    fig = plt.figure(figsize=(16, 9.4))
    a = fig.add_axes([0.0, 0.27, 0.54, 0.66])
    b = fig.add_axes([0.55, 0.27, 0.45, 0.66])
    tab = fig.add_axes([0.06, 0.0, 0.88, 0.24])

    def lab(ax, xy, xytext, text, color, ha="left"):
        ax.annotate(text, xy=xy, xytext=xytext, fontsize=8.5, color=color, va="center", ha=ha,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))

    # ---------------- (a) what the front camera sees
    a.set_xlim(-74, 74)
    a.set_ylim(-38, 44)
    a.set_aspect("equal")
    a.axis("off")
    a.set_title(T("(a) Front view - what the camera sees", "(а) Фронтальний вид - що бачить камера"),
                fontsize=11.5, loc="left")
    a.add_patch(Rectangle((-30, -24), 60, 52, color=FOAM, zorder=0))
    a.text(-29, -23, T("matte dark background (foam)", "матовий темний фон (поролон)"), color="w",
           fontsize=7.5, va="bottom")
    a.add_patch(Polygon([(-40, 12), (-40, 28), (-13, 22.5), (-13, 17.5)], color=STEEL, zorder=1))
    a.add_patch(Polygon([(40, 12), (40, 28), (13, 22.5), (13, 17.5)], color=STEEL, zorder=1))
    a.plot([-41, 41], [20, 20], ls="-.", color=GREY, lw=0.8, zorder=2)
    for x0 in (-13, 8):
        a.add_patch(Rectangle((x0, 9), 5, 22, color="#e6e7ea", ec="#9a9ca0", zorder=3))
    a.add_patch(Rectangle((-8, 13), 16, 14, color=COPPER, zorder=3))
    for xi in np.arange(-7.5, 8, 1.0):
        a.plot([xi, xi], [13, 27], color="#8a4f1e", lw=0.6, zorder=4)
    dim(a, -8, 8, 33.5, T("slot L = 11.1 mm  <->  P px", "паз L = 11.1 мм  <->  P пікс"), fs=9)
    a.text(0, 38.5, T("k = L / P  mm/px  (eq. 48)", "k = L / P  мм/пікс  (48)"), ha="center", fontsize=10,
           color=BLUE, weight="bold")
    xc, xn = 2.6, 0.6
    a.plot([xc, xn], [13, 0], color=COPPER, lw=1.8, zorder=6)
    a.plot([xn, xn], [-14, -36], color=COPPER, lw=1.0, zorder=1)
    a.add_patch(Polygon([(xn - 0.4, 0), (xn + 0.4, 0), (xn + 3.5, -5), (xn - 3.5, -5)], color=BRASS, zorder=6))
    a.add_patch(Rectangle((xn - 3.5, -10), 7, 5, color=BRASS, zorder=6))
    a.add_patch(Rectangle((xn - 7, -16), 14, 6, color="#3d3f45", zorder=5))
    arrow(a, (xn - 12, -19.5), (xn + 12, -19.5), color="w", style="<|-|>", ms=8, zorder=7)
    a.text(xn + 13, -19.5, T("traverse, v", "траверса, v"), color="w", fontsize=8, va="center", zorder=7)
    for px in (-6, 7):
        a.add_patch(Circle((px, -29), 3, color=STEEL, ec="#888", zorder=5))
    a.add_patch(Rectangle((-15, 3.2), 30, 8.5, fill=False, ec=GREEN, lw=2, zorder=8))
    a.add_patch(Rectangle((-15, -8.6), 30, 4.6, fill=False, ec=RED, lw=2, zorder=8))
    # lag marker
    a.plot([xc, xc], [13, 1.0], ls=":", color=PURPLE, lw=1, zorder=9)
    a.plot([xn, xn], [0, 1.0], ls=":", color=PURPLE, lw=1, zorder=9)
    arrow(a, (xn, 1.3), (xc, 1.3), color=PURPLE, style="<|-|>", ms=6, lw=1, zorder=9)
    # pitch bracket
    a.plot([-6.5, -6.5, -5.5, -5.5], [26.3, 25.6, 25.6, 26.3], color="w", lw=1.2, zorder=5)
    # labels, left
    lab(a, (-10.5, 29), (-43, 37), T("flange", "щока"), "k", ha="right")
    lab(a, (-6, 25.6), (-43, 28), T("pitch p (one turn per revolution)", "крок p (один виток за оберт)"), "#8a4f1e", ha="right")
    lab(a, (-3, 16), (-43, 18), T("wound wire, d_D = 0.2 mm", "намотаний дріт, d_D = 0.2 мм"), COPPER, ha="right")
    lab(a, (xn - 3.5, -7), (-43, -7), T("brass nozzle (wire guide)", "латунне сопло (дротовід)"), "#8a6d00", ha="right")
    lab(a, (-6, -29), (-43, -29), T("tensioner pulleys", "натяжні ролики"), GREY, ha="right")
    # labels, right
    lab(a, (40, 20), (43, 28), T("spindle axis, n rpm", "вісь шпинделя, n об/хв"), GREY)
    lab(a, (15, 7.5), (43, 12), T("wire band (band_y, band_x):\nfree wire span = bright line\non dark background",
                                  "смуга дроту (band_y, band_x):\nвільний проліт = світла лінія\nна темному фоні"), GREEN)
    lab(a, (2, 1.3), (43, 1), T("lag = x_contact - x_nozzle", "відставання =\nx_контакт - x_сопла"), PURPLE)
    lab(a, (15, -6.3), (43, -9), T("nozzle band (nozzle_band_y):\nbrass colour -> x_nozzle",
                                   "смуга сопла (nozzle_band_y):\nлатунний колір -> x_сопла"), RED)
    a.text(-73, -37, T("Schematic, not to scale. Green/red = regions of interest, set with `coilcv.py roi`.",
                       "Схема, без масштабу. Зелена/червона - області інтересу, задаються `coilcv.py roi`."),
           fontsize=8, color=GREY)

    # ---------------- (b) side view
    b.set_xlim(-66, 48)
    b.set_ylim(-44, 54)
    b.set_aspect("equal")
    b.axis("off")
    b.set_title(T("(b) Side view along the spindle axis - camera and light",
                  "(б) Вид збоку вздовж осі шпинделя - камера і світло"), fontsize=11.5, loc="left")
    cy = 18
    b.add_patch(Circle((0, cy), 11, color="#e6e7ea", ec="#9a9ca0", zorder=2))
    b.add_patch(Circle((0, cy), 7.5, color=COPPER, zorder=3))
    b.add_patch(Circle((0, cy), 4, color=STEEL, zorder=4))
    arrow(b, (9, cy - 9), (11.5, cy + 4), color=GREY, style="-|>", ms=9, connectionstyle="arc3,rad=0.35", zorder=5)
    b.text(12.5, cy - 3, "n", fontsize=10, color=GREY)
    b.plot([0, 0], [cy - 7.5, 0], color=COPPER, lw=1.8, zorder=5)
    b.add_patch(Polygon([(-0.5, 0), (0.5, 0), (3.5, -5), (-3.5, -5)], color=BRASS, zorder=5))
    b.add_patch(Rectangle((-3.5, -10), 7, 5, color=BRASS, zorder=5))
    b.add_patch(Rectangle((-8, -16), 16, 6, color="#3d3f45", zorder=5))
    b.plot([0, 0], [-16, -30], color=COPPER, lw=1)
    b.add_patch(Rectangle((24, -14), 3, 46, color=FOAM, zorder=1))
    b.text(28.5, -14, T("dark background\nplate", "темна фонова\nпластина"), fontsize=8, va="bottom")
    # front camera
    cx, cyc = -50, 6
    b.add_patch(Rectangle((cx - 6, cyc - 3), 8, 6, color="#222", zorder=6))
    b.add_patch(Polygon([(cx + 2, cyc - 2), (cx + 2, cyc + 2), (cx + 4, cyc + 3), (cx + 4, cyc - 3)], color="#222",
                        zorder=6))
    b.add_patch(Polygon([(cx + 4, cyc), (24, cyc + 22), (24, cyc - 18)], color=BLUE, alpha=0.07, zorder=0))
    b.plot([cx + 4, 24], [cyc, cyc], ls="--", color=BLUE, lw=1)
    b.text(-30, cyc + 0.8, T("optical axis", "оптична вісь"), fontsize=7.5, color=BLUE)
    dim(b, cx + 4, 0, cyc - 3.5, T("~15 cm, 90 deg (T06/T07: 75 deg)", "~15 см, 90° (T06/T07: 75°)"), color=BLUE,
        fs=8, above=False)
    b.text(-64, cyc - 9, T("front camera (used):\niPhone 15, 4K, 60 fps",
                           "фронтальна камера (використана):\niPhone 15, 4K, 60 к/с"),
           fontsize=8.5, color=BLUE, va="top", weight="bold")
    # side light (lower left)
    b.add_patch(Rectangle((14, -30), 8, 3, color="#ffe9a8", ec="#e0a800"))
    for dx in (15, 18, 21):
        arrow(b, (dx, -26.5), (dx - 15, 2), color="#e0a800", lw=0.7, ms=6)
    b.text(23.5, -28.5, T("side light:\ndaylight (T04-T06) or\nmicroscope lamps (T07)",
                          "бокове світло:\nденне (T04-T06) або\nлампи мікроскопа (T07)"),
           fontsize=8, color="#8a6d00", va="center")
    # ceiling lamp (top right)
    b.add_patch(Polygon([(10, 51), (18, 51), (16, 47), (12, 47)], color="#f2c230"))
    for dx in (-3, 0, 3):
        arrow(b, (14 + dx * 0.3, 46.5), (8 + dx * 1.5, 32), color="#e0a800", lw=0.7, ms=6)
    b.text(19, 49, T("ceiling lamp\n(T02, T03)", "стельова лампа\n(T02, T03)"), fontsize=8, color="#8a6d00", va="center")
    # profile camera (recommended)
    py = cy + 7.6
    b.add_patch(Rectangle((-44, py - 2.2), 7, 4.4, fill=False, ec=PURPLE, lw=1.4, ls="--", zorder=6))
    b.plot([-37, 24], [py, py], ls="--", color=PURPLE, lw=1)
    arrow(b, (0, 45), (0, py + 2), color=PURPLE, lw=1, ms=7, ls="--")
    b.text(-2, 46, T("light at 90 deg to the profile camera", "світло під 90° до камери профілю"),
           fontsize=8, color=PURPLE, ha="right")
    b.text(-64, py + 4, T("profile camera (recommended, thesis scheme 6):\n"
                          "tangent to the layer edge, sees the turns' silhouette;\n"
                          "k ~ 0.02 mm/px -> N_D >= 10 px/wire",
                          "камера профілю (рекомендовано, схема 6 роботи):\n"
                          "по дотичній до краю шару, бачить силует витків;\n"
                          "k ~ 0.02 мм/пікс -> N_D >= 10 пікс/дріт"),
           fontsize=8.5, color=PURPLE, va="bottom")
    b.text(-64, -38, T("Wire path: supply spool -> tensioner -> nozzle -> free span -> coil. "
                       "The nozzle moves along\nthe spindle axis (perpendicular to this drawing); the coil turns at n rpm.",
                       "Шлях дроту: котушка-постачальник -> натяг -> сопло -> вільний проліт -> котушка. "
                       "Сопло рухається\nвздовж осі шпинделя (перпендикулярно до площини рисунка); котушка обертається з n об/хв."),
           fontsize=7.5, color=GREY, va="top")

    # ---------------- table of measured quantities
    rows = [
        (T("Quantity", "Величина"), T("Where in the image", "Де на зображенні"), T("Physical meaning", "Фізичний зміст"), T("Unit", "Од.")),
        ("k", T("slot width P (flange to flange)", "ширина паза P (щока-щока)"), T("pixel scale, eq. (48)", "масштаб пікселя, (48)"), T("mm/px", "мм/пікс")),
        ("wire_x, tilt", T("wire band, every frame", "смуга дроту, кожен кадр"), T("position and angle of the free wire", "положення і нахил вільного дроту"), T("px, px/row", "пікс, пікс/ряд")),
        ("nozzle_x", T("nozzle band, every frame", "смуга сопла, кожен кадр"), T("position of the wire guide", "положення дротоводу"), T("px", "пікс")),
        (T("lag", "відставання"), T("x_contact - x_nozzle", "x_контакт - x_сопла"), T("wire displacement relative to the guide", "зміщення дроту відносно дротоводу"), T("px -> mm", "пікс -> мм")),
        (T("f_rev, v, p", "f_об, v, p"), T("wire x over time", "x дроту в часі"), T("spindle speed, traverse speed, pitch", "швидкість шпинделя, траверси, крок"), T("Hz, px/s, px", "Гц, пікс/с, пікс")),
        ("G_i", T("profile view only", "лише профільний вид"), T("gap between turns, eq. (44)-(47)", "зазор між витками, (44)-(47)"), T("mm", "мм")),
    ]
    tab.axis("off")
    t = tab.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left", colWidths=[0.12, 0.28, 0.42, 0.13])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.45)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#bbb")
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(weight="bold")
    fig.suptitle(T("Fig. 1. Physical setup of the coil winding machine with camera, and the measured quantities",
                   "Рис. 1. Фізична схема намотувального верстата з камерою і вимірювані величини"),
                 fontsize=13, y=0.985)
    save(fig, "fig1_physical_setup")


# =====================================================================================
# Fig. 2 - program side: pipeline by measurement level
# =====================================================================================

def box(ax, x, y, w, h, title, lines, fc, ec="#555", fs=8.2, title_fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=fc, ec=ec, lw=1))
    ax.text(x + 0.008, y + h - 0.008, title, fontsize=title_fs, weight="bold", va="top")
    ax.text(x + 0.008, y + h - 0.034, "\n".join(lines), fontsize=fs, va="top", linespacing=1.3)


def varrow(ax, x, y0, y1, color="#444"):
    arrow(ax, (x, y0), (x, y1), color=color, lw=1.1, ms=9)


def fig2_program_levels() -> None:
    fig = plt.figure(figsize=(16, 12.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.998, T("Fig. 2. Program side: what is measured at each level, and how",
                          "Рис. 2. Програмна частина: що вимірюється на кожному рівні і як"),
            ha="center", va="top", fontsize=13.5, weight="bold")

    # level bands
    levels = [
        (0.875, 0.08, T("0  Input", "0  Вхід"), T("files", "файли")),
        (0.755, 0.11, T("1  Pixel", "1  Піксель"), T("grey level", "рівень сірого")),
        (0.645, 0.10, T("2  Image row /\n   contour", "2  Рядок /\n   контур"), T("px", "пікс")),
        (0.52, 0.115, T("3  Frame /\n   object", "3  Кадр /\n   об'єкт"), T("px, px/row", "пікс, пікс/ряд")),
        (0.39, 0.12, T("4  Time series /\n   layer", "4  Часовий ряд /\n   шар"), T("px, s, events", "пікс, с, події")),
        (0.275, 0.105, T("5  Process", "5  Процес"), T("Hz, rpm, px/turn", "Гц, об/хв, пікс/виток")),
        (0.155, 0.11, T("6  System /\n   setup", "6  Система /\n   сетап"), T("mm/px, mm, frames/rev", "мм/пікс, мм, кадр/об")),
        (0.03, 0.115, T("7  Across videos\n   + report", "7  Між відео\n   + звіт"), T("mm, recommendations", "мм, рекомендації")),
    ]
    for i, (y, h, name, unit) in enumerate(levels):
        ax.add_patch(Rectangle((0.005, y), 0.99, h, color="#f6f6f6" if i % 2 else "#ffffff", zorder=0))
        ax.text(0.012, y + h - 0.01, name, fontsize=10, weight="bold", va="top", color="#333")
        ax.text(0.012, y + 0.01, unit, fontsize=7.8, va="bottom", color=GREY, style="italic")

    # column headers
    X1, W1 = 0.135, 0.43       # tracker
    X2, W2 = 0.585, 0.405      # gap method
    ax.text(X1 + W1 / 2, 0.966, T("Channel A - wire tracker (front view)  ->  DISPLACEMENT",
                                  "Канал A - трекер дроту (фронтальний вид)  ->  ЗМІЩЕННЯ"),
            ha="center", fontsize=10.5, weight="bold", color=BLUE, va="bottom")
    ax.text(X1 + W1 / 2, 0.953, "src/tracking/wire_tracker.py, src/analysis/process_check.py", ha="center",
            fontsize=7.8, color=GREY, family="monospace")
    ax.text(X2 + W2 / 2, 0.966, T("Channel B - gap method, eq. (10)-(47) (profile view)  ->  GAPS",
                                  "Канал B - метод зазорів, (10)-(47) (профільний вид)  ->  ЗАЗОРИ"),
            ha="center", fontsize=10.5, weight="bold", color="#b35806", va="bottom")
    ax.text(X2 + W2 / 2, 0.953, "src/vision/gap_detection.py", ha="center", fontsize=7.8, color=GREY, family="monospace")

    # ---- level 0
    box(ax, X1, 0.882, W1, 0.066 - 0.0, T("Video + setup table", "Відео + таблиця сетапу"),
        [T("all frames, fps; ROI: band_y, band_x, nozzle_band_y; d_D, slot L, rpm, turns/layer",
           "усі кадри, fps; ROI: band_y, band_x, nozzle_band_y; d_D, паз L, об/хв, витків/шар"),
         "coilcv.py assess  ->  src/analysis/assess.py"], TRACK_C)
    box(ax, X2, 0.882, W2, 0.066, T("One profile image", "Одне зображення профілю"),
        [T("silhouette of the outer layer on a background plate", "силует зовнішнього шару на фоновій пластині"),
         T("parameters: k, d_D, G_max", "параметри: k, d_D, G_max")], GAP_C)

    # ---- level 1 pixel
    box(ax, X1, 0.762, W1, 0.096, T("Static scene removal", "Вилучення нерухомої сцени"),
        [T("read_band(): crop band_y x band_x, grey", "read_band(): виріз band_y x band_x, сірий"),
         T("background = temporal median of 300 frames", "фон = медіана в часі по 300 кадрах"),
         T("residual = max(frame - background, 0)  ->  only the moving wire",
           "залишок = max(кадр - фон, 0)  ->  лише рухомий дріт"),
         T("nozzle: HSV mask H 15-40, S,V > 90 (brass)", "сопло: маска HSV H 15-40, S,V > 90 (латунь)")], TRACK_C)
    box(ax, X2, 0.762, W2, 0.096, T("Pre-processing", "Попередня обробка"),
        [T("ROI, grey (10); slice-grey equalisation (11)-(14)", "ROI, сірий (10); пошарове вирівнювання (11)-(14)"),
         T("median filter (15); Otsu threshold (16)", "медіанний фільтр (15); поріг Оцу (16)"),
         T("Canny: gradients, NMS, hysteresis (17)-(20)", "Canny: градієнти, NMS, гістерезис (17)-(20)")], GAP_C)

    # ---- level 2 row / contour
    box(ax, X1, 0.652, W1, 0.086, T("Wire centre in every row", "Центр дроту в кожному рядку"),
        [T("argmax of the residual inside the slot (find_slot_edges)", "argmax залишку всередині паза (find_slot_edges)"),
         T("sub-pixel: log-parabola (peak <= 3 px) or half-max centroid", "субпіксель: лог-парабола (пік <= 3 пікс) або центроїд за півмаксимумом"),
         T("measured: x_r per row r [px]", "вимірюється: x_r для рядка r [пікс]")], TRACK_C)
    box(ax, X2, 0.652, W2, 0.086, T("Top contour", "Верхній контур"),
        [T("contour points; upper envelope y(x) of the turns (23)", "точки контуру; верхня обвідна y(x) витків (23)"),
         T("measured: contour y(x) [px]", "вимірюється: контур y(x) [пікс]")], GAP_C)

    # ---- level 3 frame
    box(ax, X1, 0.527, W1, 0.101, T("Wire line and nozzle per frame", "Лінія дроту і сопло в кадрі"),
        [T("robust line x(y) = a*y + b (2 passes, drop > 2 px)", "робастна пряма x(y) = a*y + b (2 проходи, відкидання > 2 пікс)"),
         T("wire_x = x(y_ref) [px], tilt = a [px/row], SNR", "wire_x = x(y_ref) [пікс], нахил = a [пікс/ряд], SNR"),
         T("x_contact = wire_x + a*(band_top - y_ref);  nozzle_x [px]", "x_контакт = wire_x + a*(верх_смуги - y_ref);  nozzle_x [пікс]"),
         T("lag = x_contact - nozzle_x [px]", "відставання = x_контакт - nozzle_x [пікс]")], TRACK_C)
    box(ax, X2, 0.527, W2, 0.101, T("Turn centres", "Центри витків"),
        [T("extrema with radius m = floor(d_px/3) (25)-(31)", "екстремуми з радіусом m = floor(d_px/3) (25)-(31)"),
         T("false endpoints W/M/N removed (32)", "хибні кінцеві точки W/M/N вилучено (32)"),
         T("centre = intersection of perpendicular bisectors (33)-(43)", "центр = перетин серединних перпендикулярів (33)-(43)"),
         T("measured: centres (x_c,i, y_c,i) [px]", "вимірюється: центри (x_c,i, y_c,i) [пікс]")], GAP_C)

    # ---- level 4 time series
    box(ax, X1, 0.397, W1, 0.106, T("Trajectory, layers, events", "Траєкторія, шари, події"),
        [T("wire_pos_norm = (x - slot_left) / slot width  (0..1)", "wire_pos_norm = (x - ліва_щока) / ширина паза  (0..1)"),
         T("layers: split at direction reversals; winding layer = full, slowest", "шари: поділ на розворотах; робочий шар = повний, найповільніший"),
         T("flags: jump, residual, linear, speed, lag  (thresholds in mm)", "прапорці: jump, residual, linear, speed, lag  (пороги в мм)"),
         T("events -> displacement_defect / flange_turnaround / artifact / minor", "події -> дефект зміщення / розворот біля щоки / артефакт / незначна")],
        TRACK_C)
    box(ax, X2, 0.397, W2, 0.106, T("Gaps and defect statistics", "Зазори і статистика дефектів"),
        [T("s_i = distance between centres [px] (44)", "s_i = відстань між центрами [пікс] (44)"),
         T("S_i = k * s_i [mm] (45);  G_i = S_i - d_D [mm] (46)-(47)", "S_i = k * s_i [мм] (45);  G_i = S_i - d_D [мм] (46)-(47)"),
         T("D_i = 1 if G_i > G_max;  sigma_G, K_G, e_i (68)-(75)", "D_i = 1, якщо G_i > G_max;  sigma_G, K_G, e_i (68)-(75)")], GAP_C)

    # ---- level 5 process (tracker only)
    box(ax, X1, 0.282, W1, 0.091, T("Process from video only", "Процес лише з відео"),
        [T("f_rev = peak of Welch spectrum of the per-revolution wobble [Hz] -> rpm",
           "f_об = пік спектра Велча коливань за оберт [Гц] -> об/хв"),
         T("v = slope of each winding layer [px/s];  pitch p = v / f_rev [px/turn]",
           "v = нахил кожного робочого шару [пікс/с];  крок p = v / f_об [пікс/виток]"),
         T("turns/layer = P / p;  compared with the log (diff %)", "витків/шар = P / p;  порівняння з журналом (різниця %)")], PROC_C)
    ax.text(X2 + W2 / 2, 0.325, T("(not used: one image has no time axis)", "(не застосовується: одне зображення без часу)"),
            ha="center", fontsize=8, color=GREY, style="italic")

    # ---- level 6 system (shared)
    box(ax, X1, 0.162, 0.855, 0.096, T("System parameters of the setup, eq. (48)-(67)  -  src/utils/system_params.py",
                                      "Параметри системи (сетапу), (48)-(67)  -  src/utils/system_params.py"),
        [T("k = L / P [mm/px] (48)    N_D = d_D / k [px/wire] (52)    sigma_S = k * sqrt(2) * sigma_c [mm] (55)-(56)    G_max,min = 3 sigma_S (60)",
           "k = L / P [мм/пікс] (48)    N_D = d_D / k [пікс/дріт] (52)    sigma_S = k * sqrt(2) * sigma_c [мм] (55)-(56)    G_max,min = 3 sigma_S (60)"),
         T("frames per revolution = 60 * fps / n (62);  n_max for >= 3 frames/rev (66)    image quality: sharpness, saturated pixels, wire SNR",
           "кадрів на оберт = 60 * fps / n (62);  n_max для >= 3 кадр/об (66)    якість: різкість, пересвічені пікселі, SNR дроту"),
         T("targets: N_D >= 2 (tracker), N_D >= 10 (gaps), >= 3 frames/rev  -  confirmed on synthetic data (src/synthetic/)",
           "цілі: N_D >= 2 (трекер), N_D >= 10 (зазори), >= 3 кадр/об  -  підтверджено на синтетиці (src/synthetic/)")], SYS_C)

    # ---- level 7 cross-video + report
    box(ax, X1, 0.04, 0.42, 0.095, T("Systematic defects", "Систематичні дефекти"),
        [T("group defects by winding layer No. and slot position (+-0.05)", "групування за номером робочого шару і позицією в пазу (+-0.05)"),
         T("systematic = same place in >= 2 videos", "систематичний = те саме місце в >= 2 відео"),
         T("Experiments: layer 2, position 0.86, all 3 videos", "Експерименти: шар 2, позиція 0.86, усі 3 відео")], TRACK_C)
    box(ax, X1 + 0.435, 0.04, 0.42, 0.095, T("Report and recommendations", "Звіт і рекомендації"),
        [T("report.md, summary.csv, defects_across_videos.csv", "report.md, summary.csv, defects_across_videos.csv"),
         T("magnification x(10 / N_D), distance, fps, view, light, background", "збільшення x(10 / N_D), відстань, fps, вид, світло, фон"),
         T("gap method applicable?  profile view and N_D >= 10", "метод зазорів застосовний?  профільний вид і N_D >= 10")], SYS_C)

    # arrows
    xa, xb = X1 + W1 / 2, X2 + W2 / 2
    for y0, y1 in [(0.882, 0.858), (0.762, 0.738), (0.652, 0.628), (0.527, 0.503), (0.397, 0.373), (0.282, 0.258)]:
        varrow(ax, xa, y0, y1, BLUE)
    for y0, y1 in [(0.882, 0.858), (0.762, 0.738), (0.652, 0.628), (0.527, 0.503)]:
        varrow(ax, xb, y0, y1, "#b35806")
    arrow(ax, (xb, 0.397), (xb, 0.258), color="#b35806", lw=1.1, ms=9)
    varrow(ax, X1 + 0.21, 0.162, 0.135, "#444")
    varrow(ax, X1 + 0.645, 0.162, 0.135, "#444")
    ax.text(0.99, 0.008, T("Units: px = pixel, mm = millimetre. All thresholds are set in mm and converted with k "
                           "(TrackerParams.from_mm), so results do not depend on resolution.",
                           "Одиниці: пікс = піксель, мм = міліметр. Усі пороги задано в мм і переведено через k "
                           "(TrackerParams.from_mm), тому результат не залежить від роздільної здатності."),
            ha="right", fontsize=7.8, color=GREY)
    save(fig, "fig2_program_levels")


# =====================================================================================
# Fig. 3 - real data walkthrough (T02_15cm_003)
# =====================================================================================

def fig3_real_walkthrough() -> None:
    import cv2
    from scipy.signal import detrend, welch
    from src.tracking.wire_tracker import find_slot_edges, read_band, subpixel_peak
    from src.utils.video_io import open_video

    vid = "T02_15cm_003"
    video = ROOT / "data/raw_videos/experiments/T02_15cm/IMG_9531 3.mov"
    track_csv = ROOT / f"results/experiments/{vid}/wire_track_{vid}.csv"
    if not video.exists() or not track_csv.exists():
        print("fig3 skipped: raw video or full track not found")
        return
    band_y, nozzle_y, k = (560, 645), (700, 760), 0.0977
    tr = pd.read_csv(track_csv)
    ev = pd.read_csv(ROOT / f"results/experiments/{vid}/wire_events_{vid}.csv")
    bands, fps, _ = read_band(video, *band_y)
    n = len(bands)
    background = np.median(bands[np.linspace(0, n - 1, min(n, 300), dtype=int)], axis=0)
    slot = find_slot_edges(background)
    t_show = 25.0
    i = int(round(t_show * fps))
    row = tr.iloc[i]
    cap = open_video(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    _, frame = cap.read()
    cap.release()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(3, 4, width_ratios=[0.9, 1.15, 1.15, 1.15], height_ratios=[1, 1, 1], hspace=0.55, wspace=0.32)

    # (a) frame with ROIs
    a = fig.add_subplot(gs[:, 0])
    a.imshow(rgb)
    a.add_patch(Rectangle((0, band_y[0]), rgb.shape[1], band_y[1] - band_y[0], fill=False, ec=GREEN, lw=1.8))
    a.add_patch(Rectangle((0, nozzle_y[0]), rgb.shape[1], nozzle_y[1] - nozzle_y[0], fill=False, ec=RED, lw=1.8))
    for x in slot:
        a.axvline(x, color="w", ls="--", lw=0.9)
    a.plot([row.wire_x_coil], [band_y[0]], "o", ms=5, mfc="none", mec=PURPLE, mew=1.5)
    a.plot([row.nozzle_x], [(nozzle_y[0] + nozzle_y[1]) / 2], "x", ms=7, color=RED, mew=1.8)
    a.set_title(T(f"(a) frame t = {t_show:.0f} s, ROI and slot edges", f"(а) кадр t = {t_show:.0f} с, ROI і щоки паза"),
                fontsize=9.5, loc="left")
    a.text(5, band_y[0] - 8, T("wire band", "смуга дроту"), color=GREEN, fontsize=8, weight="bold")
    a.text(5, nozzle_y[1] + 28, T("nozzle band", "смуга сопла"), color=RED, fontsize=8, weight="bold")
    a.text(slot[0], 40, T(f"slot P = {slot[1] - slot[0]:.0f} px\nk = 11.1/P = {k:.4f} mm/px",
                          f"паз P = {slot[1] - slot[0]:.0f} пікс\nk = 11.1/P = {k:.4f} мм/пікс"),
           color="w", fontsize=8, va="top", bbox=dict(fc="k", alpha=0.5, lw=0))
    a.set_xticks([])
    a.set_yticks([])
    a.set_anchor("N")

    # (b) pixel level: raw / background / residual
    x0, x1 = int(slot[0]) - 15, int(slot[1]) + 15
    raw, bg = bands[i][:, x0:x1], background[:, x0:x1]
    res = np.clip(bands[i] - background, 0, None)
    b = fig.add_subplot(gs[0, 1])
    stack = np.vstack([raw / 255, np.ones((4, x1 - x0)), bg / 255, np.ones((4, x1 - x0)),
                       res[:, x0:x1] / max(res.max(), 1)])
    b.imshow(stack, cmap="gray", aspect="auto")
    h = raw.shape[0]
    for j, s in enumerate([T("frame", "кадр"), T("median background", "медіанний фон"),
                           T("residual = frame - background", "залишок = кадр - фон")]):
        b.text(2, j * (h + 4) + 10, s, color="yellow", fontsize=7.5, va="top")
    b.set_title(T("(b) level 1 - pixel: static scene removed", "(б) рівень 1 - піксель: вилучено нерухоме"), fontsize=9.5, loc="left")
    b.set_xticks([])
    b.set_yticks([])

    # (c) row level + frame level: per-row peaks and line
    c = fig.add_subplot(gs[0, 2])
    c.imshow(res[:, x0:x1], cmap="magma", aspect="auto", extent=[x0, x1, band_y[1], band_y[0]])
    from scipy.ndimage import gaussian_filter1d
    sub = gaussian_filter1d(res, 1.0, axis=1)
    xl, xh = max(0, int(slot[0]) - 4), int(np.ceil(slot[1])) + 4
    ys = np.arange(*band_y)
    pk = np.array([subpixel_peak(sub[r, xl:xh], sub[r, xl:xh].argmax()) + xl for r in range(len(ys))])
    c.plot(pk, ys, ".", ms=3, color="cyan", label=T("row peaks x_r (level 2)", "піки рядків x_r (рівень 2)"))
    yy = np.array([band_y[0], band_y[1]])
    y_ref = (band_y[0] + band_y[1]) / 2
    c.plot(row.wire_x + row.wire_tilt_px_per_row * (yy - y_ref), yy, color="w", lw=1.4,
           label=T("robust line x(y) (level 3)", "робастна пряма x(y) (рівень 3)"))
    c.plot([row.wire_x], [y_ref], "o", color="lime", ms=6,
           label=T(f"wire_x = {row.wire_x:.2f} px, tilt {row.wire_tilt_px_per_row:.3f} px/row",
                   f"wire_x = {row.wire_x:.2f} пікс, нахил {row.wire_tilt_px_per_row:.3f} пікс/ряд"))
    c.set_xlim(row.wire_x - 18, row.wire_x + 18)
    c.set_xlabel(T("x, px", "x, пікс"))
    c.set_ylabel(T("y, px", "y, пікс"))
    c.legend(fontsize=7, loc="lower left", framealpha=0.85)
    c.set_title(T("(c) levels 2-3 - row peaks, wire line", "(в) рівні 2-3 - піки рядків, лінія дроту"),
                fontsize=9.5, loc="left")

    # (d) row profile
    d = fig.add_subplot(gs[0, 3])
    r_mid = len(ys) // 2
    xs = np.arange(x0, x1)
    d.plot(xs, bands[i][r_mid, x0:x1], color=GREY, lw=1, label=T("frame row", "рядок кадру"))
    d.plot(xs, background[r_mid, x0:x1], color="k", ls=":", lw=1, label=T("background", "фон"))
    d.plot(xs, res[r_mid, x0:x1], color=COPPER, lw=1.5, label=T("residual", "залишок"))
    d.axvline(pk[r_mid], color="cyan", lw=1)
    d.axvspan(*slot, color=BLUE, alpha=0.06)
    d.set_xlabel(T("x, px", "x, пікс"))
    d.set_ylabel(T("grey level", "рівень сірого"))
    d.legend(fontsize=7)
    d.set_title(T("(d) one row: the wire is a ~2 px peak", "(г) один рядок: дріт - пік ~2 пікс"), fontsize=9.5, loc="left")

    # (e) time series: position + nozzle, layers
    e = fig.add_subplot(gs[1, 1:])
    t = tr.time_s
    e.plot(t, tr.wire_x * k, color="#999", lw=0.8, label=T("wire_x (all frames)", "wire_x (усі кадри)"))
    for no, (L, g) in enumerate(tr[tr.winding_layer].groupby("layer"), 1):
        e.plot(g.time_s, g.wire_x * k, lw=1.4, label=T(f"winding layer {no}", f"робочий шар {no}"))
    e.plot(t, (tr.nozzle_x + (tr.wire_x_coil - tr.nozzle_x).median()) * k, color=RED, lw=0.8, alpha=0.7,
           label=T("nozzle_x + median lag", "nozzle_x + медіанне відставання"))
    for _, r in ev.iterrows():
        e.axvspan(r.t_start_s, r.t_end_s, color=PURPLE, alpha=0.15)
    e.axvline(t_show, color="k", ls=":", lw=0.8)
    e.set_xlabel(T("time, s", "час, с"))
    e.set_ylabel(T("x, mm (= px * k)", "x, мм (= пікс * k)"))
    e.legend(fontsize=7.5, ncol=4, loc="upper left")
    e.set_title(T("(e) level 4 - trajectory over the whole video, split into layers at direction reversals",
                  "(д) рівень 4 - траєкторія за все відео, поділ на шари на розворотах"), fontsize=9.5, loc="left")

    # (f) lag deviation with tolerance and defect
    f = fig.add_subplot(gs[2, 1:3])
    f.plot(t, tr.lag_dev_px * k, color=PURPLE, lw=0.9)
    f.axhspan(-0.5, 0.5, color=GREEN, alpha=0.08)
    f.axhline(0.5, color=GREEN, ls="--", lw=0.8)
    f.axhline(-0.5, color=GREEN, ls="--", lw=0.8)
    for _, r in ev[ev["class"] == "displacement_defect"].iterrows():
        f.axvspan(r.t_start_s, r.t_end_s, color=RED, alpha=0.15)
        f.text(r.t_start_s - 0.3, -1.2,
               T(f"displacement defect:\nslot position {r.pos_norm:.2f},\n{r.duration_s:.1f} s",
                 f"дефект зміщення:\nпозиція в пазу {r.pos_norm:.2f},\n{r.duration_s:.1f} с"),
               fontsize=8, color=RED, ha="right", va="center")
    f.set_xlabel(T("time, s", "час, с"))
    f.set_ylabel(T("lag - layer median, mm", "відставання - медіана шару, мм"))
    f.set_title(T("(f) level 4 - wire vs nozzle: tolerance +-0.5 mm, stall in layer 2",
                  "(е) рівень 4 - дріт відносно сопла: допуск +-0.5 мм, зупинка в шарі 2"), fontsize=9.5, loc="left")

    # (g) process level: wobble spectrum
    g_ = fig.add_subplot(gs[2, 3])
    for no, (L, g) in enumerate(tr[tr.winding_layer].groupby("layer"), 1):
        g = g[~g.anomaly]
        x = detrend(g.wire_x.interpolate().dropna().to_numpy())
        fr, P = welch(x, fs=fps, nperseg=min(len(x), int(8 * fps)))
        g_.semilogy(fr, P, lw=1, label=T(f"winding layer {no}", f"робочий шар {no}"))
    g_.axvline(300 / 60, color="k", ls="--", lw=0.8)
    g_.text(0.47, 0.06, T("5.0 Hz = 300 rpm\n(log: 300)", "5.0 Гц = 300 об/хв\n(журнал: 300)"), fontsize=8,
            transform=g_.transAxes)
    g_.set_xlim(0, 12)
    g_.set_xlabel(T("frequency, Hz", "частота, Гц"))
    g_.set_ylabel(T("PSD of wire x", "СГП x дроту"))
    g_.legend(fontsize=7, loc="upper right")
    g_.set_title(T("(g) level 5 - spindle speed from wobble", "(є) рівень 5 - швидкість шпинделя з коливань"), fontsize=9.5, loc="left")

    fig.suptitle(T(f"Fig. 3. The tracker step by step on a real recording ({vid}, k = {k} mm/px, 2 px per wire)",
                   f"Рис. 3. Трекер крок за кроком на реальному записі ({vid}, k = {k} мм/пікс, 2 пікс на дріт)"),
                 fontsize=12.5, y=0.93)
    save(fig, "fig3_real_walkthrough")


def main() -> None:
    global LANG
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["uk", "en", "both"], default="both")
    ap.add_argument("--only", nargs="*", choices=["0", "1", "2", "3"])
    a = ap.parse_args()
    for LANG in (["uk", "en"] if a.lang == "both" else [a.lang]):
        if not a.only or "0" in a.only:
            fig0_architecture()
        if not a.only or "1" in a.only:
            fig1_physical_setup()
        if not a.only or "2" in a.only:
            fig2_program_levels()
        if not a.only or "3" in a.only:
            fig3_real_walkthrough()


if __name__ == "__main__":
    main()

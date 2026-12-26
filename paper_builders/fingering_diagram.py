#!/usr/bin/env python3
"""Fingering annotation pipeline diagram for the SKY Piano paper.

Release v0.4.9 routing for the three reviewed performances.

Output: ``paper_builders/figures/fig_fingering.pdf``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


_FONTS_DIR = Path(__file__).resolve().parent / "fonts"


def _register_ibm_plex() -> str:
    """Register local IBM Plex Sans TTFs when available with matplotlib and return
    the family name to use. Idempotent — safe to call multiple times.
    """
    for ttf in sorted(_FONTS_DIR.glob("IBMPlexSans-*.ttf")):
        fm.fontManager.addfont(str(ttf))
    family = "IBM Plex Sans" if _FONTS_DIR.is_dir() else "DejaVu Sans"
    plt.rcParams["font.family"] = family
    plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
    return family


OUT_PATH = Path(__file__).resolve().parent / "figures" / "fig_fingering.pdf"

# Colors borrowed verbatim from paper_figures.py FINGERING_COLORS so the
# diagram speaks the same visual language as the (regenerable) Figure 3
# coverage stack: blue = labeled / single, orange = multi-candidate,
# red = no-candidate.
LABELED = "#4C72B0"
MULTI = "#DD8452"
NONE = "#C44E52"

PALETTE = {
    "input":  dict(face="#F8FBFF", edge="#89A3BD", lw=1.0),
    "tier":   dict(face="#D7E5F2", edge="#2E5A88", lw=1.2),
    "single": dict(face="#E6EEF7", edge=LABELED, lw=1.1),
    "multi":  dict(face="#FBE6D7", edge=MULTI, lw=1.1),
    "none":   dict(face="#F5DCDC", edge=NONE, lw=1.1),
    "output": dict(face="#E8F1E7", edge="#557A53", lw=1.1),
}

ARROW_MAIN = "#2E5A88"


def draw_box(ax, cx, cy, w, h, text_top, text_bot="", style="tier",
             top_size=6.6, bot_size=5.5):
    p = PALETTE[style]
    x0, y0 = cx - w / 2, cy - h / 2
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.18",
        edgecolor=p["edge"], facecolor=p["face"], linewidth=p["lw"],
        zorder=2,
    )
    ax.add_patch(patch)
    if text_bot:
        ax.text(cx, cy + h * 0.20, text_top,
                ha="center", va="center",
                fontsize=top_size, fontweight="bold", color="#111", zorder=3)
        ax.text(cx, cy - h * 0.18, text_bot,
                ha="center", va="center",
                fontsize=bot_size, color="#333", zorder=3,
                linespacing=1.10)
    else:
        ax.text(cx, cy, text_top,
                ha="center", va="center",
                fontsize=top_size, fontweight="bold", color="#111", zorder=3)


def arrow(ax, x1, y1, x2, y2, *, color=ARROW_MAIN, lw=1.0, alpha=0.92):
    kw = dict(
        arrowstyle="-|>,head_length=3.2,head_width=2.08",
        linewidth=lw, color=color, alpha=alpha,
        shrinkA=2.5, shrinkB=2.5,
        capstyle="round", joinstyle="round",
        connectionstyle="arc3,rad=0",
        zorder=1,
    )
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), **kw))


def main() -> int:
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    _register_ibm_plex()

    fig, ax = plt.subplots(figsize=(3.5, 3.35))
    ax.set_xlim(0, 44)
    ax.set_ylim(0, 43)
    ax.axis("off")

    draw_box(ax, 22, 39, 42, 6, "Reviewed performances",
             "2,269 MIDI notes and synchronized fingertip trajectories", style="input")
    draw_box(ax, 22, 30, 42, 6, "Tier A: Geometric scoring",
             "Score each fingertip over the duration of the note")
    arrow(ax, 22, 36, 22, 33)

    draw_box(ax, 7.5, 21, 13, 6, "Assigned", "1,667 (73.5%)", style="single")
    draw_box(ax, 22, 21, 13, 6, "2+ candidates", "181 notes", style="multi", top_size=6.0)
    draw_box(ax, 36.5, 21, 13, 6, "No candidate", "421 notes", style="none")
    for x in (7.5, 22, 36.5):
        arrow(ax, x, 27, x, 24)

    draw_box(ax, 29.25, 12.5, 27.5, 5.5, "Tier C: BiLSTM imputation",
             "602 notes (26.5%)")
    for x in (22, 36.5):
        arrow(ax, x, 18, x, 15.25)

    draw_box(ax, 22, 4, 42, 6, "Per-note pseudo-fingering",
             "Hand, finger, assignment tier and ambiguity flag", style="output")
    arrow(ax, 7.5, 18, 7.5, 7)
    arrow(ax, 29.25, 9.75, 29.25, 7)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print(f"[fig] wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

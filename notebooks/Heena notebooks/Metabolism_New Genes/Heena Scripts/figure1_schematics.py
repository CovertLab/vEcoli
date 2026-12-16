"""Draft schematics for Figure 1: panel A (whole-cell model) and the four
mini-schematics of why new genes go unused. Output is SVG with live text, meant
to be refined in Illustrator.

    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/figure1_schematics.py"
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from figure1_panels import CAT_COLOR, GENE_OUT, TEXT, TEXT_2

OUT = GENE_OUT / "figure1_schematics"
GREY = "#9a9893"
LIGHT = "#efeeea"
NEW = CAT_COLOR["basal"]  # new genes / reactions


def _canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def _box(
    ax,
    x,
    y,
    w,
    h,
    text="",
    fc=LIGHT,
    ec="none",
    fs=7,
    color=TEXT,
    r=0.08,
    lw=0.8,
    ls="-",
    weight="normal",
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=lw,
            ls=ls,
        )
    )
    if text:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            color=color,
            weight=weight,
        )


def _node_gap(ax, pt, default=2.0):
    """Shrink (points) so an arrow ending at a node centre stops at its rim.

    Canvas units are inches (xlim = figure width), so radius * 72 = points.
    """
    for x, y, r in getattr(ax, "_nodes", []):
        if abs(x - pt[0]) < 1e-6 and abs(y - pt[1]) < 1e-6:
            return r * 72 + 1.5
    return default


def _arrow(ax, p, q, color=TEXT_2, lw=1.0, ls="-", rad=0.0, ms=7, sa=None, sb=None):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=ms,
            color=color,
            lw=lw,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=_node_gap(ax, p) if sa is None else sa,
            shrinkB=_node_gap(ax, q) if sb is None else sb,
            zorder=5,
        )
    )


def _node(ax, x, y, label, color=TEXT_2, r=0.12, fs=6.5, fc="white"):
    if not hasattr(ax, "_nodes"):
        ax._nodes = []
    ax._nodes.append((x, y, r))
    ax.add_patch(Circle((x, y), r, fc=fc, ec=color, lw=1, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=TEXT, zorder=4)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", transparent=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, transparent=True)
    plt.close(fig)


# ------------------------------------------------------------------ panel A


def panel_a():
    fig, ax = _canvas(7.2, 2.6)
    # cell
    _box(ax, 0.1, 0.25, 2.9, 2.1, fc="#f7f6f3", ec=GREY, r=0.9, lw=1.2)
    ax.text(
        1.55,
        2.12,
        "Whole-cell E. coli model (vEcoli)",
        ha="center",
        fontsize=7.5,
        color=TEXT,
        weight="bold",
    )
    mods = [
        ("Transcription", 0.35, 1.55),
        ("Translation", 1.6, 1.55),
        ("Replication", 0.35, 0.55),
        ("Division", 1.6, 0.55),
    ]
    for t, x, y in mods:
        _box(ax, x, y, 1.1, 0.38, t, fc="white", ec=GREY)
    _box(
        ax,
        0.75,
        1.02,
        1.6,
        0.42,
        "Metabolism",
        fc=NEW,
        color=TEXT,
        ec="none",
        weight="bold",
    )
    ax.text(
        1.55,
        0.33,
        "processes share one molecular state; 1 s timesteps",
        ha="center",
        fontsize=5.5,
        color=TEXT_2,
    )

    # zoom wedge
    ax.plot([2.35, 3.35], [1.44, 2.35], color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.plot([2.35, 3.35], [1.02, 0.25], color=GREY, lw=0.6, ls=(0, (2, 2)))

    # FBA box
    _box(ax, 3.35, 0.25, 2.45, 2.1, fc="white", ec=NEW, lw=1.2, r=0.12)
    ax.text(
        4.575,
        2.13,
        "Network flow model, solved every timestep",
        ha="center",
        fontsize=7,
        color=TEXT,
        weight="bold",
    )
    # toy network: existing (grey) and new (dashed blue) reactions
    pts = {
        "glc": (3.65, 1.65),
        "A": (4.2, 1.65),
        "B": (4.75, 1.65),
        "C": (5.3, 1.65),
        "D": (4.75, 1.15),
        "E": (5.3, 1.15),
    }
    for k, (x, y) in pts.items():
        _node(ax, x, y, "", r=0.07)
    for a, b in [("glc", "A"), ("A", "B"), ("B", "C")]:
        _arrow(ax, pts[a], pts[b], color=GREY, lw=1.2)
    for a, b in [("A", "D"), ("D", "E"), ("E", "C")]:
        _arrow(ax, pts[a], pts[b], color=NEW, lw=1.2, ls=(0, (3, 2)))
    ax.text(5.48, 1.65, "existing", fontsize=5.5, color=TEXT_2, va="center")
    ax.text(5.48, 1.15, "new", fontsize=5.5, color=NEW, va="center")
    ax.text(
        3.5,
        0.82,
        "min  obj_hom + λ_kin·obj_kin + λ_eff·obj_eff\n"
        "        + λ_sec·obj_sec + λ_div·obj_div",
        fontsize=5.8,
        color=TEXT,
        va="center",
        family="monospace",
    )
    ax.text(
        3.5,
        0.45,
        "s.t.  S·v = dm/dt,   v_min ≤ v ≤ v_max",
        fontsize=5.8,
        color=TEXT,
        va="center",
        family="monospace",
    )

    # additions + outputs
    _box(
        ax,
        6.0,
        1.5,
        1.1,
        0.75,
        "+307 genes\n+554 reactions\n(2022 curation)",
        fc=NEW,
        color=TEXT,
        fs=6.5,
    )
    _arrow(ax, (6.0, 1.87), (5.8, 1.87), color=NEW)
    _box(
        ax,
        6.0,
        0.35,
        1.1,
        0.9,
        "Outputs\nfluxes, growth,\nvs. Toya 2010",
        fc=LIGHT,
        fs=6.5,
    )
    _arrow(ax, (5.8, 0.8), (6.0, 0.8))
    _save(fig, "panelA_whole_cell_schematic_draft")


# ------------------------------------------------------- mini-schematics


def _mini(title, color):
    fig, ax = _canvas(1.8, 1.5)
    ax.add_patch(
        FancyBboxPatch(
            (0.04, 1.2),
            1.72,
            0.26,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc=color,
            ec="none",
        )
    )
    ax.text(
        0.9,
        1.33,
        title,
        ha="center",
        va="center",
        fontsize=6.8,
        color=TEXT,
        weight="bold",
    )
    return fig, ax


def mini_diversity():
    fig, ax = _mini("Solver sparsity (L1)", CAT_COLOR["diversity"])
    for x0, split, lab in [(0.1, False, "L1 only"), (0.95, True, "+ λ_div·obj_div")]:
        a, b = (x0 + 0.08, 0.6), (x0 + 0.68, 0.6)
        _node(ax, *a, "A", r=0.09, fs=5.5)
        _node(ax, *b, "B", r=0.09, fs=5.5)
        _arrow(ax, a, b, color=GREY, lw=2.2 if not split else 1.3, rad=-0.45)
        _arrow(
            ax,
            a,
            b,
            color=CAT_COLOR["diversity"],
            lw=0.5 if not split else 1.3,
            rad=0.45,
            ls=(0, (2, 2)) if not split else "-",
        )
        ax.text(x0 + 0.38, 0.12, lab, ha="center", fontsize=5.5, color=TEXT_2)
    ax.text(
        0.9, 1.0, "equal-cost paths: one wins", ha="center", fontsize=5.3, color=TEXT_2
    )
    _save(fig, "mini_1_diversity")


def mini_condition():
    fig, ax = _mini("Missing condition", CAT_COLOR["pm"])
    for x0, on, lab in [(0.1, False, "basal medium"), (0.95, True, "+ X (PM well)")]:
        _box(ax, x0 + 0.08, 0.3, 0.6, 0.6, fc="#f7f6f3", ec=GREY, r=0.2)
        c = CAT_COLOR["pm"] if on else GREY
        ax.add_patch(plt.Rectangle((x0 + 0.04, 0.52), 0.08, 0.16, fc=c, ec="none"))
        if on:
            ax.add_patch(Circle((x0 - 0.0, 0.92), 0.05, fc=CAT_COLOR["pm"], ec="none"))
            ax.text(x0 + 0.06, 0.95, "X", fontsize=5, color=TEXT)
            _arrow(
                ax,
                (x0 + 0.0, 0.86),
                (x0 + 0.08, 0.62),
                color=CAT_COLOR["pm"],
                ms=5,
                lw=0.8,
            )
            _arrow(
                ax, (x0 + 0.14, 0.6), (x0 + 0.55, 0.6), color=CAT_COLOR["pm"], lw=1.2
            )
        else:
            _arrow(
                ax,
                (x0 + 0.14, 0.6),
                (x0 + 0.55, 0.6),
                color=GREY,
                lw=0.6,
                ls=(0, (2, 2)),
            )
        ax.text(x0 + 0.38, 0.12, lab, ha="center", fontsize=5.5, color=TEXT_2)
    _save(fig, "mini_2_condition")


def mini_homeostatic():
    fig, ax = _mini("Product not needed", CAT_COLOR["homeostatic"])
    for x0, fixed, lab in [
        (0.1, False, "dm/dt = 0, no use"),
        (0.95, True, "P in homeostatic pool"),
    ]:
        a, p = (x0 + 0.1, 0.62), (x0 + 0.5, 0.62)
        _node(ax, *a, "S", r=0.08, fs=5.5)
        _node(ax, *p, "P", r=0.08, fs=5.5, color=CAT_COLOR["homeostatic"])
        _arrow(
            ax,
            a,
            p,
            color=CAT_COLOR["homeostatic"] if fixed else GREY,
            lw=1.2 if fixed else 0.6,
            ls="-" if fixed else (0, (2, 2)),
        )
        if fixed:
            _arrow(ax, p, (x0 + 0.5, 0.95), color=CAT_COLOR["homeostatic"], lw=1.0)
            ax.text(x0 + 0.56, 0.95, "biomass", fontsize=5, color=TEXT_2)
        else:
            ax.text(x0 + 0.62, 0.62, "×", fontsize=8, color=TEXT_2, va="center")
        ax.text(x0 + 0.38, 0.12, lab, ha="center", fontsize=5.2, color=TEXT_2)
    _save(fig, "mini_3_homeostatic")


def mini_dem():
    fig, ax = _mini("Dead-end metabolite", CAT_COLOR["dem"])
    xs = [0.25, 0.65, 1.05, 1.45]
    labs = ["A", "B", "C", "?"]
    for i, (x, lab) in enumerate(zip(xs, labs)):
        if lab == "?":
            ax.text(
                x,
                0.62,
                "?",
                ha="center",
                va="center",
                fontsize=10,
                color=CAT_COLOR["dem"],
                weight="bold",
            )
        else:
            _node(
                ax,
                x,
                0.62,
                lab,
                r=0.1,
                fs=6,
                color=CAT_COLOR["dem"] if lab == "C" else TEXT_2,
            )
        if i < 2:
            _arrow(
                ax,
                (x, 0.62),
                (xs[i + 1], 0.62),
                color=GREY,
                lw=1.0,
                ls=(0, (2, 2)),
                sb=0.1 * 72 + 1.5,  # next node not drawn yet
            )
    _arrow(
        ax, (1.05, 0.62), (1.45, 0.62), color=CAT_COLOR["dem"], lw=0.6, ls=(0, (1, 2))
    )
    ax.text(
        0.9, 0.95, "C has no known consumer", ha="center", fontsize=5.3, color=TEXT_2
    )
    ax.text(
        0.9,
        0.25,
        "steady state forces v = 0\nfor the whole branch",
        ha="center",
        fontsize=5.3,
        color=TEXT_2,
    )
    _save(fig, "mini_4_dem")


if __name__ == "__main__":
    panel_a()
    mini_diversity()
    mini_condition()
    mini_homeostatic()
    mini_dem()
    print("saved to", OUT)

"""Figure 1 panels: reaction-usage pie, mean-flux distribution (panel C) and the
new-gene UpSet plot (panel D). Colours follow plotly's qualitative Pastel set;
every figure is saved as SVG + PNG with a transparent background.

Used from ``20260519_figure1.ipynb``; can also be run directly:

    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/figure1_panels.py"
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

mpl.rcParams.update(
    {
        "svg.fonttype": "none",  # keep text editable in Illustrator
        "pdf.fonttype": 42,
        "font.family": "Arial",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "savefig.transparent": True,
    }
)

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/heenasaqib/dev/vEcoli")
SIM_DIR = REPO / "out/Fig1/basal/baseline_2973_2026-05-18"
GENE_OUT = REPO / "notebooks/Heena notebooks/Metabolism_New Genes/out"

TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"

# plotly.express.colors.qualitative.Pastel, as hex
PASTEL = [
    "#66c5cc",  # 0 teal
    "#f6cf71",  # 1 yellow
    "#f89c74",  # 2 orange
    "#dcb0f2",  # 3 lavender
    "#87c55f",  # 4 green
    "#9eb9f3",  # 5 blue
    "#fe88b1",  # 6 pink
    "#c9db74",  # 7 lime
    "#8be0a4",  # 8 mint
    "#b497e7",  # 9 violet
    "#b3b3b3",  # 10 grey
]
BAR_C = PASTEL[0]
NONE_C = PASTEL[10]

# one colour per idea, shared by panel D and the schematics
CAT_COLOR = {
    "basal": PASTEL[0],
    "diversity": PASTEL[4],
    "pm": PASTEL[1],
    "condition": PASTEL[1],
    "homeostatic": PASTEL[6],
    "dem_homeo": PASTEL[3],
    "dem": PASTEL[2],
    "else": PASTEL[10],
}


def _save(fig, save_path: str | os.PathLike | None):
    if save_path is None:
        return
    fig.savefig(save_path, bbox_inches="tight", transparent=True)
    fig.savefig(
        str(save_path).rsplit(".", 1)[0] + ".png",
        dpi=300,
        bbox_inches="tight",
        transparent=True,
    )


# ------------------------------------------------- shared flux statistics


def reaction_flux_stats(
    fba: dict, metabolism, output: dict, subset: str = "new"
) -> tuple[pd.DataFrame, int]:
    """Per reaction: mean flux, steps active, usage class. Used by pie AND histogram.

    The first emitted timestep is dropped when it carries no flux at all (it is
    the initial state, written before the first FBA solve); otherwise no
    reaction could ever count as "always used".

    Returns (stats, n_timesteps_used).
    """
    c2m = np.asarray(output["listeners"]["enzyme_kinetics"]["counts_to_molar"])
    counts = pd.DataFrame(fba["estimated_fluxes"], columns=metabolism.reaction_names)
    if subset == "new":
        counts = counts[metabolism.parameters["fba_new_reaction_ids"]]
    elif subset != "all":
        raise ValueError(subset)
    molar = counts.mul(c2m, axis=0)
    if not (counts.iloc[0].abs() > 0).any():  # all 0 or NaN (initial emit)
        counts, molar = counts.iloc[1:], molar.iloc[1:]
    n_t = len(counts)
    steps = (counts.abs() > 0).sum()
    usage = np.select(
        [steps == 0, steps == n_t], ["Never used", "Always used"], "Occasionally used"
    )
    stats = pd.DataFrame(
        {
            "mean_flux_mmol_L_s": molar.mean(),
            "mean_flux_counts_s": counts.mean(),
            "steps_active": steps,
            "usage": usage,
        }
    ).rename_axis("reaction_id")
    return stats, n_t


# ------------------------------------------------------------ usage pie


USAGE_ORDER = ["Never used", "Occasionally used", "Always used"]
USAGE_COLOR = dict(zip(USAGE_ORDER, [PASTEL[0], PASTEL[1], PASTEL[2]]))


def plot_usage_pie(
    stats: pd.DataFrame,
    n_timesteps: int,
    what: str = "new reactions",
    save_path: str | os.PathLike | None = None,
):
    n = stats["usage"].value_counts().reindex(USAGE_ORDER, fill_value=0)
    total = int(n.sum())
    shown = n[n > 0]
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    wedges, _ = ax.pie(
        shown.values,
        colors=[USAGE_COLOR[k] for k in shown.index],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
    )
    ax.legend(
        wedges,
        [f"{k}  {v} ({100 * v / total:.1f}%)" for k, v in shown.items()],
        frameon=False,
        fontsize=7,
        loc="center left",
        bbox_to_anchor=(0.95, 0.5),
        handlelength=1,
        handleheight=1,
    )
    ax.set_title(
        f"Usage of {total:,} {what}\nover {n_timesteps:,} timesteps",
        fontsize=8,
        color=TEXT_2,
        loc="left",
    )
    ax.set_aspect("equal")
    _save(fig, save_path)
    return fig, n.to_dict()


# ------------------------------------------------------------ panel C


def _sci(x: float) -> str:
    m, e = f"{x:.0e}".split("e")
    e = int(e)
    return f"10$^{{{e}}}$" if m == "1" else f"{m}×10$^{{{e}}}$"


def plot_panel_c(
    stats: pd.DataFrame,
    one_molecule: float,
    n_timesteps: int,
    what: str = "new reactions",
    save_path: str | os.PathLike | None = None,
    zero_tol: float = 1e-12,
):
    """Broken-axis bar chart: never-used reactions vs decades of mean flux.

    ``one_molecule`` is min(counts_to_molar): the molar flux of 1 molecule/s.
    "0 (no flux)" uses the same rule as the pie's "Never used".
    """
    flux = stats["mean_flux_mmol_L_s"].abs()
    zero = stats["usage"] == "Never used"
    nz = flux[~zero]
    top = max(1.0, 10 ** np.ceil(np.log10(nz.max()))) if len(nz) else 1.0
    decades = [10.0**e for e in range(-4, int(np.log10(top)) + 1)]
    edges = [0.0, one_molecule] + decades
    labels = ["0\n(no flux)", "(0,\n1 molec/s)"] + [
        f"[{_sci(edges[i]) if i > 1 else '1 molec/s'},\n{_sci(edges[i + 1])})"
        for i in range(1, len(edges) - 1)
    ]
    counts = [int(zero.sum())] + list(np.histogram(nz, bins=edges)[0])
    assert sum(counts) == len(flux), (sum(counts), len(flux))

    fig, (ax_hi, ax_lo) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(0.45 * len(counts) + 0.8, 2.9),
        gridspec_kw={"height_ratios": [1, 2.2], "hspace": 0.08},
    )
    x = np.arange(len(counts))
    for ax in (ax_hi, ax_lo):
        ax.bar(x, counts, width=0.7, color=BAR_C, edgecolor="white", linewidth=1)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    lo_max = max(counts[1:]) * 1.2 + 1
    ax_lo.set_ylim(0, lo_max)
    ax_hi.set_ylim(counts[0] * 0.95, counts[0] * 1.03)
    ax_hi.spines["bottom"].set_visible(False)
    ax_hi.tick_params(axis="x", length=0)
    ax_hi.yaxis.set_major_locator(mpl.ticker.MaxNLocator(2, integer=True))
    ax_lo.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
    d = 0.015  # break marks
    kw = dict(color=TEXT, clip_on=False, linewidth=0.8)
    ax_hi.plot((-d, d), (-d * 2.2, d * 2.2), transform=ax_hi.transAxes, **kw)
    ax_lo.plot((-d, d), (1 - d, 1 + d), transform=ax_lo.transAxes, **kw)
    for xi, c in zip(x, counts):
        ax = ax_hi if xi == 0 else ax_lo
        off = counts[0] * 0.004 if xi == 0 else lo_max * 0.02
        ax.text(xi, c + off, str(c), ha="center", va="bottom", fontsize=7, color=TEXT)
    ax_lo.set_xticks(x)
    ax_lo.set_xticklabels(labels, fontsize=6)
    ax_lo.set_xlabel("Mean estimated flux (mmol/L/s)", fontsize=8)
    fig.supylabel(what[0].upper() + what[1:], fontsize=8, x=0.02)
    pct = 100 * counts[0] / len(flux)
    ax_hi.set_title(
        f"{counts[0]:,}/{len(flux):,} {what} ({pct:.1f}%) carry no flux\n"
        f"in any of {n_timesteps:,} timesteps",
        fontsize=8,
        color=TEXT_2,
        loc="left",
    )
    _save(fig, save_path)
    return fig, dict(zip([lab.replace("\n", " ") for lab in labels], counts))


# ------------------------------------------------------------ panel D


CAT_LABEL = {
    "basal": "Used in basal",
    "diversity": "Used with diversity term",
    "pm": "Active in PM screen",
    "condition": "Needs untested condition",
    "homeostatic": "Homeostatic",
    "dem_homeo": "DEM | Homeostatic",
    "dem": "DEM",
    "else": "Else",
}
GROUP = {
    "basal": "Basal / diversity",
    "diversity": "Basal / diversity",
    "pm": "Condition / PM",
    "condition": "Condition / PM",
    "homeostatic": "Homeostatic",
    "dem_homeo": "DEM | Homeostatic",
    "dem": "DEM",
    "else": "Else",
}


def assign_panel_d_categories(
    categories_csv: str | os.PathLike = GENE_OUT / "new_gene_categories.csv",
    usage_csv: str | os.PathLike = GENE_OUT / "new_gene_usage_summary.csv",
) -> pd.DataFrame:
    """One exclusive category per new gene (kept for the assignment table).

    Priority: has_DEM & homeostatic -> DEM | Homeostatic; has_DEM -> DEM;
    condition/phenotypic -> Condition / PM; basal/diversity; homeostatic; else.
    """
    cat = pd.read_csv(categories_csv)
    use = pd.read_csv(usage_csv)[["gene_id", "has_DEM"]]
    df = cat.merge(use, on="gene_id", how="left", validate="one_to_one")
    dem = df["has_DEM"].astype("boolean").fillna(False).astype(bool)
    c = df["category"]
    key = np.select(
        [
            dem & (c == "homeostatic"),
            dem,
            c == "phenotypic",
            c == "condition",
            (c == "basal/diversity") & (df["used_basal"] == True),  # noqa: E712
            c == "basal/diversity",
            c == "homeostatic",
        ],
        ["dem_homeo", "dem", "pm", "condition", "basal", "diversity", "homeostatic"],
        default="else",
    )
    df["panel_d_key"] = key
    df["panel_d_label"] = df["panel_d_key"].map(CAT_LABEL)
    df["panel_d_group"] = df["panel_d_key"].map(GROUP)
    return df


# set name -> (membership rule, colour); order = matrix rows top to bottom
UPSET_SETS = {
    "DEM": (lambda d: d.has_DEM.astype(str).eq("True"), CAT_COLOR["dem"]),
    "Homeostatic": (lambda d: d.category.eq("homeostatic"), CAT_COLOR["homeostatic"]),
    "Basal model": (lambda d: d.used_basal.astype(bool), CAT_COLOR["basal"]),
    "Diversity term": (
        lambda d: d.used_diversity.astype(bool),
        CAT_COLOR["diversity"],
    ),
    # measured (flux in PM / supplementary wells) OR predicted (category 'condition')
    "PM screen | Condition": (
        lambda d: (
            d.used_phenotypic_array.astype(str).isin(["True", "Supplementary True"])
            | d.category.eq("condition")
        ),
        CAT_COLOR["pm"],
    ),
}


def upset_membership(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({k: f(df) for k, (f, _) in UPSET_SETS.items()}).astype(bool)


def plot_panel_d_upset(df: pd.DataFrame, save_path: str | os.PathLike | None = None):
    """UpSet plot of the new-gene annotations (adapted from panelD_upset.py)."""
    names = list(UPSET_SETS)
    colors = [c for _, c in UPSET_SETS.values()]
    M = upset_membership(df)
    cnt = M.apply(tuple, axis=1).value_counts().sort_values(ascending=False)
    none = tuple([False] * len(names))
    cnt = cnt[
        [k for k in cnt.index if k != none] + ([none] if none in cnt.index else [])
    ]

    fig = plt.figure(figsize=(6.0, 3.6))
    gs = GridSpec(
        2,
        2,
        width_ratios=[1.1, 4],
        height_ratios=[3, 1.6],
        wspace=0.42,
        hspace=0.04,
        figure=fig,
    )
    axb = fig.add_subplot(gs[0, 1])
    axm = fig.add_subplot(gs[1, 1], sharex=axb)
    axs = fig.add_subplot(gs[1, 0], sharey=axm)

    x = np.arange(len(cnt))
    axb.bar(
        x,
        cnt.values,
        width=0.6,
        color=[NONE_C if k == none else BAR_C for k in cnt.index],
    )
    for xi, v in zip(x, cnt.values):
        axb.text(
            xi,
            v + cnt.max() * 0.015,
            str(v),
            ha="center",
            va="bottom",
            fontsize=7,
            color=TEXT,
        )
    axb.set_ylim(0, cnt.max() * 1.12)
    axb.set_ylabel("Genes in intersection", fontsize=8)
    axb.spines["bottom"].set_visible(False)
    axb.tick_params(axis="x", bottom=False, labelbottom=False)
    axb.grid(axis="y", color=GRID, lw=0.6)
    axb.set_axisbelow(True)

    ny = len(names)
    ys = np.arange(ny)[::-1]
    for i in range(ny):
        if i % 2 == 0:
            axm.axhspan(ys[i] - 0.5, ys[i] + 0.5, color="#f4f4f2", zorder=0, lw=0)
    for xi, k in zip(x, cnt.index):
        on = [i for i in range(ny) if k[i]]
        axm.scatter([xi] * ny, ys, s=34, color="#e6e6e3", zorder=2, lw=0)
        if on:
            if len(on) > 1:
                axm.plot(
                    [xi, xi],
                    [ys[on].min(), ys[on].max()],
                    color=TEXT_2,
                    lw=1.2,
                    zorder=2,
                )
            axm.scatter(
                [xi] * len(on),
                ys[on],
                s=40,
                color=[colors[i] for i in on],
                edgecolor=TEXT_2,
                lw=0.6,
                zorder=3,
            )
    axm.set_yticks(ys)
    axm.set_yticklabels(
        [n.replace(" | ", " |\n") for n in names], fontsize=8, linespacing=0.95
    )
    axm.set_ylim(-0.5, ny - 0.5)
    axm.set_xlim(-0.6, len(x) - 0.4)
    axm.set_xticks(x)
    axm.set_xticklabels(
        ["none" if k == none else "" for k in cnt.index], fontsize=7, color=TEXT_2
    )
    axm.tick_params(left=False, bottom=False)
    for s in axm.spines.values():
        s.set_visible(False)

    sz = M.sum()
    axs.barh(ys, sz.values, height=0.55, color=colors)
    axs.invert_xaxis()
    for y, v in zip(ys, sz.values):
        axs.text(
            v + sz.max() * 0.04,
            y,
            str(v),
            ha="right",
            va="center",
            fontsize=7,
            color=TEXT,
        )
    axs.tick_params(axis="y", left=False, labelleft=False)
    axs.spines["left"].set_visible(False)
    axs.spines["right"].set_visible(False)
    axs.set_xlabel("Set size", fontsize=8)
    axs.set_xlim(sz.max() * 1.45, 0)

    fig.suptitle(
        f"Overlap of new-gene annotations (n = {len(df)} genes)",
        x=0.1,
        ha="left",
        fontsize=9,
        weight="bold",
    )
    _save(fig, save_path)
    return fig, cnt


# ---------------------------------------------------------------- main


def _load_sim(sim_dir: Path = SIM_DIR):
    import dill

    out = np.load(sim_dir / "0_output.npy", allow_pickle=True).item()["agents"]["0"]
    with open(sim_dir / "agent_steps.pkl", "rb") as f:
        met = dill.load(f)["ecoli-metabolism-redux-classic"]
    return out["listeners"]["fba_results"], met, out


def make_all(fba, met, out, fig_dir: Path = SIM_DIR / "figures"):
    one_molecule = float(np.min(out["listeners"]["enzyme_kinetics"]["counts_to_molar"]))
    summary = {}
    for subset, what, prefix in [
        ("new", "new reactions", "new_rxns_"),
        ("all", "reactions", "all_rxns_"),
    ]:
        stats, n_t = reaction_flux_stats(fba, met, out, subset)
        stats.to_csv(fig_dir / f"{prefix}flux_usage_table.csv")
        _, pie = plot_usage_pie(
            stats, n_t, what, fig_dir / f"{prefix}reaction_usage_pie_chart_v2.svg"
        )
        _, hist = plot_panel_c(
            stats,
            one_molecule,
            n_t,
            what,
            fig_dir / f"{prefix}mean_flux_distribution_v2.svg",
        )
        assert pie["Never used"] == hist["0 (no flux)"]
        summary[subset] = {"timesteps": n_t, "pie": pie, "hist": hist}
    plt.close("all")

    d = assign_panel_d_categories()
    d[
        [
            "gene_id",
            "gene_name",
            "category",
            "has_DEM",
            "used_basal",
            "used_diversity",
            "used_phenotypic_array",
            "panel_d_group",
            "panel_d_label",
        ]
    ].to_csv(GENE_OUT / "new_gene_panelD_assignment.csv", index=False)
    _, cnt = plot_panel_d_upset(d, GENE_OUT / "panelD_upset.svg")
    summary["upset_set_sizes"] = upset_membership(d).sum().to_dict()
    summary["upset_intersections"] = {
        " & ".join(n for n, on in zip(UPSET_SETS, k) if on) or "none": int(v)
        for k, v in cnt.items()
    }
    plt.close("all")
    return summary


if __name__ == "__main__":
    import pprint

    pprint.pprint(make_all(*_load_sim()), width=100, sort_dicts=False)

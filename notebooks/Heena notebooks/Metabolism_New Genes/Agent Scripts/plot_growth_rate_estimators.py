"""Compare the two dm/dt-derived growth-rate estimators across PM conditions.

Blue  = represented biomass classes only (small-molecule mass flux / TOTAL dry
        mass).  No assumption: protein/RNA/DNA simply contribute nothing.
Orange = whole cell under balanced growth (the same mass flux divided by the
        dry mass of the represented classes only).

Both are mass-weighted means of the per-metabolite implied rates, which are
drawn as translucent dots behind each summary mark so the spread is visible.
All conditions are evaluated at a common reference doubling time so that the
per-metabolite rates are comparable across panels (otherwise the fixed point
clips to 100 min for the starved wells and rescales everything by ~1.8x).

Writes ``growth_rate_estimators.html`` and ``.png`` next to this file.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

NB_DIR = (
    Path(__file__).resolve().parent.parent
)  # Metabolism_New Genes (data and outputs)
HEENA_DIR = (
    NB_DIR / "Heena Scripts"
)  # growth_rate_from_dmdt.py, 202607_run_phenotypic_arrays.py
REPO_ROOT = NB_DIR.parents[2]
sys.path.insert(0, str(HEENA_DIR))
sys.path.insert(0, "/Users/heenasaqib/.claude/jobs/aaf5e48e/tmp")

import growth_rate_from_dmdt as G  # noqa: E402
import nfm  # noqa: E402  (scratch LP builder)
from wholecell.utils import units  # noqa: E402

BLUE = "#2a78d6"
ORANGE = "#eb6834"
SURFACE = "#fcfcfb"
INK = "#1b1b1b"
MUTED = "#6b6b6b"
GRID = "#e2e2de"

SIM = str(
    REPO_ROOT / "out/phenotypic/basal_new_reactions_bobindex397_sec_500_2026-07-30"
)
W397 = {
    "homeostatic": 0.023749,
    "secretion": 0.00005,
    "efficiency": 2.33e-07,
    "kinetics": 0.000031,
    "diversity": 0.008771,
}


def load_pheno():
    spec = importlib.util.spec_from_file_location(
        "pheno_run", HEENA_DIR / "202607_run_phenotypic_arrays.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    pheno = load_pheno()
    fba, _bulk, metabolism, output = pheno.load_sim(SIM + "/")
    conds = pheno.build_conditions(str(NB_DIR / "compound_mapping.csv"))

    volume = np.asarray(output["listeners"]["mass"]["volume"])
    igr = np.asarray(output["listeners"]["mass"]["instantaneous_growth_rate"])
    mu_sim = float(np.nanmean(igr[50:])) * G.SEC_PER_HOUR
    n_avogadro = metabolism.parameters["avogadro"].asNumber(1 / units.mol)
    volume_of_c2m = 1e15 / (n_avogadro * metabolism.counts_to_molar.asNumber() * 1e-3)
    nfm_scale = volume_of_c2m / volume.mean()

    cases = {
        "glucose<br>(basal)": {"Add": set(), "Remove": set()},
        "PM1 B3<br>glycerol": conds["PM1_B3"],
        "PM1 A5<br>succinate": conds["PM1_A5"],
        "PM1 A7<br>L-aspartate": conds["PM1_A7"],
        "PM1 C3<br>malate MAL[e]": {
            "Add": {"MAL[e]"},
            "Remove": conds["PM1_C3"]["Remove"],
        },
        "PM1 A1<br>no carbon": conds["PM1_A1"],
    }

    # Reference doubling time: the fixed point for the unstressed basal case.
    model, targ, conc, kin, maint = nfm.build(metabolism, fba)[:5]
    basal = G.growth_rate_from_dmdt(
        np.asarray(nfm.solve(model, targ, conc, kin, maint, W397)["dm"])[
            model.homeostatic_idx
        ],
        metabolism,
        dmdt_scale=nfm_scale,
    )
    tau_ref = basal["doubling_time_used_min"]

    results = {}
    for label, cond in cases.items():
        model, targ, conc, kin, maint = nfm.build(
            metabolism, fba, add=cond["Add"], remove=cond["Remove"]
        )[:5]
        sol = nfm.solve(model, targ, conc, kin, maint, W397)
        dmdt = np.asarray(sol["dm"])[model.homeostatic_idx]
        results[label] = G.growth_rate_from_dmdt(
            dmdt,
            metabolism,
            dmdt_scale=nfm_scale,
            fixed_doubling_time_min=tau_ref,
        )

    labels = list(results)
    x_index = {label: i for i, label in enumerate(labels)}
    offset = 0.17
    rng = np.random.default_rng(0)

    fig = go.Figure()
    series = (
        (
            "represented classes only",
            BLUE,
            "diamond",
            -offset,
            "mu_represented_per_h",
            "doubling_time_represented_min",
            lambda r: r["represented_mass_fraction"],
        ),
        (
            "whole cell (balanced growth)",
            ORANGE,
            "circle",
            offset,
            "mu_whole_cell_per_h",
            "doubling_time_whole_cell_min",
            lambda r: 1.0,
        ),
    )

    for name, color, symbol, dx, mu_key, tau_key, dot_scale in series:
        dot_x, dot_y, dot_text = [], [], []
        for label, result in results.items():
            frame = result["per_metabolite"]
            scale = dot_scale(result)
            jitter = rng.uniform(-0.055, 0.055, len(frame))
            dot_x.extend(x_index[label] + dx + jitter)
            dot_y.extend(frame["implied_mu_per_h"].values * scale)
            dot_text.extend(
                f"<b>{met}</b> ({row['class']})<br>"
                f"implied mu {row['implied_mu_per_h'] * scale:.4g} /h<br>"
                f"implied doubling time {row['implied_doubling_time_min']:.4g} min<br>"
                f"{row['fold_vs_median']:.3g}x median &middot; "
                f"{100 * row['mass_fraction_of_dry_mass']:.2f}% of dry mass"
                for met, row in frame.iterrows()
            )
        fig.add_trace(
            go.Scatter(
                x=dot_x,
                y=dot_y,
                mode="markers",
                marker=dict(size=5, color=color, opacity=0.35, line=dict(width=0)),
                name=f"{name}: per-metabolite",
                legendgroup=name,
                showlegend=False,
                text=dot_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )
        mus = [results[label][mu_key] for label in labels]
        fig.add_trace(
            go.Scatter(
                x=[x_index[label] + dx for label in labels],
                y=mus,
                mode="markers+text",
                marker=dict(
                    size=13,
                    color=color,
                    symbol=symbol,
                    line=dict(color=SURFACE, width=1.5),
                ),
                text=[f"{m:.3g}" for m in mus],
                textposition="middle right" if dx > 0 else "middle left",
                textfont=dict(color=INK, size=11),
                name=name,
                legendgroup=name,
                customdata=[
                    [
                        results[label][tau_key],
                        results[label]["represented_mass_fraction"],
                        results[label]["spread"]["min_fold_vs_median"],
                        results[label]["spread"]["max_fold_vs_median"],
                        len(results[label]["warnings"]),
                    ]
                    for label in labels
                ],
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    "%{x}<br>mu = %{y:.4g} /h<br>"
                    "doubling time = %{customdata[0]:.4g} min<br>"
                    "represented mass fraction = %{customdata[1]:.3f}<br>"
                    "per-metabolite fold vs median: "
                    "%{customdata[2]:.3g} to %{customdata[3]:.3g}<br>"
                    "%{customdata[4]} warning(s)<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.add_hline(
        y=mu_sim,
        line=dict(color=MUTED, width=1, dash="dash"),
        annotation_text=(
            f"simulation instantaneous_growth_rate = {mu_sim:.3f} /h "
            f"({G.LN2 / mu_sim * 60:.1f} min)"
        ),
        annotation_position="top left",
        annotation_font=dict(color=INK, size=11),
    )

    fig.update_layout(
        template="simple_white",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=INK, size=12),
        title=dict(
            text=(
                "Growth rate implied by the standalone-FBA homeostatic dm/dt"
                "<br><sup>Dots: the 30 biomass metabolites' individually implied "
                f"rates. Both estimators are mass-weighted means of them. "
                f"Biomass composition fixed at tau = {tau_ref:.1f} min.</sup>"
            ),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(
            tickmode="array",
            tickvals=list(x_index.values()),
            ticktext=labels,
            range=[-0.55, len(labels) - 0.45],
            showgrid=False,
            linecolor=GRID,
            ticks="outside",
            tickcolor=GRID,
        ),
        yaxis=dict(
            title="specific growth rate (1/h, dry-mass basis)",
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            linecolor=GRID,
            ticks="outside",
            tickcolor=GRID,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.0,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=80, r=40, t=110, b=70),
        width=1000,
        height=600,
        hovermode="closest",
    )

    html_path = NB_DIR / "growth_rate_estimators.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    print("wrote", html_path)
    try:
        png_path = NB_DIR / "growth_rate_estimators.png"
        fig.write_image(str(png_path), scale=2)
        print("wrote", png_path)
    except Exception as exc:  # pragma: no cover - kaleido optional
        print("PNG export skipped:", exc)

    for label, result in results.items():
        print(
            f"{label.replace('<br>', ' '):26s} "
            f"repr {result['mu_represented_per_h']:8.4f} /h   "
            f"whole {result['mu_whole_cell_per_h']:8.4f} /h   "
            f"f_repr {result['represented_mass_fraction']:.4f}   "
            f"fold {result['spread']['min_fold_vs_median']:.3g}.."
            f"{result['spread']['max_fold_vs_median']:.3g}   "
            f"{len(result['warnings'])} warning(s)"
        )
    print(f"simulation listener mu = {mu_sim:.4f} /h")


if __name__ == "__main__":
    main()

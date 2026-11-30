"""Shared helpers for "is each new metabolic gene used?" analyses.

Used by the phenotype-microarray workflow
(``notebooks/Heena notebooks/Metabolism_New Genes/202607_plot_gene_flux_dumbbell.py``,
one row per PM well) and by the whole-cell multivariant analysis
:py:mod:`ecoli.analysis.multivariant.new_gene_activation` (one row per timestep).

Gene -> reaction mapping is enzyme-mediated: each gene's "Enzyme encoded"
value(s) in new_metabolic_gene_annotation.csv are looked up in
reaction_catalysts (FBA reaction -> catalyzing enzyme ids, compartment tags
stripped) to find every FBA-level reaction that enzyme catalyzes, which is then
collapsed to base reaction ids via fba_reaction_ids_to_base_reaction_ids.
"""

import ast
import os

import altair as alt
import pandas as pd
import plotly.colors as pc

GENE_ANNOTATION_CSV = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        "../../notebooks/Heena notebooks/Metabolism_New Genes",
        "new_metabolic_gene_annotation.csv",
    )
)

MARK_COLOR = pc.qualitative.Pastel[2]
LINE_COLOR = "#dddddd"
REFERENCE_COLOR = "#9e9e9e"
TEXT_COLOR = "#444444"
COVERAGE_BASE_COLOR = "#b8cadd"
FRACTION_TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1.0]


def shade_palette(base_hex, n, darkest="#2f4a66"):
    """n colors starting at base_hex and stepping toward ``darkest``, so
    variant 0 keeps the base color and later variants get darker shades."""
    if n <= 1:
        return [base_hex][:n]

    def to_rgb(h):
        return [int(h[i : i + 2], 16) for i in (1, 3, 5)]

    start, end = to_rgb(base_hex), to_rgb(darkest)
    colors = []
    for i in range(n):
        t = i / (n - 1)
        rgb = [round(s + (e - s) * t) for s, e in zip(start, end)]
        colors.append("#" + "".join(f"{c:02x}" for c in rgb))
    return colors


COVERAGE_CATEGORY_ORDER = [
    "used in no conditions",
    "used in only one condition",
    "other",
    "used in all conditions",
]


def coverage_category_order(noun="condition"):
    """COVERAGE_CATEGORY_ORDER with "condition(s)" replaced by ``noun``."""
    return [
        c.replace("conditions", f"{noun}s").replace("condition", noun)
        for c in COVERAGE_CATEGORY_ORDER
    ]


def write_altair_figure(chart, out_dir, stem):
    """Write both an interactive out_dir/stem.html and a static
    out_dir/svg/stem.svg (vl-convert) version of an Altair chart, matching
    the convention used by write_figure() in 202607_plot_phenotypic_results.py."""
    html_path = out_dir / f"{stem}.html"
    chart.save(html_path)
    svg_dir = out_dir / "svg"
    svg_dir.mkdir(parents=True, exist_ok=True)
    svg_path = svg_dir / f"{stem}.svg"
    chart.save(svg_path)
    return html_path, svg_path


def _parse_enzyme_list(value):
    """Parse an "Enzyme encoded" cell: a bracket-list-string (e.g.
    "['PYRUVATEDEH-CPLX', 'E1P-CPLX']") -> list; a bare non-null string
    (e.g. "AAS-MONOMER") -> single-item list; NaN -> empty list."""
    if pd.isna(value):
        return []
    value = str(value).strip()
    if value.startswith("["):
        return ast.literal_eval(value)
    return [value]


def strip_catalyst_tags(reaction_catalysts):
    """Drop the compartment tag from catalyst ids ("EG11833-MONOMER[i]" ->
    "EG11833-MONOMER") so they match the bare ids in the annotation CSV's
    "Enzyme encoded" column (same stripping as 202607_run_phenotypic_arrays.py
    --capture-fluxes applies to its reaction_catalysts side-car)."""
    return {
        rxn: [catalyst.split("[")[0] for catalyst in catalysts]
        for rxn, catalysts in reaction_catalysts.items()
    }


def load_gene_to_base_reactions(gene_annotation_csv, reaction_catalysts, fba_to_base):
    """Map each new gene (keyed by "Gene ID (EcoCyc)") to the set of base
    reaction ids its enzyme(s) catalyze: gene -> enzyme(s) ["Enzyme
    encoded"] -> fba-level reactions [reaction_catalysts, already
    tag-stripped] -> base reaction ids [fba_to_base].
    Returns (genes_df, gene_id -> set-of-base-reaction-ids)."""
    genes_df = pd.read_csv(gene_annotation_csv)
    genes_to_enzymes = genes_df.set_index("Gene ID (EcoCyc)")[
        "Enzyme encoded"
    ].to_dict()

    enzyme_to_fba_reactions = {}
    for rxn, enzymes in reaction_catalysts.items():
        for enzyme in enzymes:
            enzyme_to_fba_reactions.setdefault(enzyme, []).append(rxn)

    gene_to_base_reactions = {}
    for gene_id, enzyme_value in genes_to_enzymes.items():
        fba_reactions = set()
        for enzyme in _parse_enzyme_list(enzyme_value):
            fba_reactions.update(enzyme_to_fba_reactions.get(enzyme, []))
        gene_to_base_reactions[gene_id] = {fba_to_base.get(r, r) for r in fba_reactions}
    return genes_df, gene_to_base_reactions


def compute_has_flux_fraction(flux_df, gene_to_base_reactions, epsilon):
    """Per gene, the fraction of wells (rows of flux_df) where at least one
    of its mapped base-reaction columns has |flux| > epsilon. Reaction ids
    not present in this model's flux_df columns are dropped -- treated as
    no-flux by construction, not an error (a handful of base reaction ids
    can differ between checkpoints' networks).

    Returns (gene_id -> fraction, gene_id -> n_mapped_reactions_present,
    gene_id -> n_wells_with_flux)."""
    columns = set(flux_df.columns)
    fractions, coverage, well_counts = {}, {}, {}
    for gene_id, base_reactions in gene_to_base_reactions.items():
        present = base_reactions & columns
        coverage[gene_id] = len(present)
        if not present:
            fractions[gene_id] = 0.0
            well_counts[gene_id] = 0
            continue
        has_flux = (flux_df[list(present)].abs() > epsilon).any(axis=1)
        well_counts[gene_id] = int(has_flux.sum())
        fractions[gene_id] = float(has_flux.mean())
    return fractions, coverage, well_counts


def categorize_condition_coverage(n_wells_with_flux, n_wells, noun="condition"):
    """Bucket one gene's raw well-count into one of the 4 coverage
    categories. Branch order matters for the degenerate n_wells<=1 cases:
    checking ==0 and ==n_wells before ==1 means a gene with flux in a
    single-well run's only well is classified as "all conditions" (the
    stronger claim), not "only one condition"."""
    none_, one, other, all_ = coverage_category_order(noun)
    if n_wells_with_flux == 0:
        return none_
    if n_wells_with_flux == n_wells:
        return all_
    if n_wells_with_flux == 1:
        return one
    return other


def compute_condition_coverage_counts(result_df, n_wells, noun="condition"):
    """Categorize every gene in result_df (expected to be the FULL,
    unfiltered-by---top-n set) into the coverage-category buckets.
    Returns a DataFrame with columns ["category", "count"], zero-filled for
    any empty bucket."""
    categories = result_df["n_wells_with_flux"].apply(
        categorize_condition_coverage, n_wells=n_wells, noun=noun
    )
    counts = categories.value_counts().reindex(
        coverage_category_order(noun), fill_value=0
    )
    return counts.rename_axis("category").reset_index(name="count")


def build_lollipop_figure(
    result_df,
    orientation,
    run_name,
    title=None,
    value_title="Fraction of conditions with flux",
):
    """Lollipop chart: one stem+dot per gene, stem from 0 to fraction, dot
    at the tip, single MARK_COLOR (no legend -- one series). result_df is
    expected pre-sorted by fraction descending; genes are plotted in that
    order.

    orientation="horizontal": genes on y (categorical), fraction on x
    [0, 1], height scales with gene count.
    orientation="vertical": genes on x (categorical, rotated labels),
    fraction on y [0, 1], width scales with gene count instead."""
    if title is None:
        title = (
            "New Metabolic Gene Usage: Fraction of PM Conditions With "
            f"Flux ({run_name})"
        )
    labels = result_df["gene_label"].tolist()
    n_genes = len(result_df)
    size = max(600, 22 * n_genes)
    # Extra room past 1.0 for the "n/N" labels; ticks stay at 0-1
    frac_scale = alt.Scale(domain=[-0.02, 1.3])
    frac_axis = alt.Axis(values=FRACTION_TICKS)
    plot_df = result_df.assign(zero=0.0)

    if orientation == "horizontal":
        cat_axis = alt.Y("gene_label:N", sort=labels, title="Gene")
        stem_encode = dict(
            y=cat_axis, x=alt.X("zero:Q", scale=frac_scale), x2="fraction:Q"
        )
        dot_encode = dict(
            y=cat_axis,
            x=alt.X("fraction:Q", scale=frac_scale, axis=frac_axis, title=value_title),
        )
        text_mark = dict(align="left", baseline="middle", dx=8)
        width, height = 460, size
    else:
        cat_axis = alt.X(
            "gene_label:N",
            sort=labels,
            title="Gene",
            axis=alt.Axis(labelAngle=-90),
        )
        stem_encode = dict(
            x=cat_axis, y=alt.Y("zero:Q", scale=frac_scale), y2="fraction:Q"
        )
        dot_encode = dict(
            x=cat_axis,
            y=alt.Y("fraction:Q", scale=frac_scale, axis=frac_axis, title=value_title),
        )
        text_mark = dict(align="left", baseline="middle", angle=270, dx=8)
        width, height = size, 460

    rules = alt.Chart(plot_df).mark_rule(color=LINE_COLOR).encode(**stem_encode)
    points = (
        alt.Chart(plot_df)
        .mark_circle(size=80, color=MARK_COLOR)
        .encode(tooltip=["gene_label:N", "fraction_label:N"], **dot_encode)
    )
    counts = (
        alt.Chart(plot_df)
        .mark_text(fontSize=10, color=TEXT_COLOR, **text_mark)
        .encode(text="fraction_label:N", **dot_encode)
    )

    chart = (
        (rules + points + counts)
        .properties(width=width, height=height, title=title)
        .configure_axis(labelLimit=200)
    )
    return chart


def build_dumbbell_figure(
    dumbbell_df,
    ref_label,
    var_label,
    title,
    value_title="Fraction of timesteps with flux",
):
    """Dumbbell chart: one row per gene, a line from the reference fraction to
    the variant fraction, a gray dot for the reference and a colored dot for
    the variant, and the variant's "n/N" (label_var) just right of the
    rightmost dot. dumbbell_df needs columns gene_label, fraction_ref,
    fraction_var (and optionally label_ref / label_var for tooltips); genes
    are plotted in dumbbell_df's row order."""
    labels = dumbbell_df["gene_label"].tolist()
    frac_scale = alt.Scale(domain=[-0.02, 1.3])
    frac_axis = alt.Axis(values=FRACTION_TICKS)
    cat_axis = alt.Y("gene_label:N", sort=labels, title="Gene")
    dumbbell_df = dumbbell_df.assign(
        label_x=dumbbell_df[["fraction_ref", "fraction_var"]].max(axis=1)
    )
    long_df = pd.concat(
        [
            dumbbell_df.assign(
                fraction=dumbbell_df["fraction_ref"],
                series=ref_label,
                count_label=dumbbell_df.get("label_ref", ""),
            ),
            dumbbell_df.assign(
                fraction=dumbbell_df["fraction_var"],
                series=var_label,
                count_label=dumbbell_df.get("label_var", ""),
            ),
        ],
        ignore_index=True,
    )
    rules = (
        alt.Chart(dumbbell_df)
        .mark_rule(color=LINE_COLOR, strokeWidth=2)
        .encode(
            y=cat_axis,
            x=alt.X("fraction_ref:Q", scale=frac_scale),
            x2="fraction_var:Q",
        )
    )
    points = (
        alt.Chart(long_df)
        .mark_circle(size=80, opacity=0.9)
        .encode(
            y=cat_axis,
            x=alt.X("fraction:Q", scale=frac_scale, axis=frac_axis, title=value_title),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=[ref_label, var_label], range=[REFERENCE_COLOR, MARK_COLOR]
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["gene_label:N", "series:N", "count_label:N"],
        )
    )
    counts = (
        alt.Chart(dumbbell_df)
        .mark_text(align="left", baseline="middle", dx=8, fontSize=10, color=TEXT_COLOR)
        .encode(
            y=cat_axis,
            x=alt.X("label_x:Q", scale=frac_scale),
            text="label_var:N",
        )
    )
    return (
        (rules + points + counts)
        .properties(width=460, height=max(600, 22 * len(dumbbell_df)), title=title)
        .configure_axis(labelLimit=200)
    )


def build_condition_coverage_bar_figure(
    category_counts, n_wells, run_name, title=None, noun="condition"
):
    """Bar chart of gene counts per condition-coverage category, computed
    over ALL genes regardless of --top-n."""
    if title is None:
        title = (
            "New Metabolic Gene Condition-Coverage Categories "
            f"({run_name}, n={n_wells} wells, all genes)"
        )
    x_enc = alt.X(
        "category:N",
        sort=coverage_category_order(noun),
        title=None,
        axis=alt.Axis(labelAngle=-20),
    )
    y_enc = alt.Y("count:Q", title="Number of genes")
    bars = (
        alt.Chart(category_counts)
        .mark_bar(color=MARK_COLOR)
        .encode(x=x_enc, y=y_enc, tooltip=["category:N", "count:Q"])
    )
    counts = (
        alt.Chart(category_counts)
        .mark_text(dy=-6, fontSize=11, color=TEXT_COLOR)
        .encode(x=x_enc, y=y_enc, text="count:Q")
    )
    chart = (bars + counts).properties(width=400, height=300, title=title)
    return chart


def build_coverage_grouped_figure(
    category_counts, variant_order, title, noun="condition"
):
    """One bar chart with every variant side by side inside each coverage
    category, shaded from COVERAGE_BASE_COLOR (first variant) to dark
    blue-gray, with the gene count on top of each bar. category_counts needs
    columns category, count, variant_label."""
    colors = shade_palette(COVERAGE_BASE_COLOR, len(variant_order))
    x_enc = alt.X(
        "category:N",
        sort=coverage_category_order(noun),
        title=None,
        axis=alt.Axis(labelAngle=0),
    )
    offset = alt.XOffset("variant_label:N", sort=variant_order)
    y_enc = alt.Y("count:Q", title="Number of genes")
    bars = (
        alt.Chart(category_counts)
        .mark_bar()
        .encode(
            x=x_enc,
            xOffset=offset,
            y=y_enc,
            color=alt.Color(
                "variant_label:N",
                sort=variant_order,
                scale=alt.Scale(domain=variant_order, range=colors),
                title="Variant",
            ),
            tooltip=["variant_label:N", "category:N", "count:Q"],
        )
    )
    counts = (
        alt.Chart(category_counts)
        .mark_text(dy=-6, fontSize=10, color=TEXT_COLOR)
        .encode(x=x_enc, xOffset=offset, y=y_enc, text="count:Q")
    )
    n_categories = len(COVERAGE_CATEGORY_ORDER)
    return (bars + counts).properties(
        width=max(420, 36 * len(variant_order) * n_categories), height=320, title=title
    )

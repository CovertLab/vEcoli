"""Estimate specific growth rate from a standalone-FBA homeostatic dm/dt vector.

Background
----------
``MetabolismReduxClassic`` carries 172 "homeostatic metabolites", but only a
subset of those are *biomass*.  The split already exists in the codebase:

* ``reconstruction/ecoli/dataclasses/growth_rate_dependent_parameters.py``
  ``Mass.getBiomassAsConcentrations`` (line 311) builds concentration targets
  from the six within-class mass-fraction tables in
  ``reconstruction/ecoli/flat/mass_fractions/`` (glycogen, murein, LPS, lipid,
  ion, soluble) times the class-level dry-mass fractions in
  ``reconstruction/ecoli/flat/dry_mass_composition.tsv``.  Every id it touches
  is asserted *not* to be in ``self._metTargetIds`` (lines 340-420), and
  ``_metTargetIds`` (line 65) is exactly
  ``[x["Metabolite"] + "[c]" for x in raw_data.metabolite_concentrations]``,
  i.e. ``reconstruction/ecoli/flat/metabolite_concentrations.tsv`` -- the
  metabolome-measurement targets, which are *not* biomass.
* The forward construction is, per metabolite,

      conc_i = within_class_frac_i * class_frac(tau) * initDryMass
               / (MW_i * initCellVolume)

  and because ``initCellVolume = initDryMass / (rho * f_dry)`` the dry mass
  cancels, leaving ``conc_i = within_class_frac_i * class_frac(tau) *
  rho * f_dry / MW_i``.  The only doubling-time dependence is ``class_frac``.

This module inverts that construction: given dm/dt (mmol/L/s) it recovers a
specific growth rate.

Two growth rates are returned, and they are *not* the same thing:

``mu_represented_per_h``
    Mass production rate of the represented biomass metabolites divided by the
    **whole** dry mass.  This is a strict lower bound on the whole-cell growth
    rate: protein + RNA + DNA are 75-83% of dry mass and are made by other
    processes, so they contribute nothing here.
``mu_whole_cell_per_h``
    The same mass production rate divided by the dry mass **of the represented
    classes only** (``represented_mass_fraction * dry_mass``).  Under the
    balanced-growth assumption (every dry-mass class grows at a common
    specific rate) this equals the whole-cell growth rate.  If the FBA solution
    is not balanced -- e.g. lipid demand inflated relative to ions -- this
    number is a mass-weighted average of per-metabolite rates that disagree,
    and ``per_metabolite`` shows the disagreement.

Circularity
-----------
``class_frac`` is a function of doubling time, which is what we are solving
for.  Handled by fixed-point iteration: start from the checkpoint's
``doubling_time`` parameter, build targets, get mu, set tau = ln2/mu, repeat
until tau moves less than ``tol_min``.  It converges in a handful of
iterations because class fractions vary only weakly over 24-100 min (the range
covered by ``dry_mass_composition.tsv``); tau is clipped to that range, as
``Mass._clipTau_d`` does.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wholecell.utils import units  # noqa: E402

FLAT_DIR = REPO_ROOT / "reconstruction" / "ecoli" / "flat"
MASS_FRACTION_DIR = FLAT_DIR / "mass_fractions"
DRY_MASS_COMPOSITION_TSV = FLAT_DIR / "dry_mass_composition.tsv"
METABOLITES_TSV = FLAT_DIR / "metabolites.tsv"
METABOLITE_CONCENTRATIONS_TSV = FLAT_DIR / "metabolite_concentrations.tsv"

# class name -> (within-class fraction file, dry_mass_composition.tsv column)
BIOMASS_CLASSES = {
    "glycogen": ("glycogen_fractions.tsv", "glycogenMassFraction"),
    "murein": ("murein_fractions.tsv", "mureinMassFraction"),
    "lps": ("LPS_fractions.tsv", "lpsMassFraction"),
    "lipid": ("lipid_fractions.tsv", "lipidMassFraction"),
    "inorganicIon": ("ion_fractions.tsv", "inorganicIonMassFraction"),
    "solublePool": ("soluble_fractions.tsv", "solublePoolMassFraction"),
}

WATER_ID = "WATER[c]"
LN2 = float(np.log(2.0))
SEC_PER_HOUR = 3600.0
SEC_PER_MIN = 60.0
CONC_UNITS = units.mmol / units.L


def _read_tsv(path: Path) -> list[dict]:
    """Read one of the flat TSVs, skipping ``#`` comment lines."""
    with open(path, newline="") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t", quotechar='"'))


def load_within_class_fractions() -> dict[str, tuple[str, float]]:
    """metabolite id -> (biomass class, within-class mass fraction)."""
    out: dict[str, tuple[str, float]] = {}
    for cls, (fname, _) in BIOMASS_CLASSES.items():
        for row in _read_tsv(MASS_FRACTION_DIR / fname):
            out[row["metaboliteId"]] = (cls, float(row["massFraction"]))
    return out


def load_met_target_ids() -> set[str]:
    """``Mass._metTargetIds``: metabolome-measurement targets, i.e. NOT biomass."""
    return {
        row["Metabolite"] + "[c]" for row in _read_tsv(METABOLITE_CONCENTRATIONS_TSV)
    }


def load_molecular_weights_tsv() -> dict[str, float]:
    """id (no compartment tag) -> molecular weight in g/mol."""
    return {row["id"]: float(row["mw"]) for row in _read_tsv(METABOLITES_TSV)}


def class_mass_fractions_from_tsv(doubling_time_min: float) -> dict[str, float]:
    """Spline-interpolate the class dry-mass fractions (cross-check / fallback).

    Mirrors ``Mass._getFitParameters`` (``interpolate.splrep`` on doubling time,
    tables reversed) but skips the DNA renormalisation ``Mass.get_mass_fractions``
    applies, so values are the raw table fits.
    """
    from scipy import interpolate

    rows = _read_tsv(DRY_MASS_COMPOSITION_TSV)
    tau = np.array([float(r["doublingTime (units.min)"]) for r in rows])
    tau_clipped = float(np.clip(doubling_time_min, tau.min(), tau.max()))
    out = {}
    for cls, (_, column) in BIOMASS_CLASSES.items():
        y = np.array([float(r[column]) for r in rows])
        spline = interpolate.splrep(tau[::-1], y[::-1])
        out[cls] = float(interpolate.splev(tau_clipped, spline))
    return out


def _biomass_concentrations_fn(metabolism):
    """The checkpoint's own ``getBiomassAsConcentrations`` (cached if available)."""
    fn = getattr(metabolism, "getBiomassAsConcentrations", None)
    if fn is None:
        fn = metabolism.parameters["get_biomass_as_concentrations"]
    return fn


def biomass_target_concentrations(
    metabolism, doubling_time_min: float, include_water: bool = False
) -> pd.Series:
    """Biomass concentration targets (mmol/L) at a given doubling time.

    Uses the model's own ``getBiomassAsConcentrations``, so the biomass vs.
    metabolome-target split is the codebase's, not a reimplementation.
    """
    conc = _biomass_concentrations_fn(metabolism)(units.min * float(doubling_time_min))
    series = pd.Series(
        {k: float(v.asNumber(CONC_UNITS)) for k, v in conc.items()}, dtype=float
    )
    if not include_water and WATER_ID in series.index:
        series = series.drop(WATER_ID)
    return series


def molecular_weights(metabolism, ids) -> pd.Series:
    """Molecular weights (g/mol) for compartment-tagged ids."""
    ids = list(ids)
    getter = metabolism.parameters.get("get_masses")
    if getter is not None:
        try:
            mws = getter(ids)
            return pd.Series(
                np.asarray(mws.asNumber(units.g / units.mol), dtype=float), index=ids
            )
        except Exception:  # pragma: no cover - fall back to the flat file
            pass
    table = load_molecular_weights_tsv()
    return pd.Series([table[i.split("[")[0]] for i in ids], index=ids, dtype=float)


def dry_mass_density(metabolism) -> float:
    """Dry mass per unit cell volume (g/L) = cell density * dry mass fraction."""
    density = metabolism.parameters["cell_density"].asNumber(units.g / units.L)
    return float(density) * float(metabolism.parameters["cell_dry_mass_fraction"])


def _as_series(homeostatic_dmdt, metabolism) -> pd.Series:
    names = [str(m) for m in metabolism.homeostatic_metabolites]
    if isinstance(homeostatic_dmdt, pd.Series):
        return homeostatic_dmdt.astype(float)
    if isinstance(homeostatic_dmdt, dict):
        return pd.Series(homeostatic_dmdt, dtype=float)
    values = np.asarray(homeostatic_dmdt, dtype=float).ravel()
    if values.size != len(names):
        raise ValueError(
            f"dm/dt has {values.size} entries but the model has {len(names)} "
            "homeostatic metabolites; pass a dict/Series if it is a subset."
        )
    return pd.Series(values, index=names)


def _doubling_time_min(mu_per_s: float) -> float:
    """Doubling time (min) for a specific growth rate (1/s); inf if mu <= 0."""
    if not np.isfinite(mu_per_s) or mu_per_s <= 0:
        return float("inf")
    return LN2 / mu_per_s / SEC_PER_MIN


def _growth_rate_core(
    homeostatic_dmdt,
    metabolism,
    doubling_time_guess_min: float | None = None,
    fixed_doubling_time_min: float | None = None,
    dmdt_scale: float = 1.0,
    outlier_fold: float = 10.0,
    max_iter: int = 50,
    tol_min: float = 1e-6,
) -> dict:
    """Specific growth rate implied by a homeostatic dm/dt vector.

    Args:
        homeostatic_dmdt: dm/dt in mmol/L/s, either an array aligned with
            ``metabolism.homeostatic_metabolites`` or a dict/Series keyed by
            metabolite id.  It must be on a *self-consistent* concentration
            basis: counts converted with the ``counts_to_molar`` of the same
            timestep.  ``nfm.build`` multiplies time-mean counts by the
            *final* timestep's ``counts_to_molar``, which on the 2026-07-30
            checkpoint makes concentrations 7.2% too small -- see ``dmdt_scale``.
        metabolism: the loaded ``MetabolismReduxClassic`` step.
        doubling_time_guess_min: fixed-point seed; defaults to the checkpoint's
            ``doubling_time`` parameter.
        fixed_doubling_time_min: skip the fixed point and evaluate the class
            mass fractions at this doubling time instead.
        dmdt_scale: multiplies dm/dt, to correct a known volume-basis mismatch
            (e.g. ``V(counts_to_molar) / V_mean``).
        outlier_fold: a metabolite whose implied rate is more than this factor
            away from the median (either direction, or negative) is reported in
            ``warnings``.
        max_iter, tol_min: fixed-point iteration controls.

    Returns:
        dict with (all growth rates are dry-mass-specific)

        ``mu_represented_per_h`` / ``doubling_time_represented_min``
            represented biomass classes only, divided by TOTAL dry mass
            (lower bound; excludes protein/RNA/DNA).
        ``mu_whole_cell_per_h`` / ``doubling_time_whole_cell_min``
            scaled up by ``represented_mass_fraction``; equals whole-cell
            growth rate ONLY under balanced growth.
        ``represented_mass_fraction``
            fraction of dry mass covered by the biomass metabolites present in
            the dm/dt vector, at the converged doubling time.
        ``doubling_time_at_table_bound``
            True if the fixed point ran into the 24-100 min range covered by
            ``dry_mass_composition.tsv``.  When it does, the class fractions
            (and therefore ``represented_mass_fraction``, ``mu_whole_cell_*``
            and every per-metabolite rate) are evaluated at the clip, so treat
            them as "at least this far off target" rather than as calibrated
            numbers.
        ``spread``
            dispersion of the per-metabolite implied rates.  ``max_fold_vs_median``
            / ``min_fold_vs_median`` are the headline numbers because the
            failure mode is a handful of demands inflated by a large factor
            while everything else agrees -- a 400x lipid demand shows up as
            ``max_fold_vs_median = 400``, where a CV would just read "large".
            ``iqr_over_median`` measures whether the bulk agrees (healthy
            checkpoint: ~1e-3), and ``cv`` is kept for completeness.
        ``warnings``
            list of dicts (never an exception).  Each has ``code``, ``message``
            and, for per-metabolite entries, ``metabolite``,
            ``implied_mu_per_h``, ``implied_doubling_time_min``,
            ``fold_vs_median`` and ``mass_fraction_of_dry_mass``.
        ``per_metabolite``  per-metabolite diagnostics DataFrame.
        ``per_class``       the same aggregated by biomass class.
        ``converged`` / ``iterations`` / ``tau_history``.

    Both growth rates are mass-weighted: ``mu_whole_cell`` is exactly the
    mass-fraction-weighted mean of the per-metabolite implied rates, and
    ``mu_represented`` is that same weighted mean times
    ``represented_mass_fraction``.  They are peers -- which one is meaningful
    depends on whether you are willing to assume balanced growth.
    """
    dmdt = _as_series(homeostatic_dmdt, metabolism) * float(dmdt_scale)
    if doubling_time_guess_min is None:
        doubling_time_guess_min = float(
            metabolism.parameters["doubling_time"].asNumber(units.min)
        )

    rows = _read_tsv(DRY_MASS_COMPOSITION_TSV)
    tau_table = np.array([float(r["doublingTime (units.min)"]) for r in rows])
    tau_lo, tau_hi = float(tau_table.min()), float(tau_table.max())

    within_class = load_within_class_fractions()
    rho_dry = dry_mass_density(metabolism)  # g/L

    if fixed_doubling_time_min is not None:
        tau = float(np.clip(fixed_doubling_time_min, tau_lo, tau_hi))
        max_iter = 1
    else:
        tau = float(np.clip(doubling_time_guess_min, tau_lo, tau_hi))
    tau_history = [tau]
    converged = fixed_doubling_time_min is not None
    iterations = 0
    targets = mws = None
    for iterations in range(1, max_iter + 1):
        targets = biomass_target_concentrations(metabolism, tau)
        targets = targets[targets.index.isin(dmdt.index)]
        if targets.empty:
            raise ValueError("no biomass metabolites found in the dm/dt vector")
        if mws is None:
            mws = molecular_weights(metabolism, targets.index)
        # mmol/L * g/mol = 1e-3 g/L
        mass_rate = float((dmdt[targets.index] * mws).sum()) * 1e-3  # g/L/s
        represented = float((targets * mws).sum()) * 1e-3 / rho_dry
        mu_represented = mass_rate / rho_dry  # 1/s, per TOTAL dry mass
        mu_whole = mu_represented / represented  # 1/s, balanced-growth scale-up
        tau_new = _doubling_time_min(mu_whole)
        if not np.isfinite(tau_new):
            # Non-growing / shrinking solution: the class fractions cannot be
            # evaluated at an infinite doubling time, so freeze tau at the
            # slowest tabulated value and stop.
            tau_new = tau_hi
        tau_new = float(np.clip(tau_new, tau_lo, tau_hi))
        tau_history.append(tau_new)
        if fixed_doubling_time_min is not None:
            break
        if abs(tau_new - tau) < tol_min:
            tau = tau_new
            converged = True
            break
        tau = tau_new

    mass_flux = dmdt[targets.index] * mws * 1e-3  # g/L/s
    mu_i = dmdt[targets.index] / targets  # 1/s, per-metabolite implied rate
    classes = pd.Series(
        {i: within_class.get(i, ("unassigned", np.nan))[0] for i in targets.index}
    )
    per_metabolite = pd.DataFrame(
        {
            "class": classes,
            "dmdt_mmol_per_L_per_s": dmdt[targets.index],
            "target_conc_mmol_per_L": targets,
            "mw_g_per_mol": mws,
            "mass_flux_g_per_L_per_s": mass_flux,
            "mass_fraction_of_dry_mass": targets * mws * 1e-3 / rho_dry,
            "implied_mu_per_h": mu_i * SEC_PER_HOUR,
            "implied_doubling_time_min": [_doubling_time_min(v) for v in mu_i],
        }
    ).sort_values("implied_mu_per_h")
    per_metabolite["fold_vs_median"] = (
        per_metabolite["implied_mu_per_h"] / per_metabolite["implied_mu_per_h"].median()
    )
    per_class = per_metabolite.groupby("class").agg(
        n=("implied_mu_per_h", "size"),
        mass_fraction_of_dry_mass=("mass_fraction_of_dry_mass", "sum"),
        mass_flux_g_per_L_per_s=("mass_flux_g_per_L_per_s", "sum"),
        median_mu_per_h=("implied_mu_per_h", "median"),
    )
    per_class["mu_per_h"] = (
        per_class["mass_flux_g_per_L_per_s"]
        / (per_class["mass_fraction_of_dry_mass"] * rho_dry)
        * SEC_PER_HOUR
    )

    mu_h = per_metabolite["implied_mu_per_h"]
    median_h = float(mu_h.median())
    q1, q3 = (float(x) for x in np.percentile(mu_h.values, [25, 75]))
    mean_h = float(mu_h.mean())
    spread = {
        "min_per_h": float(mu_h.min()),
        "max_per_h": float(mu_h.max()),
        "median_per_h": median_h,
        "q1_per_h": q1,
        "q3_per_h": q3,
        "iqr_per_h": q3 - q1,
        "iqr_over_median": (q3 - q1) / median_h if median_h else float("inf"),
        "cv": float(mu_h.std(ddof=0)) / abs(mean_h) if mean_h else float("inf"),
        "max_fold_vs_median": float(per_metabolite["fold_vs_median"].max()),
        "min_fold_vs_median": float(per_metabolite["fold_vs_median"].min()),
        "n_negative": int((mu_h < 0).sum()),
    }

    warnings: list[dict] = []
    if not converged:
        warnings.append(
            {
                "code": "not_converged",
                "message": f"fixed point did not converge in {iterations} iterations",
            }
        )
    if abs(tau - tau_lo) < 1e-9 or abs(tau - tau_hi) < 1e-9:
        warnings.append(
            {
                "code": "doubling_time_at_table_bound",
                "message": (
                    f"doubling time clipped to {tau:.1f} min, the edge of "
                    "dry_mass_composition.tsv; class fractions and all "
                    "per-metabolite rates are evaluated there"
                ),
            }
        )
    if mu_whole <= 0:
        warnings.append(
            {
                "code": "non_growing",
                "message": "represented biomass mass flux is zero or negative",
            }
        )
    for name, row in per_metabolite.iterrows():
        fold = row["fold_vs_median"]
        if np.isfinite(fold) and 1.0 / outlier_fold <= fold <= outlier_fold:
            continue
        warnings.append(
            {
                "code": "outlier_metabolite",
                "message": (
                    f"{name} implies mu = {row['implied_mu_per_h']:.4g} /h "
                    f"(doubling time {row['implied_doubling_time_min']:.4g} min), "
                    f"{fold:.4g}x the median of the other biomass demands"
                ),
                "metabolite": name,
                "class": row["class"],
                "implied_mu_per_h": float(row["implied_mu_per_h"]),
                "implied_doubling_time_min": float(row["implied_doubling_time_min"]),
                "fold_vs_median": float(fold),
                "mass_fraction_of_dry_mass": float(row["mass_fraction_of_dry_mass"]),
            }
        )

    return {
        "mu_represented_per_h": mu_represented * SEC_PER_HOUR,
        "mu_represented_per_s": mu_represented,
        "doubling_time_represented_min": _doubling_time_min(mu_represented),
        "mu_whole_cell_per_h": mu_whole * SEC_PER_HOUR,
        "mu_whole_cell_per_s": mu_whole,
        "doubling_time_whole_cell_min": _doubling_time_min(mu_whole),
        "represented_mass_fraction": represented,
        "mu_median_metabolite_per_h": float(np.median(mu_i)) * SEC_PER_HOUR,
        "doubling_time_median_metabolite_min": _doubling_time_min(
            float(np.median(mu_i))
        ),
        "n_biomass_metabolites": int(targets.size),
        "dry_mass_density_g_per_L": rho_dry,
        "doubling_time_used_min": tau,
        "doubling_time_at_table_bound": bool(
            abs(tau - tau_lo) < 1e-9 or abs(tau - tau_hi) < 1e-9
        ),
        "converged": converged,
        "iterations": iterations,
        "tau_history": tau_history,
        "spread": spread,
        "warnings": warnings,
        "per_metabolite": per_metabolite,
        "per_class": per_class,
        "ok": True,
    }


_EMPTY_COLUMNS = [
    "class",
    "dmdt_mmol_per_L_per_s",
    "target_conc_mmol_per_L",
    "mw_g_per_mol",
    "mass_flux_g_per_L_per_s",
    "mass_fraction_of_dry_mass",
    "implied_mu_per_h",
    "implied_doubling_time_min",
    "fold_vs_median",
]


def growth_rate_from_dmdt(*args, **kwargs) -> dict:
    """``_growth_rate_core`` that never raises (batch-sweep safe).

    On failure every growth rate is NaN, ``ok`` is False and ``warnings``
    carries a ``computation_failed`` entry with the exception text.
    """
    try:
        return _growth_rate_core(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, see docstring
        nan = float("nan")
        return {
            "mu_represented_per_h": nan,
            "mu_represented_per_s": nan,
            "doubling_time_represented_min": nan,
            "mu_whole_cell_per_h": nan,
            "mu_whole_cell_per_s": nan,
            "doubling_time_whole_cell_min": nan,
            "represented_mass_fraction": nan,
            "mu_median_metabolite_per_h": nan,
            "doubling_time_median_metabolite_min": nan,
            "n_biomass_metabolites": 0,
            "dry_mass_density_g_per_L": nan,
            "doubling_time_used_min": nan,
            "doubling_time_at_table_bound": False,
            "converged": False,
            "iterations": 0,
            "tau_history": [],
            "spread": {},
            "warnings": [
                {
                    "code": "computation_failed",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            ],
            "per_metabolite": pd.DataFrame(columns=_EMPTY_COLUMNS),
            "per_class": pd.DataFrame(),
            "ok": False,
        }


def growth_rate_from_pool_turnover(homeostatic_dmdt, pool_concentrations) -> dict:
    """Alternative estimator: dm/dt divided by the current pool concentration.

    Under balanced growth every homeostatic pool is diluted at the growth rate,
    so ``dmdt_i / conc_i`` should be the same number for every metabolite.
    Both arguments must be in matching units (mmol/L/s and mmol/L).
    """
    dmdt = np.asarray(homeostatic_dmdt, dtype=float)
    conc = np.asarray(pool_concentrations, dtype=float)
    ratio = np.divide(dmdt, conc, out=np.full_like(dmdt, np.nan), where=conc > 0)
    median = float(np.nanmedian(ratio))
    return {
        "mu_median_per_s": median,
        "mu_median_per_h": median * SEC_PER_HOUR,
        "doubling_time_min": _doubling_time_min(median),
        "ratios_per_s": ratio,
        "frac_within_1pct_of_median": float(
            np.nanmean(np.abs(ratio / median - 1.0) < 0.01)
        ),
    }


def summarize(label: str, result: dict, n_outliers: int = 4) -> str:
    """One-block human-readable summary of a ``growth_rate_from_dmdt`` result."""
    lines = [
        f"--- {label}",
        "    represented-classes-only  mu = "
        f"{result['mu_represented_per_h']:.4f} /h  "
        f"(tau = {result['doubling_time_represented_min']:.1f} min)",
        "    whole-cell (balanced)     mu = "
        f"{result['mu_whole_cell_per_h']:.4f} /h  "
        f"(tau = {result['doubling_time_whole_cell_min']:.1f} min)",
        f"    represented mass fraction = {result['represented_mass_fraction']:.4f}"
        f"   n_biomass = {result['n_biomass_metabolites']}"
        f"   converged = {result['converged']} in {result['iterations']} iter"
        f" (tau_used = {result['doubling_time_used_min']:.2f} min)",
        "    median per-metabolite     mu = "
        f"{result['mu_median_metabolite_per_h']:.4f} /h  "
        f"(tau = {result['doubling_time_median_metabolite_min']:.1f} min)",
    ]
    spread = result.get("spread") or {}
    if spread:
        lines.append(
            "    per-metabolite spread: "
            f"min {spread['min_per_h']:.4g} /h, max {spread['max_per_h']:.4g} /h, "
            f"IQR/median {spread['iqr_over_median']:.3g}, CV {spread['cv']:.3g}, "
            f"fold vs median {spread['min_fold_vs_median']:.3g}..."
            f"{spread['max_fold_vs_median']:.3g}, "
            f"{spread['n_negative']} negative"
        )
    for warning in result.get("warnings", []):
        lines.append(f"    WARNING [{warning['code']}] {warning['message']}")
    pm = result["per_metabolite"]
    if pm.empty:
        return "\n".join(lines)
    hi = pm.nlargest(n_outliers, "implied_mu_per_h")
    lo = pm.nsmallest(n_outliers, "implied_mu_per_h")
    for tag, frame in (("highest", hi), ("lowest", lo)):
        for name, row in frame.iterrows():
            lines.append(
                f"      {tag:7s} {name:28s} {row['class']:13s} "
                f"mu={row['implied_mu_per_h']:12.4f}/h  "
                f"x{row['fold_vs_median']:9.2f} vs median"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    import importlib.util

    NB_DIR = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "pheno_run", NB_DIR / "202607_run_phenotypic_arrays.py"
    )
    pheno = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pheno)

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
    sys.path.insert(0, "/Users/heenasaqib/.claude/jobs/aaf5e48e/tmp")
    import nfm  # noqa: E402  (scratch LP builder, deliberately not in the repo)

    fba, bulk, metabolism, output = pheno.load_sim(SIM + "/")
    conds = pheno.build_conditions(str(NB_DIR.parent / "compound_mapping.csv"))
    homs = [str(m) for m in metabolism.homeostatic_metabolites]
    mass = output["listeners"]["mass"]
    volume = np.asarray(mass["volume"])
    igr = np.asarray(mass["instantaneous_growth_rate"])
    c2m_series = np.asarray(output["listeners"]["enzyme_kinetics"]["counts_to_molar"])

    # nfm.build() pairs time-mean counts with the FINAL timestep's
    # counts_to_molar; undo that volume-basis mismatch.
    n_avogadro = metabolism.parameters["avogadro"].asNumber(1 / units.mol)
    volume_of_c2m = 1e15 / (n_avogadro * metabolism.counts_to_molar.asNumber() * 1e-3)
    NFM_SCALE = volume_of_c2m / volume.mean()

    print("=" * 78)
    print("growth rate from a standalone-FBA homeostatic dm/dt vector")
    print("=" * 78)
    print(
        f"checkpoint doubling_time parameter: "
        f"{metabolism.parameters['doubling_time'].asNumber(units.min):.1f} min\n"
        f"counts_to_molar implies V = {volume_of_c2m:.4f} fL; listener mean V = "
        f"{volume.mean():.4f} fL  ->  nfm.build dm/dt scale = {NFM_SCALE:.5f}\n"
    )

    cases = {
        "glucose / basal": {"Add": set(), "Remove": set()},
        "PM1 A7 (L-aspartate)": conds["PM1_A7"],
        "PM1 C3 (malate, Add={MAL[e]})": {
            "Add": {"MAL[e]"},
            "Remove": conds["PM1_C3"]["Remove"],
        },
        "PM1 A1 (carbon negative control)": conds["PM1_A1"],
    }
    for label, cond in cases.items():
        model, targ, conc, kin, maint = nfm.build(
            metabolism, fba, add=cond["Add"], remove=cond["Remove"]
        )[:5]
        sol = nfm.solve(model, targ, conc, kin, maint, W397)
        if sol["status"] != "optimal":
            print(f"--- {label}: LP status {sol['status']}")
            continue
        dmdt = np.asarray(sol["dm"])[model.homeostatic_idx]
        result = growth_rate_from_dmdt(dmdt, metabolism, dmdt_scale=NFM_SCALE)
        print(summarize(label, result))
        print()

    print("=" * 78)
    print("validation against the simulation's own growth rate")
    print("mass_listener.py:348  growth / time_step / dry_mass")
    print("=" * 78)
    target_counts = pd.DataFrame(fba["target_homeostatic_dmdt"], columns=homs).values
    pool_counts = pd.DataFrame(
        fba["homeostatic_metabolite_counts"], columns=homs
    ).values
    n_steps = len(igr)
    mu_construction = np.full(n_steps, np.nan)
    mu_pool = np.full(n_steps, np.nan)
    for i in range(1, n_steps):  # t=0 has no counts_to_molar yet
        dmdt_i = target_counts[i] * c2m_series[i]
        pool_i = pool_counts[i] * c2m_series[i]
        mu_construction[i] = growth_rate_from_dmdt(dmdt_i, metabolism)[
            "mu_whole_cell_per_h"
        ]
        mu_pool[i] = growth_rate_from_pool_turnover(dmdt_i, pool_i)["mu_median_per_h"]
    mu_listener = igr * SEC_PER_HOUR
    keep = slice(50, n_steps)  # drop the startup transient
    for name, series in (
        ("mass-fraction inversion (this module)", mu_construction),
        ("pool turnover dm/dt / conc", mu_pool),
    ):
        mean = float(np.nanmean(series[keep]))
        ref = float(np.nanmean(mu_listener[keep]))
        print(
            f"  {name:40s} mu = {mean:.5f} /h  (tau = {LN2 / mean * 60:.2f} min)"
            f"   {100 * (mean / ref - 1):+.2f}% vs listener"
        )
    ref = float(np.nanmean(mu_listener[keep]))
    print(
        f"  {'mass listener (reference)':40s} mu = {ref:.5f} /h  "
        f"(tau = {LN2 / ref * 60:.2f} min)"
    )

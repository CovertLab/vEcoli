"""Unit tests for RNA/protein-ratio-dependent biomass mass fractions."""

import numpy as np
from scipy import interpolate

from reconstruction.ecoli.dataclasses.growth_rate_dependent_parameters import Mass

PARAM_NAMES = [
    "_lipidMassFractionParams",
    "_lpsMassFractionParams",
    "_mureinMassFractionParams",
    "_glycogenMassFractionParams",
    "_solublePoolMassFractionParams",
    "_inorganicIonMassFractionParams",
]


def make_mass():
    """Mass with splines fit on five conditions spanning RNA/protein 0.20-0.47,
    shaped like the real fits (curving up at the high end)."""
    mass = object.__new__(Mass)
    ratio = np.array([0.20, 0.27, 0.33, 0.40, 0.47])
    fraction = np.array([0.020, 0.030, 0.032, 0.029, 0.035])
    for name in PARAM_NAMES:
        setattr(mass, name, (None, interpolate.splrep(ratio, fraction)))
    return mass, ratio, fraction


def test_mass_fractions_unchanged_inside_fitted_range():
    mass, ratio, fraction = make_mass()
    for r, f in zip(ratio, fraction):
        out = mass.get_mass_fractions_from_rna_protein_ratio(r)
        assert set(out) == {
            "lipid",
            "lps",
            "murein",
            "glycogen",
            "solublePool",
            "inorganicIon",
        }
        for v in out.values():
            assert np.isclose(v, f)


def test_mass_fractions_held_at_boundary_outside_fitted_range():
    # Cubic extrapolation would go negative below the range (RNAP knockouts)
    # and blow up above it (cells that stop translating).
    mass, ratio, fraction = make_mass()
    low = mass.get_mass_fractions_from_rna_protein_ratio(0.05)
    high = mass.get_mass_fractions_from_rna_protein_ratio(1.5)
    for v in low.values():
        assert np.isclose(v, fraction[0])
    for v in high.values():
        assert np.isclose(v, fraction[-1])

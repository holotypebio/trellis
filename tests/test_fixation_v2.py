"""Pins the v2 fixation convention: the continuous haploid neutral branch.

Complements ``test_fixation_conventions.py`` (which pins the v1 diploid branch). v2 generation runs
opt into ``fixation_probability_haploid`` via a parameter; these assertions guard the law it uses and
the convention block that records it.
"""

from math import isclose

from trellis.sswm import (
    FIXATION_CONVENTION_V2,
    fixation_probability_haploid,
)


def test_haploid_zero_branch_is_one_over_ne():
    for Ne in (5.0, 10.0, 20.0, 50.0):
        assert fixation_probability_haploid(0.0, Ne) == 1.0 / Ne


def test_haploid_is_continuous_at_zero():
    for Ne in (5.0, 10.0, 20.0, 50.0):
        at_zero = fixation_probability_haploid(0.0, Ne)
        for s in (1e-9, -1e-9):
            assert isclose(fixation_probability_haploid(s, Ne), at_zero, rel_tol=1e-6)


def test_fixation_convention_v2_values():
    assert FIXATION_CONVENTION_V2 == {
        "name": "trellis-v2",
        "zero_dg_weight": 1.0,
        "ne_star_offset": 1.0,
    }


def test_fixation_convention_v2_is_ne_independent():
    """The v2 block carries no ``ne`` -- ne lives once at the ligand level in parameters.json."""
    assert "ne" not in FIXATION_CONVENTION_V2

"""Pins the two conventions in ``fixation_probability``.

**This file is a deliberate pin, not an assertion of correctness.** The behavior it locks down is
inconsistent (a diploid neutral branch bolted onto a haploid general branch), and its job is to FAIL
if someone later "fixes" that inconsistency -- which would silently break parity with the 34.75B
bases of v1 data that depend on the current behavior. If you are here because this test
failed, read ``notes/2026-07-25-fixation-conventions.md`` before changing anything.
"""

from math import exp, inf, isclose

import pytest

from trellis.sswm import fixation_probability, fixation_probability_haploid


# --- convention 1: the neutral branch is diploid, the general branch is haploid ---------------

def test_zero_branch_is_diploid():
    """s == 0.0 returns 1/(2 Ne) exactly."""
    assert fixation_probability(0.0, 50.0) == 0.01
    assert fixation_probability(0.0, 5.0) == 0.1


def test_general_branch_neutral_limit_is_haploid():
    """The limit approaching zero is 1/Ne -- twice the value AT zero."""
    for Ne in (5.0, 10.0, 20.0, 50.0):
        for s in (1e-9, -1e-9):
            assert isclose(fixation_probability(s, Ne), 1.0 / Ne, rel_tol=1e-6)


def test_the_discontinuity_is_a_factor_of_two():
    """The gap an exactly-neutral (synonymous) candidate falls into: half the weight of a
    vanishingly-beneficial one. Consumers reproduce this as a mutational weight of 0.5."""
    for Ne in (5.0, 10.0, 20.0, 50.0):
        at_zero = fixation_probability(0.0, Ne)
        near_zero = fixation_probability(1e-9, Ne)
        assert isclose(near_zero / at_zero, 2.0, rel_tol=1e-6)


# --- convention 2: the inverse temperature is 2(Ne - 1) ----------------------------------------

def test_detailed_balance_ratio_is_two_ne_minus_one():
    """P(s)/P(-s) == exp(2 (Ne - 1) s), NOT exp(2 Ne s). This fixes Ne* = Ne - 1 for any consumer
    converting fitness to equilibrium log-odds."""
    for Ne in (5.0, 10.0, 20.0, 50.0):
        for s in (0.002, 0.02, 0.2):
            r = fixation_probability(s, Ne) / fixation_probability(-s, Ne)
            assert isclose(r, exp(2 * (Ne - 1) * s), rel_tol=1e-12)
            assert not isclose(r, exp(2 * Ne * s), rel_tol=1e-6)   # the naive reading is wrong


# --- edges, recorded so a change in them is also caught ----------------------------------------

def test_lethal_and_saturation_branches():
    assert fixation_probability(-inf, 50.0) == 0.0
    assert fixation_probability(-100.0, 50.0) == 0.0              # x < -500
    assert isclose(fixation_probability(100.0, 50.0), 1.0 - exp(-200.0))  # x > 500


def test_numerical_underflow_bands():
    """Recorded, not endorsed. Real folded Delta g never lands in either band (see the note)."""
    assert fixation_probability(1e-17, 50.0) == 0.0               # numerator underflows -> silent 0
    with pytest.raises(ZeroDivisionError):                        # denominator underflows -> raises
        fixation_probability(1e-17, 2.0)


# --- the corrected variant, kept unused --------------------------------------------------------

def test_haploid_variant_is_continuous_at_zero():
    """fixation_probability_haploid's neutral branch agrees with its own general branch."""
    for Ne in (5.0, 10.0, 20.0, 50.0):
        at_zero = fixation_probability_haploid(0.0, Ne)
        assert at_zero == 1.0 / Ne
        for s in (1e-9, -1e-9):
            assert isclose(fixation_probability_haploid(s, Ne), at_zero, rel_tol=1e-6)


def test_haploid_variant_differs_from_live_only_at_zero():
    """The two functions are identical everywhere except s == 0.0, where they differ by 2x."""
    for Ne in (5.0, 50.0):
        for s in (-inf, -1.0, -0.02, -1e-9, 1e-9, 0.02, 1.0, 100.0):
            assert fixation_probability(s, Ne) == fixation_probability_haploid(s, Ne)
        assert fixation_probability(0.0, Ne) * 2.0 == fixation_probability_haploid(0.0, Ne)

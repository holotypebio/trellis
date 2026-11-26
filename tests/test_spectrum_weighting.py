"""Spectrum-weighted SSWM proposal and oracle==sampler consistency (spec §7, §12).

Uses the same short-chain / no-db setup as ``test_sswm.py`` so folding stays cheap.
"""

import numpy as np
import pytest

from trellis.cache import FitnessCache
from trellis.energy import load_mj_matrix
from trellis.fitness import compute_fitness_aa
from trellis.genetic_code import single_nt_mutations, translate
from trellis.ligand import create_ligand
from trellis.parameters import MUT_TYPES
from trellis.sswm import (
    compute_sswm_probabilities,
    fixation_probability,
    fixation_probability_haploid,
    pfix_for_target,
)

_DNA_6 = "GCTTGTGATGAATTTGGT"  # ACDEFG
_NE = 50.0
_T = 1.0


def _setup():
    mj = load_mj_matrix()
    lig = create_ligand("FW", anchor=(0, -1))
    cache = FitnessCache()
    ref_aa = translate(_DNA_6)
    cache.put(ref_aa, compute_fitness_aa(ref_aa, lig, mj, _T))
    cf = cache.get(ref_aa).fitness
    return mj, lig, cache, cf


def _uniform_q():
    return {t: 1.0 for t in MUT_TYPES}


def _s_values(cache, cf):
    """selection coefficient per single-nt neighbor, in single_nt_mutations order."""
    return [cache.get(translate(m)).fitness - cf for m, _, _, _ in single_nt_mutations(_DNA_6)]


# --- v1 reproduction ----------------------------------------------------------------------------

def test_v1_reproduction_default_args():
    mj, lig, cache, cf = _setup()
    _, probs = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache)

    mutant_dnas = [m for m, _, _, _ in single_nt_mutations(_DNA_6)]
    w = np.array([fixation_probability(cache.get(translate(m)).fitness - cf, _NE)
                  for m in mutant_dnas])
    w = w / w.sum() if w.sum() > 0 else w
    assert np.array_equal(probs, w)  # bit-for-bit


# --- spectrum weighting -------------------------------------------------------------------------

def test_weights_proportional_to_q_times_pfix():
    mj, lig, cache, cf = _setup()
    q = _uniform_q()
    q.update({"CT": 2.31, "GA": 2.28, "AG": 2.03, "AC": 0.51})
    _, probs = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache,
                                          mutation_spectrum=q)

    expected = np.array([
        q[ref + alt] * fixation_probability(cache.get(translate(m)).fitness - cf, _NE)
        for m, _, ref, alt in single_nt_mutations(_DNA_6)
    ])
    expected = expected / expected.sum()
    assert np.allclose(probs, expected, atol=0, rtol=1e-12)


def test_global_scale_invariance():
    mj, lig, cache, cf = _setup()
    q = draw_like()
    _, p1 = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache, mutation_spectrum=q)
    q_scaled = {t: 7.5 * v for t, v in q.items()}
    _, p2 = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache,
                                       mutation_spectrum=q_scaled)
    assert np.allclose(p1, p2, atol=0, rtol=1e-12)


def draw_like():
    # a non-uniform but valid spectrum, geomean ~1
    q = {t: 1.0 for t in MUT_TYPES}
    q.update({"CT": 2.31, "GA": 2.28, "AG": 2.03, "TC": 1.98,
              "AC": 0.51, "CG": 0.44, "GT": 0.58, "TA": 0.46})
    return q


def test_same_base_change_shares_q():
    """A synonymous and a nonsynonymous candidate of the same base-change type get the same q
    factor: scaling one type's rate scales every candidate of that type identically (syn or not),
    so their post-normalization new/old ratio is equal."""
    mj, lig, cache, cf = _setup()
    ref_aa = translate(_DNA_6)

    # group neighbor indices by base-change type, tracking syn vs nonsyn
    by_type = {}
    for i, (m, _, ref, alt) in enumerate(single_nt_mutations(_DNA_6)):
        syn = translate(m) == ref_aa
        by_type.setdefault(ref + alt, {"syn": [], "non": []})
        by_type[ref + alt]["syn" if syn else "non"].append(i)

    shared = next((t for t, g in by_type.items() if g["syn"] and g["non"]), None)
    if shared is None:
        pytest.skip("no base-change type has both a syn and a nonsyn neighbor for this reference")

    _, base = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache)
    q = _uniform_q()
    q[shared] = 3.0
    _, scaled = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache, mutation_spectrum=q)

    i_syn, i_non = by_type[shared]["syn"][0], by_type[shared]["non"][0]
    # ratios are only meaningful where base weight is nonzero
    if base[i_syn] > 0 and base[i_non] > 0:
        r_syn = scaled[i_syn] / base[i_syn]
        r_non = scaled[i_non] / base[i_non]
        assert r_syn == pytest.approx(r_non, rel=1e-12)


# --- haploid fixation-law passthrough -----------------------------------------------------------

def test_haploid_fixation_fn_passthrough():
    """Swapping in fixation_probability_haploid changes ONLY the s==0 (synonymous) contribution."""
    mj, lig, cache, cf = _setup()
    q = _uniform_q()

    # These calls fold + cache every neighbor (folding is independent of the fixation law).
    _, p_dip = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache,
                                          mutation_spectrum=q, fixation_fn=fixation_probability)
    _, p_hap = compute_sswm_probabilities(_DNA_6, cf, lig, mj, _NE, _T, cache,
                                          mutation_spectrum=q, fixation_fn=fixation_probability_haploid)

    ss = _s_values(cache, cf)  # cache now populated
    w_dip = np.array([fixation_probability(s, _NE) for s in ss])
    w_hap = np.array([fixation_probability_haploid(s, _NE) for s in ss])

    for s, a, b in zip(ss, w_dip, w_hap):
        if s == 0.0:
            assert b == pytest.approx(2.0 * a)  # 1/Ne vs 1/(2Ne)
        else:
            assert a == b

    assert any(s == 0.0 for s in ss), "reference should have >=1 synonymous neighbor"
    assert np.array_equal(p_dip, w_dip / w_dip.sum())
    assert np.array_equal(p_hap, w_hap / w_hap.sum())
    assert not np.array_equal(p_dip, p_hap)  # the two laws give different distributions


# --- oracle == sampler --------------------------------------------------------------------------

def test_oracle_equals_sampler():
    mj, lig, _, _ = _setup()
    q = draw_like()

    ref_aa = translate(_DNA_6)
    cache_a = FitnessCache()
    cache_a.put(ref_aa, compute_fitness_aa(ref_aa, lig, mj, _T))
    cf = cache_a.get(ref_aa).fitness
    mutant_dnas, probs = compute_sswm_probabilities(
        _DNA_6, cf, lig, mj, _NE, _T, cache_a, mutation_spectrum=q,
        fixation_fn=fixation_probability_haploid)

    target = mutant_dnas[len(mutant_dnas) // 2]
    p_target = float(probs[mutant_dnas.index(target)])

    cache_b = FitnessCache()
    p_oracle = pfix_for_target(_DNA_6, target, lig, mj, _NE, _T, cache_b,
                               mutation_spectrum=q, fixation_fn=fixation_probability_haploid)
    assert p_oracle == pytest.approx(p_target, rel=1e-12)

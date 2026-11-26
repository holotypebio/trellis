"""SSWM (strong-selection weak-mutation) trajectory generation."""

from dataclasses import dataclass, field
from math import exp, inf

import numpy as np

from trellis.cache import FitnessCache
from trellis.fitness import FitnessResult, compute_fitness_aa, compute_fitness_batch
from trellis.fold_enum import ConformationDatabase
from trellis.genetic_code import (
    CODON_TABLE,
    classify_mutation,
    mutant_aa_sequences,
    single_nt_mutations,
    translate,
)
from trellis.ligand import Ligand

SENSE_CODONS = [c for c, aa in CODON_TABLE.items() if aa != "*"]


@dataclass
class Trajectory:
    """An SSWM evolutionary trajectory through DNA sequence space."""

    dna_sequences: list[str]
    aa_sequences: list[str]
    fitness_values: list[float]
    mutation_types: list[str]
    metadata: dict = field(default_factory=dict)


def fixation_probability(s: float, Ne: float) -> float:
    """Kimura (1962) fixation probability for selection coefficient *s*: the **v1** law.

    Every trellis-v1 dataset was generated with this function; trellis-v2 (``trellis-trajectories-v2``)
    was generated with ``fixation_probability_haploid`` instead (below). This function carries **two
    conventions that every consumer of v1 data must absorb**. Neither is being changed: the v1 corpus
    (34.75B bases) depends on the exact behavior here, and both are fully absorbable downstream. See
    ``notes/2026-07-25-fixation-conventions.md`` for the decision record, and
    ``tests/test_fixation_conventions.py`` for the pin that keeps them from drifting.

    **1. The neutral branch is discontinuous with the general branch.** The general branch
    ``(1 - e^{-2s}) / (1 - e^{-2 Ne s})`` is *haploid* Kimura for a new mutant at initial frequency
    ``1/Ne``; its neutral limit is ``1/Ne``, satisfying the identity that a neutral allele fixes
    with probability equal to its starting frequency. The ``s == 0.0`` branch instead returns
    ``1/(2 Ne)``, which is the *diploid* neutral result. So an exactly-neutral candidate gets HALF
    the weight of a vanishingly-beneficial one::

        fixation_probability(-1e-9, 50) == 0.0199999...   # haploid limit, 1/Ne
        fixation_probability( 0.0,  50) == 0.01           # diploid,       1/(2 Ne)
        fixation_probability(+1e-9, 50) == 0.0200000...   # haploid limit, 1/Ne

    Consequence: neutral dN/dS on trellis-v1 data is **2, not 1**, and consumers must reproduce the
    factor on the mutational-opportunity side (a ``zero_dg_weight`` of 0.5), never inside the fixation
    law. (On v2 data neutral dN/dS is 1; see ``fixation_probability_haploid``.)

    **2. The inverse temperature is 2(Ne - 1), not 2 Ne.** The general branch's detailed-balance
    ratio is ``P(s)/P(-s) = e^{2 (Ne - 1) s}`` -- verified to 1e-12 in the pinning test -- so the
    stationary distribution of the fixation chain is ``pi ~ e^{2 (Ne - 1) f}``. The ``-1`` is exact,
    matching the Moran stationary odds ``(1 + s)^{N-1}``; it is a genuine finite-population effect
    and **not** a bug. Evaluation code that converts fitness to equilibrium log-odds must use
    ``Ne* = Ne - 1`` (2% at Ne=50, but 20% at Ne=5).

    Numerical edges, for the record: the numerator underflows for ``|s| <~ 1.1e-16`` and the
    function then silently returns ``0.0`` instead of the neutral value; the denominator underflows
    for ``|2 Ne s| <~ 1.1e-16`` and the function then raises ``ZeroDivisionError``. Real folded
    ``Delta g`` never lands in either band (the scan is in the note above).

    ``fixation_probability_haploid`` below is the internally consistent variant, and the v2 law.
    """
    if s == -inf:
        return 0.0
    if s == 0.0:
        return 1.0 / (2.0 * Ne)
    x = 2.0 * Ne * s
    if x > 500:
        return 1.0 - exp(-2.0 * s)
    if x < -500:
        return 0.0
    return (1.0 - exp(-2.0 * s)) / (1.0 - exp(-x))


#: The conventions of ``fixation_probability``, as recorded in NEW dataset manifests. Existing
#: datasets predate the block and consumers must treat its absence as exactly this ("v1").
#: ``zero_dg_weight`` is the relative weight of an exactly-zero-Delta-g candidate against the general
#: branch's neutral limit (the diploid/haploid factor of two). ``ne_star_offset`` is what to SUBTRACT
#: from ``ne`` to get the inverse-temperature Ne*; it is consumed by evaluation code only.
FIXATION_CONVENTION_V1 = {"name": "trellis-v1", "zero_dg_weight": 0.5, "ne_star_offset": 1.0}


def fixation_convention(Ne: float) -> dict:
    """The ``fixation_convention`` manifest block for a dataset generated at *Ne*."""
    return {**FIXATION_CONVENTION_V1, "ne": Ne}


#: The v2 convention: the continuous haploid neutral branch (``fixation_probability_haploid``),
#: so an exactly-zero-Delta-g candidate gets full weight (``zero_dg_weight`` 1.0, neutral dN/dS = 1).
#: ``ne_star_offset`` stays 1.0 -- the ``Ne* = Ne - 1`` detailed-balance ratio is byte-identical
#: between the diploid and haploid variants; only the ``s == 0`` branch differs. Unlike v1's
#: ``fixation_convention(Ne)``, the v2 block is **Ne-independent** and carries no ``ne``: ``ne`` lives
#: once at the ligand level in ``parameters.json``, and a consumer forms ``Ne* = ne - ne_star_offset``
#: from it. Stored verbatim (identical) in every v2 manifest entry's ``fixation_convention``.
FIXATION_CONVENTION_V2 = {"name": "trellis-v2", "zero_dg_weight": 1.0, "ne_star_offset": 1.0}


def fixation_probability_haploid(s: float, Ne: float) -> float:
    """The internally consistent haploid variant: ``s == 0`` returns ``1/Ne``, the general branch's
    own limit, so the function is continuous at zero and neutral dN/dS is 1.

    **The v2 law.** trellis-v2 (``trellis-trajectories-v2``) was generated with it: both
    ``scripts/v2_indep_worker.py`` and ``scripts/v2_phylo_worker.py`` pass it as ``fixation_fn``, and
    every v2 manifest entry records ``FIXATION_CONVENTION_V2`` (``zero_dg_weight`` 1.0), so on v2 data
    a synonymous candidate gets full neutral weight and neutral dN/dS is 1. v1 datasets were generated
    with ``fixation_probability`` and keep its diploid zero branch (``zero_dg_weight`` 0.5); that
    function is unchanged so v1 parity holds. The ``Ne* = Ne - 1`` inverse temperature is the same
    in both.
    """
    if s == -inf:
        return 0.0
    if s == 0.0:
        return 1.0 / Ne
    x = 2.0 * Ne * s
    if x > 500:
        return 1.0 - exp(-2.0 * s)
    if x < -500:
        return 0.0
    return (1.0 - exp(-2.0 * s)) / (1.0 - exp(-x))


def compute_sswm_probabilities(
    dna: str,
    current_fitness: float,
    ligand: Ligand,
    mj_matrix: np.ndarray,
    Ne: float,
    temperature: float,
    fitness_cache: FitnessCache,
    db: ConformationDatabase | None = None,
    mutation_spectrum: dict[str, float] | None = None,
    fixation_fn=fixation_probability,
) -> tuple[list[str], np.ndarray]:
    """Normalized SSWM fixation probabilities for all single-nt neighbors.

    Enumerates every single-nucleotide mutant of ``dna``, folds each
    unique mutant AA sequence (consulting / populating ``fitness_cache``),
    and computes the fixation probability for each mutant relative
    to ``current_fitness``. Probabilities are normalized to sum to 1.

    Parameters
    ----------
    mutation_spectrum : dict[str, float] | None
        Per-base-change mutation weights keyed **by name** (``{"AC": rate,
        "AG": rate, ...}``, the 2-letter ``ref + alt`` type). Each candidate's
        proposal weight is scaled by ``mutation_spectrum[ref + alt]``. ``None``
        gives every candidate weight 1.0, i.e. a uniform spectrum -- the v1
        behavior, where the per-site rate cancels under normalization.
    fixation_fn : callable
        The fixation law ``fixation_fn(s, Ne)``. Defaults to
        ``fixation_probability`` (v1). v2 generation passes
        ``fixation_probability_haploid``.

    With ``mutation_spectrum=None`` and ``fixation_fn=fixation_probability``
    the returned array is bit-for-bit identical to the v1 result.

    Returns
    -------
    mutant_dnas : list[str]
        Mutant DNA sequences, one per single-nt neighbor (~3 * len(dna)).
    probs : np.ndarray
        Normalized fixation probability for each mutant. If every neighbor
        is lethal, returns an all-zero array (caller can detect via
        ``probs.sum() == 0``).
    """
    aa_groups = mutant_aa_sequences(dna)

    uncached = []
    for aa_seq in aa_groups:
        if aa_seq not in fitness_cache:
            if "*" in aa_seq:
                fitness_cache.put(aa_seq, FitnessResult(
                    fitness=-inf, fold_result=None,
                    aa_sequence=aa_seq, dna_sequence="",
                ))
            else:
                uncached.append(aa_seq)

    if uncached and db is not None:
        batch_results = compute_fitness_batch(
            uncached, ligand, mj_matrix, temperature, db=db,
        )
        for aa_seq, result in zip(uncached, batch_results):
            fitness_cache.put(aa_seq, result)
    elif uncached:
        for aa_seq in uncached:
            r = compute_fitness_aa(
                aa_seq, ligand, mj_matrix, temperature, db=db,
            )
            fitness_cache.put(aa_seq, r)

    mutant_dnas, weights = [], []
    for mutant_dna, _pos, ref, alt in single_nt_mutations(dna):
        s = fitness_cache.get(translate(mutant_dna)).fitness - current_fitness
        q_w = 1.0 if mutation_spectrum is None else mutation_spectrum[ref + alt]
        mutant_dnas.append(mutant_dna)
        weights.append(q_w * fixation_fn(s, Ne))
    probs = np.array(weights)
    total = probs.sum()
    if total > 0:
        probs = probs / total
    return mutant_dnas, probs


def pfix_for_target(
    reference_dna: str,
    target_dna: str,
    ligand: Ligand,
    mj_matrix: np.ndarray,
    Ne: float,
    temperature: float,
    fitness_cache: FitnessCache,
    db: ConformationDatabase | None = None,
    mutation_spectrum: dict[str, float] | None = None,
    fixation_fn=fixation_probability,
) -> float | None:
    """Normalized P_fix for the specific reference -> target mutation.

    Returns the probability that ``target_dna`` would be the next
    substitution under SSWM dynamics, i.e. its fixation probability
    normalized by the sum over all single-nt neighbors of
    ``reference_dna``.

    ``mutation_spectrum`` and ``fixation_fn`` are forwarded to
    ``compute_sswm_probabilities`` so the oracle reflects whatever spectrum and
    fixation law the sampler used (see that function). Defaults reproduce v1.

    Returns ``None`` if ``target_dna`` is not a single-nucleotide neighbor
    of ``reference_dna``. Returns ``0.0`` if every neighbor is lethal.
    """
    if len(reference_dna) != len(target_dna):
        return None
    diffs = sum(1 for a, b in zip(reference_dna, target_dna) if a != b)
    if diffs != 1:
        return None

    ref_aa = translate(reference_dna)
    if ref_aa not in fitness_cache:
        r = compute_fitness_aa(ref_aa, ligand, mj_matrix, temperature, db=db)
        fitness_cache.put(ref_aa, r)
    current_fitness = fitness_cache.get(ref_aa).fitness

    mutant_dnas, probs = compute_sswm_probabilities(
        reference_dna, current_fitness, ligand, mj_matrix,
        Ne, temperature, fitness_cache, db,
        mutation_spectrum=mutation_spectrum, fixation_fn=fixation_fn,
    )
    try:
        idx = mutant_dnas.index(target_dna)
    except ValueError:
        return None
    return float(probs[idx])


def generate_trajectory(
    start_dna: str,
    ligand: Ligand,
    mj_matrix: np.ndarray,
    n_steps: int = 100,
    Ne: float = 1000.0,
    mu: float = 1e-6,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
    fitness_cache: FitnessCache | None = None,
    db: ConformationDatabase | None = None,
    mutation_spectrum: dict[str, float] | None = None,
    fixation_fn=fixation_probability,
) -> Trajectory:
    """Generate a single SSWM trajectory.

    ``mutation_spectrum`` (per-base-change weights keyed by ``ref + alt``) and
    ``fixation_fn`` are forwarded to ``compute_sswm_probabilities`` at every
    step. Defaults reproduce v1 exactly; v2 passes the ligand's spectrum and
    ``fixation_probability_haploid``.
    """
    if rng is None:
        rng = np.random.default_rng()
    if fitness_cache is None:
        fitness_cache = FitnessCache()

    current_dna = start_dna
    current_aa = translate(current_dna)
    if current_aa not in fitness_cache:
        r = compute_fitness_aa(current_aa, ligand, mj_matrix, temperature, db=db)
        fitness_cache.put(current_aa, r)
    current_fitness = fitness_cache.get(current_aa).fitness

    dna_seqs = [current_dna]
    aa_seqs = [current_aa]
    fitness_vals = [current_fitness]
    mut_types: list[str] = []

    for _ in range(n_steps):
        mutant_dnas, probs = compute_sswm_probabilities(
            current_dna, current_fitness, ligand, mj_matrix,
            Ne, temperature, fitness_cache, db,
            mutation_spectrum=mutation_spectrum, fixation_fn=fixation_fn,
        )

        if probs.sum() == 0:
            break

        idx = rng.choice(len(mutant_dnas), p=probs)
        chosen_dna = mutant_dnas[idx]
        chosen_aa = translate(chosen_dna)
        chosen_fitness = fitness_cache.get(chosen_aa).fitness
        mut_type = classify_mutation(current_dna, chosen_dna)

        current_dna = chosen_dna
        current_aa = chosen_aa
        current_fitness = chosen_fitness

        dna_seqs.append(current_dna)
        aa_seqs.append(current_aa)
        fitness_vals.append(current_fitness)
        mut_types.append(mut_type)

    metadata = {
        "Ne": Ne,
        "mu": mu,
        "temperature": temperature,
        "mutation_spectrum": mutation_spectrum,
        "fixation_law": fixation_fn.__name__,
        "ligand_sequence": ligand.sequence,
        "ligand_positions": ligand.positions,
        "n_steps_requested": n_steps,
        "n_steps_completed": len(mut_types),
    }
    return Trajectory(
        dna_sequences=dna_seqs,
        aa_sequences=aa_seqs,
        fitness_values=fitness_vals,
        mutation_types=mut_types,
        metadata=metadata,
    )


def generate_start_sequence(
    n_codons: int,
    ligand: Ligand,
    mj_matrix: np.ndarray,
    min_fitness: float = 0.0,
    max_attempts: int = 10000,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
    db: ConformationDatabase | None = None,
) -> str:
    """Generate a random DNA sequence with fitness >= *min_fitness*."""
    if rng is None:
        rng = np.random.default_rng()
    for _ in range(max_attempts):
        codons = rng.choice(SENSE_CODONS, size=n_codons)
        dna = "".join(codons)
        aa = translate(dna)
        r = compute_fitness_aa(aa, ligand, mj_matrix, temperature, db=db)
        if r.fitness >= min_fitness:
            return dna
    raise RuntimeError(
        f"failed to find sequence with fitness >= {min_fitness} "
        f"after {max_attempts} attempts"
    )

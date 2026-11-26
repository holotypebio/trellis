"""v2 per-ligand draws and split assignment — the single source of truth.

v2 makes three things per-ligand random and **stored, never derived from a count**
(the additivity invariant, spec §3): the effective population size ``Ne``, the
12-vector mutation spectrum ``q``, and the pinned train/val/test ``split``. This
module owns the salts, the draws, and the split rule so the builder
(``scripts/build_parameters.py``) and the v2 workers import one definition.

Everything here is keyed only on a ligand's global ``id`` (plus a fixed salt), so
the draws are **landscape-independent** by construction — the property that makes
the held-out-ligand recovery gate a real test (spec §5).

See ``notes/2026-08-25-trellis-v2-generation-spec.md`` (§4, §5, §8, §10).
"""

from collections import defaultdict
from math import exp, log

import numpy as np

from trellis.sswm import FIXATION_CONVENTION_V2  # noqa: F401 (re-exported)

# --- Salts (spec §8) ----------------------------------------------------------------------------
# Four distinct constants + a version tag (the 2026-08-25 date). Frozen FOREVER once any generation
# run starts: changing one would reshuffle every draw and break additivity. Seeds are index-keyed
# directly (no ``spawn``) so appending a trajectory/tree/ligand never disturbs existing units.
Q_SALT, NE_SALT, INDEP_SALT, PHYLO_SALT = 20260825, 20260826, 20260827, 20260828

# --- Ne draw (spec §5) --------------------------------------------------------------------------
# v1's {5,10,20,50} grid is dropped; Ne=5 (the 20% Ne* correction, worst-case for the removed
# zero-Delta-g discontinuity) is intentionally excluded so Ne* stays within ~10%.
NE_CHOICES = [10, 15, 20, 25, 30, 35, 40, 45, 50]

# --- Mutation-type order (BUILDER-ONLY) ---------------------------------------------------------
# Used only to *construct* the spectrum draw below. The generator keys ``q`` by name (``ref + alt``,
# see ``compute_sswm_probabilities``), never positionally, so it does NOT import this — the vector
# stays order-free across repos (Trellis writes by name, consumers read by name).
MUT_TYPES = ("AC", "AG", "AT", "CA", "CG", "CT", "GA", "GC", "GT", "TA", "TC", "TG")
TRANSITIONS = frozenset({"AG", "GA", "CT", "TC"})


def draw_ne(id: int) -> int:
    """Draw this ligand's ``Ne`` from ``NE_CHOICES``, keyed only on ``id`` (salt ``NE_SALT``)."""
    rng = np.random.default_rng(np.random.SeedSequence([NE_SALT, int(id)]))
    return int(rng.choice(NE_CHOICES))


def draw_spectrum(id: int) -> dict[str, float]:
    """Draw this ligand's 12-vector mutation spectrum ``q``, keyed only on ``id`` (salt ``Q_SALT``).

    A structured draw (not 12 iid numbers) so the recovered vectors are interpretable against the
    bacterial mutation-accumulation literature (spec §5): a transition/transversion ratio, a GC→AT
    pressure factor, a strand (C→T vs G→A) asymmetry, and mild per-type jitter so no two same-class
    types are exactly degenerate. Normalized to geometric mean 1 — only ratios matter, and the
    proposal is invariant to a global scale of ``q``.

    Returns the 12 named rates ``{"AC": rate, ...}`` (full float precision, as drawn).
    """
    rng = np.random.default_rng(np.random.SeedSequence([Q_SALT, int(id)]))
    ts_tv = exp(rng.uniform(log(2.0), log(9.0)))         # transition / transversion, ~2–9
    gc_at = exp(rng.uniform(log(1.0), log(4.0)))         # GC→AT pressure factor, ~1–4
    strand = exp(rng.uniform(log(1.0 / 1.5), log(1.5)))  # C→T vs G→A (and A→G vs T→C) asymmetry

    rates = {t: (ts_tv if t in TRANSITIONS else 1.0) for t in MUT_TYPES}
    for t in MUT_TYPES:                                  # GC→AT pressure on C→T, G→A, and GC→AT transversions
        if t[0] in "GC" and t[1] in "AT":
            rates[t] *= gc_at
    for t in MUT_TYPES:                                  # break strand symmetry
        if t[0] == "C":
            rates[t] *= strand
        elif t[0] == "G":
            rates[t] /= strand
    for t in MUT_TYPES:                                  # mild lognormal jitter (no degenerate types)
        rates[t] *= exp(rng.normal(0.0, 0.15))

    g = exp(sum(log(v) for v in rates.values()) / len(MUT_TYPES))  # geometric mean
    return {t: rates[t] / g for t in MUT_TYPES}


def assign_splits(
    ids,
    family_of,
    *,
    ood_val_per_family,
    seed,
    ood_test_ids=None,
    ood_test_per_family=None,
) -> dict[int, str]:
    """Assign a pinned ``split`` label to every ligand ``id`` (spec §10).

    The held-out ``ood_test`` set is specified one of two ways (they may be combined):
    - **explicit** via ``ood_test_ids`` (e.g. to coincide with a v1 holdout), or
    - **a fresh pinned draw** via ``ood_test_per_family`` counts, drawn per family under ``seed``.

    Then ``ood_val_per_family[family]`` ids are drawn fresh from each family's remaining pool
    (excluding ``ood_test``) on the **same** rng stream, so ``ood_test`` and ``ood_val`` are
    disjoint and the whole assignment is deterministic given the inputs and ``seed``. Everything
    else is ``"train"``.

    ``add-don't-repurpose``: the resulting split is committed to ``parameters.json``, so appending
    ligands later never reshuffles an existing entry's role.

    Parameters
    ----------
    ids : iterable[int]
    family_of : Mapping[int, str]              # id → "simple" | "complex"
    ood_val_per_family : Mapping[str, int]
    seed : int
    ood_test_ids : iterable[int] | None        # explicit pinned held-out ids
    ood_test_per_family : Mapping[str, int] | None   # fresh per-family draw counts
    """
    split = {int(i): "train" for i in ids}
    by_family = defaultdict(list)
    for i in sorted(split):
        by_family[family_of[i]].append(i)

    rng = np.random.default_rng(seed)

    ood_test = set(int(i) for i in (ood_test_ids or []))
    for fam, n in sorted((ood_test_per_family or {}).items()):
        pool = [i for i in by_family.get(fam, []) if i not in ood_test]
        if n > len(pool):
            raise ValueError(f"ood_test_per_family[{fam!r}]={n} exceeds available {len(pool)}")
        chosen = rng.choice(pool, size=n, replace=False).tolist() if n else []
        ood_test.update(int(i) for i in chosen)
    for i in ood_test:
        if i in split:
            split[i] = "ood_test"

    for fam, n in sorted(ood_val_per_family.items()):
        pool = [i for i in by_family.get(fam, []) if i not in ood_test]
        if n > len(pool):
            raise ValueError(f"ood_val_per_family[{fam!r}]={n} exceeds remainder {len(pool)}")
        chosen = rng.choice(pool, size=n, replace=False).tolist() if n else []
        for i in chosen:
            split[int(i)] = "ood_val"

    return split

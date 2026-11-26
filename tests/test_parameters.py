"""v2 per-ligand draws, split assignment, and manifest schema/additivity (spec §5, §8, §10, §12)."""

import json
from collections import Counter
from math import exp, log
from pathlib import Path

import numpy as np
import pytest

from trellis.parameters import (
    INDEP_SALT,
    MUT_TYPES,
    NE_CHOICES,
    TRANSITIONS,
    assign_splits,
    draw_ne,
    draw_spectrum,
)
from trellis.sswm import FIXATION_CONVENTION_V2


# --- draws --------------------------------------------------------------------------------------

def test_draw_spectrum_12_named_keys():
    q = draw_spectrum(34)
    assert sorted(q) == sorted(MUT_TYPES)
    assert all(v > 0 for v in q.values())


def test_draw_spectrum_geomean_one():
    for id in (0, 34, 500, 999):
        q = draw_spectrum(id)
        geomean = exp(sum(log(v) for v in q.values()) / len(q))
        assert abs(geomean - 1.0) < 1e-12


def test_draw_spectrum_transitions_dominate_transversions():
    # A real mutation spectrum, not 12 iid numbers: transitions (ts_tv ~2-9) sit well above
    # transversions. geomean=1 is invariant to a sign/inversion bug in the recipe (e.g. dividing
    # by ts_tv instead of multiplying) — this catches one by asserting the class ordering holds.
    tv_types = [t for t in MUT_TYPES if t not in TRANSITIONS]
    for id in range(0, 1000, 17):
        q = draw_spectrum(id)
        ts = exp(sum(log(q[t]) for t in TRANSITIONS) / len(TRANSITIONS))
        tv = exp(sum(log(q[t]) for t in tv_types) / len(tv_types))
        assert ts / tv > 1.3, f"id {id}: transitions ({ts:.3f}) not above transversions ({tv:.3f})"


def test_draw_ne_in_choices():
    for id in range(0, 1000, 37):
        assert draw_ne(id) in NE_CHOICES


def test_draws_are_landscape_independent():
    # Draws take ONLY id (+ a fixed salt) — no sequence/shape/fitness input can influence them.
    assert draw_spectrum(5) == draw_spectrum(5)
    assert draw_ne(5) == draw_ne(5)
    assert draw_spectrum(5) != draw_spectrum(6)


def test_draws_invariant_to_counts():
    # (q, Ne) for an id never depend on how many trajectories/trees/ligands exist.
    q_before, ne_before = draw_spectrum(7), draw_ne(7)
    _ = [draw_spectrum(i) for i in range(2000)]  # simulate a larger corpus being drawn
    assert draw_spectrum(7) == q_before and draw_ne(7) == ne_before


def test_prefix_stability():
    # Direct index-keyed seeding (no spawn): appending unit N leaves 0..N-1 byte-identical.
    def seeds(n):
        return [tuple(np.random.SeedSequence([INDEP_SALT, 7, k]).generate_state(4)) for k in range(n)]
    s1000, s1001 = seeds(1000), seeds(1001)
    assert s1001[:1000] == s1000
    assert len(set(s1000)) == 1000  # all streams distinct


# --- splits -------------------------------------------------------------------------------------

def test_assign_splits_pins_ood_test_and_draws_ood_val():
    ids = list(range(30))
    fam = {i: ("simple" if i < 15 else "complex") for i in ids}
    sp = assign_splits(ids, fam, ood_test_ids=[0, 1, 15, 16, 17],
                       ood_val_per_family={"simple": 3, "complex": 2}, seed=0)
    assert all(sp[i] == "ood_test" for i in (0, 1, 15, 16, 17))
    assert Counter(sp.values()) == Counter({"train": 20, "ood_test": 5, "ood_val": 5})
    # ood_val never lands on a pinned ood_test id (add-don't-repurpose)
    assert not any(sp[i] == "ood_val" for i in (0, 1, 15, 16, 17))


def test_assign_splits_deterministic():
    ids = list(range(30))
    fam = {i: ("simple" if i < 15 else "complex") for i in ids}
    kw = dict(ood_test_ids=[2, 3], ood_val_per_family={"simple": 2, "complex": 2}, seed=1)
    assert assign_splits(ids, fam, **kw) == assign_splits(ids, fam, **kw)


def test_assign_splits_fresh_ood_test_draw():
    """Count-based ood_test draw: per-family counts honored, disjoint from ood_val, deterministic,
    drawn from the correct families."""
    ids = list(range(40))
    fam = {i: ("simple" if i < 20 else "complex") for i in ids}
    kw = dict(ood_test_per_family={"simple": 4, "complex": 5},
              ood_val_per_family={"simple": 2, "complex": 3}, seed=7)
    sp = assign_splits(ids, fam, **kw)

    test_ids = {i for i, s in sp.items() if s == "ood_test"}
    val_ids = {i for i, s in sp.items() if s == "ood_val"}
    assert Counter(sp.values()) == Counter({"train": 26, "ood_test": 9, "ood_val": 5})
    assert not (test_ids & val_ids)                                  # disjoint
    assert sum(1 for i in test_ids if fam[i] == "simple") == 4       # per-family counts
    assert sum(1 for i in test_ids if fam[i] == "complex") == 5
    assert sum(1 for i in val_ids if fam[i] == "simple") == 2
    assert sum(1 for i in val_ids if fam[i] == "complex") == 3
    assert assign_splits(ids, fam, **kw) == sp                       # deterministic


def test_assign_splits_combines_explicit_and_drawn_ood_test():
    ids = list(range(20))
    fam = {i: ("simple" if i < 10 else "complex") for i in ids}
    sp = assign_splits(ids, fam, ood_test_ids=[0, 1],
                       ood_test_per_family={"complex": 3},
                       ood_val_per_family={"simple": 1, "complex": 1}, seed=3)
    assert sp[0] == "ood_test" and sp[1] == "ood_test"              # explicit pins honored
    assert sum(1 for i, s in sp.items() if s == "ood_test") == 5    # 2 explicit + 3 drawn


def test_assign_splits_rejects_oversized_ood_val():
    ids = list(range(5))
    fam = {i: "simple" for i in ids}
    with pytest.raises(ValueError):
        assign_splits(ids, fam, ood_test_ids=[0], ood_val_per_family={"simple": 10}, seed=0)


# --- manifest schema / naming uniqueness --------------------------------------------------------

def _synthetic_entry(id, seq, shape):
    ne = draw_ne(id)
    q = draw_spectrum(id)
    positions = [[i, -1] for i in range(len(seq))]
    return {
        "id": id, "sequence": seq, "family": "simple", "positions": positions,
        "length": len(seq), "shape": shape, "anchor": [0, -1], "ne": ne,
        "mutation_rates": q,
        "fixation_convention": dict(FIXATION_CONVENTION_V2), "split": "train",
    }


def _validate_entry(e):
    assert next(iter(e)) == "id"                         # id is the first key
    assert sorted(e["mutation_rates"]) == sorted(MUT_TYPES)   # exactly the 12 named rates, no echoed id
    assert e["fixation_convention"] == FIXATION_CONVENTION_V2   # Ne-independent, no duplicated ne
    assert "ne" not in e["fixation_convention"]
    assert e["ne"] in NE_CHOICES
    assert e["split"] in {"train", "ood_val", "ood_test"}
    assert e["family"] in {"simple", "complex"}
    assert len(e["positions"]) == e["length"]


def _prefix(e):
    return f"trellis-18aa-{e['sequence']}-{e['shape']}-ne{e['ne']}-q{e['id']}"


def test_synthetic_manifest_schema_and_naming_uniqueness():
    # Two entries share (SEQ, SHAPE) but differ in id -> q<id> keeps the prefix unique (spec §9).
    entries = [
        _synthetic_entry(0, "ACDE", "FF"),
        _synthetic_entry(1, "ACDE", "FF"),
        _synthetic_entry(500, "KEMN", "RF"),
    ]
    for e in entries:
        _validate_entry(e)
    prefixes = [_prefix(e) for e in entries]
    assert len(prefixes) == len(set(prefixes))
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))


def test_real_parameters_json_if_present():
    p = Path(__file__).resolve().parents[1] / "v2" / "parameters.json"
    if not p.exists():
        pytest.skip("v2/parameters.json not generated in this repo (code-only scope)")
    entries = json.loads(p.read_text())
    for e in entries:
        _validate_entry(e)
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    prefixes = [_prefix(e) for e in entries]
    assert len(prefixes) == len(set(prefixes))

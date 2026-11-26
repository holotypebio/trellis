"""Tests for stitching multiple Auspice JSONs under a shared polytomy root."""

import pytest

from scripts.stitch_phylogenies import stitch


def _fitness_attrs(value: float) -> dict:
    """Explicit primary + per-ligand fitness keys, as generate_phylogeny emits."""
    return {
        "fitness": {"value": value},
        "fitness_CSQK": {"value": value},
        "fitness_KEVT": {"value": value + 0.1},
    }


def _make_auspice(ligand: str, root_nuc: str, names: list[str]) -> dict:
    """A minimal single-root Auspice dict with a flat set of tip children."""
    children = [
        {
            "name": name,
            "node_attrs": {"div": 1, **_fitness_attrs(0.5)},
            "branch_attrs": {"mutations": {"nuc": [], "protein": []}},
        }
        for name in names
    ]
    return {
        "version": "v2",
        "meta": {
            "genome_annotations": {"nuc": {"start": 1, "end": len(root_nuc)}},
            "extensions": {"trellis": {"ligand_sequence": ligand, "n_tips": len(names)}},
        },
        "root_sequence": {"nuc": root_nuc, "protein": "KK"},
        "tree": {
            "name": "NODE_0000",
            "node_attrs": {"div": 0, **_fitness_attrs(0.4)},
            "branch_attrs": {"mutations": {"nuc": [], "protein": []}},
            "children": children,
        },
    }


def _iter_nodes(node):
    yield node
    for child in node.get("children", []):
        yield from _iter_nodes(child)


def test_stitch_structure():
    root_nuc = "AAAAAA"
    a = _make_auspice("CSQK", root_nuc, ["TIP_0001", "TIP_0002"])
    b = _make_auspice("KEVT", root_nuc, ["TIP_0001", "TIP_0002"])

    combined = stitch([(a, "train"), (b, "test")])

    assert combined["version"] == "v2"
    assert combined["root_sequence"]["nuc"] == root_nuc

    root = combined["tree"]
    assert root["name"] == "ROOT"
    assert len(root["children"]) == 2

    # Every non-root node carries split + ligand.
    nodes = [n for n in _iter_nodes(root) if n["name"] != "ROOT"]
    for n in nodes:
        assert n["node_attrs"]["split"]["value"] in ("train", "test")
        assert n["node_attrs"]["ligand"]["value"] in ("CSQK", "KEVT")

    # Names are globally unique despite per-tree collisions (TIP_0001 twice).
    names = [n["name"] for n in _iter_nodes(root)]
    assert len(names) == len(set(names))

    # Colorings include split, ligand, and a continuous coloring per fitness key.
    colorings = combined["meta"]["colorings"]
    keys = {c["key"] for c in colorings}
    assert {"split", "ligand", "fitness", "fitness_CSQK", "fitness_KEVT"}.issubset(keys)
    by_key = {c["key"]: c for c in colorings}
    assert by_key["fitness_CSQK"]["title"] == "CSQK fitness"
    assert by_key["fitness_CSQK"]["type"] == "continuous"

    # Source summary records both inputs.
    sources = combined["meta"]["extensions"]["trellis"]["sources"]
    assert {(s["ligand"], s["split"]) for s in sources} == {
        ("CSQK", "train"), ("KEVT", "test"),
    }


def test_stitch_rejects_mismatched_roots():
    a = _make_auspice("CSQK", "AAAAAA", ["TIP_0001"])
    b = _make_auspice("KEVT", "CCCCCC", ["TIP_0001"])
    with pytest.raises(ValueError):
        stitch([(a, "train"), (b, "test")])


def test_stitch_rejects_empty():
    with pytest.raises(ValueError):
        stitch([])

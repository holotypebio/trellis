"""Stitch several Auspice v2 phylogeny JSONs under one shared polytomy root.

Each input tree must have been generated from the *same* root DNA (e.g. via
``generate_phylogeny.py --start-dna ...``).  The inputs are joined under a
synthetic ``ROOT`` node and tagged per-node with ``split`` (train/test) and
``ligand`` categorical attributes for coloring in Auspice.

Colorings: the per-ligand ``fitness_<LIGAND>`` keys (emitted by
``generate_phylogeny.py --additional-ligands``) are absolute and present on
every node, so each spans all merged clades. The plain ``fitness`` key is each
clade's own primary (target) ligand and therefore mixes scales across clades;
``split`` and ``ligand`` say which clade is which. ``nonsyn_muts`` /
``syn_muts`` are cumulative from the shared root and stay consistent.
"""

import argparse
import json
import sys
from pathlib import Path


def _walk(node: dict, split: str, ligand: str) -> None:
    """Recursively tag a node subtree with split/ligand and unique names."""
    node["node_attrs"]["split"] = {"value": split}
    node["node_attrs"]["ligand"] = {"value": ligand}
    node["name"] = f"{ligand}_{split}|{node['name']}"
    for child in node.get("children", []):
        _walk(child, split, ligand)


def _collect_fitness_keys(node: dict, acc: set[str]) -> None:
    """Gather every ``fitness`` / ``fitness_*`` node-attr key in a subtree."""
    for key in node.get("node_attrs", {}):
        if key == "fitness" or key.startswith("fitness_"):
            acc.add(key)
    for child in node.get("children", []):
        _collect_fitness_keys(child, acc)


def _fitness_colorings(keys: set[str]) -> list[dict]:
    """Build continuous colorings for fitness keys, plain ``fitness`` first."""
    ordered = (["fitness"] if "fitness" in keys else []) + sorted(
        k for k in keys if k != "fitness"
    )
    colorings = []
    for key in ordered:
        title = "Fitness" if key == "fitness" else f"{key[len('fitness_'):]} fitness"
        colorings.append({"key": key, "title": title, "type": "continuous"})
    return colorings


def stitch(inputs: list[tuple[dict, str]], title: str | None = None) -> dict:
    """Merge Auspice dicts into one tree under a shared polytomy root.

    *inputs* is a list of ``(auspice_dict, split_label)`` pairs.  The ligand
    label for each input is read from its own
    ``meta.extensions.trellis.ligand_sequence``.  Raises ``ValueError`` if the
    inputs do not all share the same ``root_sequence``.
    """
    if not inputs:
        raise ValueError("no inputs to stitch")

    shared_root_seq = inputs[0][0]["root_sequence"]
    sources = []
    children = []
    for auspice, split in inputs:
        if auspice["root_sequence"] != shared_root_seq:
            raise ValueError(
                "inputs do not share a root_sequence; were all four generated "
                "with the same --start-dna?"
            )
        trellis_meta = auspice["meta"]["extensions"]["trellis"]
        ligand = trellis_meta["ligand_sequence"]
        tree = auspice["tree"]
        _walk(tree, split, ligand)
        children.append(tree)
        sources.append({
            "ligand": ligand,
            "split": split,
            "n_tips": trellis_meta.get("n_tips"),
        })

    root = {
        "name": "ROOT",
        "node_attrs": {"div": 0},
        "branch_attrs": {"mutations": {"nuc": [], "protein": []}},
        "children": children,
    }

    fitness_keys: set[str] = set()
    for child in children:
        _collect_fitness_keys(child, fitness_keys)

    template_meta = inputs[0][0]["meta"]
    default_title = "Trellis stitched phylogeny | " + " + ".join(
        sorted({s["ligand"] for s in sources})
    ) + " | train/test"
    meta = {
        "title": title or default_title,
        "panels": ["tree", "entropy"],
        "colorings": [
            *_fitness_colorings(fitness_keys),
            {"key": "nonsyn_muts", "title": "Nonsynonymous mutations", "type": "continuous"},
            {"key": "syn_muts", "title": "Synonymous mutations", "type": "continuous"},
            {"key": "split", "title": "Train/test", "type": "categorical"},
            {"key": "ligand", "title": "Ligand", "type": "categorical"},
        ],
        "genome_annotations": template_meta["genome_annotations"],
        "extensions": {"trellis": {"sources": sources}},
    }

    return {
        "version": "v2",
        "meta": meta,
        "root_sequence": shared_root_seq,
        "tree": root,
    }


def _count_tips(node: dict) -> int:
    children = node.get("children")
    if not children:
        return 1
    return sum(_count_tips(c) for c in children)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, nargs="+", default=[],
        help="Auspice JSON(s) whose nodes are all labeled train",
    )
    parser.add_argument(
        "--test", type=Path, nargs="+", default=[],
        help="Auspice JSON(s) whose nodes are all labeled test",
    )
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.train and not args.test:
        parser.error("provide at least one --train or --test input")

    inputs: list[tuple[dict, str]] = []
    for path in args.train:
        inputs.append((json.loads(path.read_text()), "train"))
    for path in args.test:
        inputs.append((json.loads(path.read_text()), "test"))

    try:
        combined = stitch(inputs, title=args.title)
    except ValueError as e:
        sys.exit(f"error: {e}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_tips = _count_tips(combined["tree"])
    with open(args.output, "w") as f:
        if n_tips > 100:
            json.dump(combined, f, separators=(",", ":"))
        else:
            json.dump(combined, f, indent=2)
        f.write("\n")
    print(f"stitched {len(inputs)} trees, {n_tips} tips -> {args.output}")


if __name__ == "__main__":
    main()

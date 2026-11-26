"""Generate the first 250 complex ligands (``v2/complex-ligands-family.json``).

250 ligands: 125 length-4 + 125 length-6. Shapes are drawn from the **full** pool
of lattice self-avoiding walks (``enumerate_saws``), **including the straight
shape** — so straight-4 reproduces the original simple-ligand geometry (the
comparability bridge) while bent/longer shapes add conformational diversity. Each
ligand pairs a random shape with a random amino-acid sequence; ligands are
deduplicated on ``(sequence, shape)`` so that pair is a proper unique key. At
length 4 the shape pool is tiny (~5 shapes incl. straight), so length-4 diversity
comes mostly from sequence, exactly as the original 1000 simple ligands shared one
shape.

The manifest holds ligands only (indices 0..124 = length-4, 125..249 = length-6).
Positions are the source of truth for reconstruction
(``create_ligand_from_positions``); the shape token feeds the dataset name
``trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-indep``.
``gen_complex_ligands_extend.py`` appends the other 250.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from trellis.energy import AA_ALPHABET
from trellis.lattice import enumerate_saws
from trellis.ligand import create_ligand_from_positions, shape_token

from ligand_shapes import place_below

ANCHOR = [0, -1]


def full_pool(length):
    """All distinct placed shapes of *length* (incl. straight), deduped on positions."""
    seen, pool = set(), []
    for s in enumerate_saws(length, reduce_symmetry=True):
        placed = place_below(tuple(s))
        if placed not in seen:
            seen.add(placed)
            pool.append(placed)
    return pool


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", type=str, default="4,6")
    p.add_argument("--counts", type=str, default="125,125",
                   help="Ligand count per length (matches --lengths).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("v2/complex-ligands-family.json"))
    return p.parse_args()


def main():
    args = parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    counts = [int(x) for x in args.counts.split(",")]
    if len(lengths) != len(counts):
        raise SystemExit(f"--lengths ({len(lengths)}) and --counts ({len(counts)}) mismatch")
    rng = np.random.default_rng(args.seed)
    alphabet = list(AA_ALPHABET)

    ligands = []
    seen = set()  # (sequence, shape) keys, global across arms
    for length, n in zip(lengths, counts):
        arm = f"len{length}"
        pool = full_pool(length)
        made, attempts = 0, 0
        while made < n:
            attempts += 1
            if attempts > n * 1000:
                raise SystemExit(f"{arm}: exhausted attempts at {made}/{n} "
                                 f"(pool={len(pool)} shapes)")
            positions = pool[int(rng.integers(len(pool)))]
            sequence = "".join(rng.choice(alphabet, size=length))
            shape = shape_token(positions)
            key = (sequence, shape)
            if key in seen:
                continue
            seen.add(key)
            create_ligand_from_positions(sequence, positions)  # validate SAW
            ligands.append({
                "id": f"{arm}-{made:03d}",
                "arm": arm,
                "length": length,
                "positions": [list(p) for p in positions],
                "sequence": sequence,
                "shape": shape,
                "anchor": list(ANCHOR),
            })
            made += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ligands, indent=2))
    print(f"wrote {len(ligands)} ligands to {args.out}")
    by_arm = {}
    for lig in ligands:
        by_arm.setdefault(lig["arm"], {}).setdefault(lig["shape"], 0)
        by_arm[lig["arm"]][lig["shape"]] += 1
    for length in lengths:
        arm = f"len{length}"
        shapes = by_arm.get(arm, {})
        straight = "FF" if length == 4 else "F" * (length - 2)
        print(f"  {arm}: {sum(shapes.values())} ligands over {len(shapes)} shapes; "
              f"straight {straight!r} -> {shapes.get(straight, 0)}")


if __name__ == "__main__":
    main()

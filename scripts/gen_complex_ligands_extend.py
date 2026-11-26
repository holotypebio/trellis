"""Extend the complex-ligand family to 500 (``v2/complex-ligands.json``).

Appends ``--count`` new ligands to the first 250 (``complex-ligands-family.json``),
preserving every existing entry verbatim and first so the v2 global-id assignment stays
additive (build_parameters.py keys the global id on manifest position). The new batch is drawn
from the **varied** (straight-excluded) shape pool of ``--length`` and deduped against the
existing ``(sequence, shape)`` keys, so uniqueness is guaranteed, not lucky.

Generation is pure geometry (``create_ligand_from_positions`` validates a self-avoiding walk);
no folding. Uses ``shape_pool``/``place_below`` from ``ligand_shapes.py`` and the family record
schema from ``gen_complex_ligands_family.py``.

    python scripts/gen_complex_ligands_extend.py --length 6 --count 250 --seed 1 \
        --existing v2/complex-ligands-family.json --out v2/complex-ligands.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from trellis.energy import AA_ALPHABET
from trellis.ligand import create_ligand_from_positions, shape_token

from ligand_shapes import place_below, shape_pool


def varied_pool(length):
    """Placed positions of every varied (non-straight) shape of *length*, deduped on positions."""
    seen, pool = set(), []
    for s in shape_pool(length, "varied"):
        placed = place_below(tuple(s))
        if placed not in seen:
            seen.add(placed)
            pool.append(placed)
    return pool


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--existing", type=Path, default=Path("v2/complex-ligands-family.json"))
    p.add_argument("--length", type=int, default=6)
    p.add_argument("--count", type=int, default=250)
    p.add_argument("--arm-tag", default=None,
                   help="id prefix for the new batch; default 'len<L>v'")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("v2/complex-ligands.json"))
    return p.parse_args()


def main():
    args = parse_args()
    existing = json.loads(args.existing.read_text())
    seen = {(e["sequence"], e["shape"]) for e in existing}
    arm_tag = args.arm_tag or f"len{args.length}v"

    rng = np.random.default_rng(args.seed)
    alphabet = list(AA_ALPHABET)
    pool = varied_pool(args.length)

    new = []
    made, attempts = 0, 0
    while made < args.count:
        attempts += 1
        if attempts > args.count * 1000:
            raise SystemExit(f"exhausted attempts at {made}/{args.count} (pool={len(pool)} shapes)")
        positions = pool[int(rng.integers(len(pool)))]
        sequence = "".join(rng.choice(alphabet, size=args.length))
        shape = shape_token(positions)
        key = (sequence, shape)
        if key in seen:
            continue
        seen.add(key)
        create_ligand_from_positions(sequence, positions)  # validate SAW geometry
        new.append({
            "id": f"{arm_tag}-{made:03d}",
            "arm": arm_tag,
            "length": args.length,
            "positions": [list(p) for p in positions],
            "sequence": sequence,
            "shape": shape,
            "anchor": [0, -1],
        })
        made += 1

    combined = existing + new
    args.out.write_text(json.dumps(combined, indent=2))
    n_shapes = len({e["shape"] for e in new})
    print(f"wrote {len(combined)} ligands to {args.out} "
          f"({len(existing)} existing + {len(new)} new {arm_tag} over {n_shapes} shapes)")


if __name__ == "__main__":
    main()

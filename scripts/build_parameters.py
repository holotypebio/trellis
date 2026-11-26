"""Build the v2 unified ``parameters.json`` manifest.

Merges the simple (4-mer) and complex (arbitrary-shape) ligand families into a single list
under one schema with a **global ``id`` space** (spec §4). Each entry gets, keyed only on its
``id``: a per-ligand ``Ne`` (``draw_ne``), a 12-vector mutation spectrum ``q`` (``draw_spectrum``),
the v2 ``fixation_convention``, and a pinned ``split``. ``id`` is the canonical key — the directory
``q<id>`` and the manifest entry join on it — so it is stored explicitly and never recomputed.

Simple ligands carry explicit default horizontal geometry so the schema is uniform. Complex ligands
are read straight from their family manifest (positions are the source of truth).

    python scripts/build_parameters.py \
        --simple v2/simple-ligands.json --complex v2/complex-ligands.json \
        --n-simple 500 --out v2/parameters.json

The v2 indep submitter uploads the result to S3 as the manifest. See
``notes/2026-08-25-trellis-v2-generation-spec.md`` (§4, §5, §10).
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from trellis.ligand import create_ligand, shape_token
from trellis.parameters import assign_splits, draw_ne, draw_spectrum
from trellis.sswm import FIXATION_CONVENTION_V2


def dump_manifest(entries):
    """``json.dumps(indent=2)`` but with coordinate arrays kept on one line.

    The only arrays in the manifest are numeric coordinate arrays (``positions``, ``anchor``), so
    collapsing every array is safe and turns the one-number-per-line default into compact
    ``[[0, -1], [1, -1], ...]`` while leaving the entry dicts indented.
    """
    def collapse(m):
        return re.sub(r"\s+", "", m.group(0)).replace(",", ", ")
    return re.sub(r"\[[\d\s,\-\[\]]*\]", collapse, json.dumps(entries, indent=2))


def parse_ranges(spec):
    """Parse '0-9,125' into a sorted unique int list; '' → []."""
    out = set()
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def simple_entry(seq):
    """A simple ligand's geometry: the default horizontal 4-mer placement."""
    lig = create_ligand(seq, anchor=(0, -1), direction="horizontal")
    positions = [list(p) for p in lig.positions]
    return {
        "sequence": seq,
        "family": "simple",
        "positions": positions,
        "length": len(seq),
        "shape": shape_token(tuple(tuple(p) for p in positions)),
        "anchor": [0, -1],
    }


def complex_entry(rec):
    """A complex ligand's geometry, taken from its family-manifest record."""
    positions = [list(p) for p in rec["positions"]]
    return {
        "sequence": rec["sequence"],
        "family": "complex",
        "positions": positions,
        "length": rec.get("length", len(rec["sequence"])),
        "shape": rec.get("shape") or shape_token(tuple(tuple(p) for p in positions)),
        "anchor": list(rec.get("anchor", [0, -1])),
    }


def finalize(geom, id):
    """Build the full entry: ``id`` first, then geometry, then the id-keyed draws.

    ``ne`` is stored once, at the ligand level; the ``fixation_convention`` block is the
    Ne-independent v2 convention (a consumer forms ``Ne* = ne - ne_star_offset`` from the top-level
    ``ne``). ``split`` is appended by the caller.
    """
    return {
        "id": id,
        **geom,
        "ne": draw_ne(id),
        "mutation_rates": draw_spectrum(id),
        "fixation_convention": dict(FIXATION_CONVENTION_V2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simple", default="v2/simple-ligands.json", help="flat list of simple 4-mer sequences")
    p.add_argument("--complex", default="v2/complex-ligands.json", help="complex family manifest")
    p.add_argument("--n-simple", type=int, default=500,
                   help="how many simple ligands (stable prefix of --simple)")
    p.add_argument("--complex-id-base", type=int, default=500,
                   help="global id where the complex family starts (must be >= n-simple)")
    p.add_argument("--ood-val-simple", type=int, default=8)
    p.add_argument("--ood-val-complex", type=int, default=7)
    p.add_argument("--ood-test-simple", type=int, default=17,
                   help="fresh per-family ood_test draw count (simple); default 17 (+18 complex = 35)")
    p.add_argument("--ood-test-complex", type=int, default=18)
    p.add_argument("--ood-test-ids", default="",
                   help="ALSO pin these explicit ids as ood_test (e.g. '500-534'); combined with the "
                        "per-family draw. Empty by default.")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("v2/parameters.json"))
    args = p.parse_args()

    if args.n_simple > args.complex_id_base:
        raise SystemExit(f"--n-simple ({args.n_simple}) must be <= --complex-id-base "
                         f"({args.complex_id_base}) or simple/complex ids would collide")

    simple = json.loads(Path(args.simple).read_text())[:args.n_simple]
    complexes = json.loads(Path(args.complex).read_text())

    entries = []
    for i, seq in enumerate(simple):
        entries.append(finalize(simple_entry(seq), i))
    for j, rec in enumerate(complexes):
        cid = args.complex_id_base + j
        entries.append(finalize(complex_entry(rec), cid))

    ids = [e["id"] for e in entries]
    family_of = {e["id"]: e["family"] for e in entries}
    splits = assign_splits(
        ids, family_of,
        ood_test_per_family={"simple": args.ood_test_simple, "complex": args.ood_test_complex},
        ood_test_ids=parse_ranges(args.ood_test_ids),
        ood_val_per_family={"simple": args.ood_val_simple, "complex": args.ood_val_complex},
        seed=args.split_seed,
    )
    for e in entries:
        e["split"] = splits[e["id"]]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump_manifest(entries))

    by_fam = Counter(e["family"] for e in entries)
    by_split = Counter(e["split"] for e in entries)
    by_ne = Counter(e["ne"] for e in entries)
    print(f"wrote {len(entries)} entries to {args.out}")
    print(f"  families: {dict(by_fam)}")
    print(f"  splits:   {dict(by_split)}")
    print(f"  ne:       {dict(sorted(by_ne.items()))}")


if __name__ == "__main__":
    main()

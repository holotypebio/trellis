"""Regenerate v2 trajectories or trees locally, from the manifest alone. No AWS.

Every unit of the v2 corpus is a pure function of its manifest entry and an index: trajectory ``t`` of ligand
``id`` is seeded by ``SeedSequence([INDEP_SALT, id, t])`` and tree ``k`` by ``SeedSequence([PHYLO_SALT, id, k])``.
This script calls the same two functions the Batch workers call (``v2_indep_worker.generate_indep``,
``v2_phylo_worker.generate_tree``). Trajectories come out byte for byte. A tree comes out with the corpus
tree's topology, sequences and mutations, and its stored fitness values agree with the corpus's to about 11
significant digits (every one of the 10,997 nodes of ligand 990 differs, by at most 5.3e-12 relative).

The corpus was generated with release 1.0.0, whose folder summed the partition function in a different order.
At ``v1.0.0`` a regenerated tree's fitness values match digit for digit, except that on a different CPU
architecture a few can differ in the last floating-point digit (3 of 10,997 nodes for ligand 990, arm64
against the corpus's x86).

    # trajectories 0-9 of ligand 384 -> out/trellis-18aa-<...>-q384-indep/traj_00000N.fasta
    python scripts/regenerate.py --id 384 --traj 0-9 --out out

    # the same, checked against a released shard instead of written
    python scripts/regenerate.py --id 384 --traj 0-9 --against forwards-test-000.tar.zst

    # tree 0 of ligand 0 -> out/trellis-18aa-<...>-q0-phylo/tree_000.json
    python scripts/regenerate.py --id 0 --tree 0 --out out

The first trajectory of a ligand pays for enumerating its conformations; the rest reuse them.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from trellis.auspice_io import write_auspice_json
from trellis.trajectory_io import write_trajectory_fasta

import v2_indep_worker
import v2_phylo_worker
from shards import read_shard


def parse_ranges(spec):
    """Parse '0-9,125' into a sorted unique int list."""
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def fasta_text(traj, traj_id):
    """The FASTA the worker uploads for this trajectory, as text."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "traj.fasta"
        write_trajectory_fasta(traj, str(path), str(traj_id))
        return path.read_text()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="v2/parameters.json")
    p.add_argument("--id", type=int, required=True, help="ligand id (the q<ID> of the dataset name)")
    p.add_argument("--traj", help="trajectory indices, e.g. '0-9,500' (0..999 are in the corpus)")
    p.add_argument("--tree", type=int, help="tree index (0 is the tree in the corpus)")
    p.add_argument("--out", type=Path, help="directory to write into")
    p.add_argument("--against", type=Path,
                   help="a forwards-*.tar.zst shard: compare the regenerated trajectories with its members "
                        "instead of writing them")
    args = p.parse_args()
    if (args.traj is None) == (args.tree is None):
        p.error("give exactly one of --traj or --tree")
    if args.tree is not None and args.against:
        p.error("--against compares trajectories; for a tree, write it with --out and compare the files")
    if not args.against and not args.out:
        p.error("give --out (or --against for trajectories)")

    with open(args.manifest) as f:
        entry = json.load(f)[args.id]
    assert entry["id"] == args.id, f"manifest id {entry['id']} != {args.id} (order corrupted)"
    t0 = time.perf_counter()

    if args.tree is not None:
        def log(msg):
            print(msg, flush=True)

        mj, ligand, db = v2_phylo_worker.setup(entry, log)
        phy = v2_phylo_worker.generate_tree(entry, args.tree, mj, ligand, db, log)
        path = args.out / v2_phylo_worker.dataset_name(entry) / f"tree_{args.tree:03d}.json"
        write_auspice_json(phy, path)
        print(f"wrote {path} ({len(phy.nodes)} nodes, {phy.metadata['n_tips']} tips, "
              f"{time.perf_counter() - t0:.0f}s)")
        return

    traj_ids = parse_ranges(args.traj)
    released = dict(read_shard(args.against)) if args.against else None
    mj, ligand, db = v2_indep_worker.setup(entry)
    same = different = absent = 0
    for traj_id in traj_ids:
        text = fasta_text(v2_indep_worker.generate_indep(entry, traj_id, mj, ligand, db), traj_id)
        name = f"traj_{traj_id:06d}.fasta"
        if released is None:
            path = args.out / v2_indep_worker.dataset_name(entry) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        elif name not in released:
            absent += 1
        elif released[name] == text:
            same += 1
        else:
            different += 1
            print(f"DIFFERENT: {name}")
    elapsed = time.perf_counter() - t0
    if released is None:
        print(f"wrote {len(traj_ids)} trajectories under {args.out / v2_indep_worker.dataset_name(entry)} "
              f"({elapsed:.0f}s)")
        return
    print(f"{same} identical, {different} different, {absent} not in this shard ({elapsed:.0f}s)")
    if different or not same:
        sys.exit(1)


if __name__ == "__main__":
    main()

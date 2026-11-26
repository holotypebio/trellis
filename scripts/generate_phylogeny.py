"""Generate a single phylogenetic tree and write it to Auspice JSON."""

import argparse
import time
from pathlib import Path

import numpy as np

from trellis.auspice_io import write_auspice_json
from trellis.cache import FitnessCache
from trellis.energy import load_mj_matrix
from trellis.fold_enum import enumerate_conformations
from trellis.genetic_code import translate
from trellis.ligand import create_ligand
from trellis.phylogeny import annotate_extra_fitness, generate_phylogeny
from trellis.sswm import generate_start_sequence


def parse_anchor(value: str) -> tuple[int, int]:
    parts = value.split(",")
    return (int(parts[0]), int(parts[1]))


def main():
    t0 = time.perf_counter()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ligand-sequence", type=str, default="KEMN")
    parser.add_argument("--ligand-anchor", type=parse_anchor, default=(0, -1))
    parser.add_argument("--chain-length", type=int, default=18)
    parser.add_argument("--n-steps", type=int, default=100)
    parser.add_argument("--Ne", type=float, default=50.0)
    parser.add_argument("--beta", type=float, default=0.80)
    parser.add_argument("--psi", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-fitness", type=float, default=0.0)
    parser.add_argument("--min-active", type=int, default=1)
    parser.add_argument("--max-active", type=int, default=70)
    parser.add_argument("--max-nodes", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--start-dna", type=str, default=None,
        help="Fixed root DNA; if omitted, a random functional start is generated",
    )
    parser.add_argument(
        "--additional-ligands", type=str, nargs="+", default=[],
        help="Extra ligand(s) to score each node against, surfaced as "
             "fitness_<LIGAND> colorings (the tree still evolves toward "
             "--ligand-sequence)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Validate a provided start sequence up front, before any expensive work.
    start_dna = None
    if args.start_dna is not None:
        start_dna = args.start_dna.upper()
        expected = 3 * args.chain_length
        if len(start_dna) != expected:
            parser.error(
                f"--start-dna must be {expected} nt for chain-length "
                f"{args.chain_length}, got {len(start_dna)}"
            )
        try:
            start_aa = translate(start_dna)
        except ValueError as e:
            parser.error(f"--start-dna invalid: {e}")
        if "*" in start_aa:
            parser.error("--start-dna translates to a stop codon; root must be stop-free")

    # Build (and thereby validate) additional ligands up front, skipping the
    # target and any duplicates.
    extra_ligands = []
    seen = {args.ligand_sequence}
    for extra_seq in args.additional_ligands:
        if extra_seq in seen:
            continue
        seen.add(extra_seq)
        try:
            extra_ligands.append(create_ligand(extra_seq, anchor=args.ligand_anchor))
        except ValueError as e:
            parser.error(f"--additional-ligands invalid: {e}")

    mj = load_mj_matrix()
    ligand = create_ligand(args.ligand_sequence, anchor=args.ligand_anchor)
    print(f"enumerating conformations for ligand {args.ligand_sequence}...")
    db = enumerate_conformations(args.chain_length, ligand)
    print(f"  {db.n_conformations} conformations")

    rng = np.random.default_rng(args.seed)
    cache = FitnessCache()

    if start_dna is not None:
        print(f"using provided start sequence ({start_dna})")
    else:
        print(f"generating start sequence (min_fitness={args.min_fitness})...")
        start_dna = generate_start_sequence(
            args.chain_length, ligand, mj,
            min_fitness=args.min_fitness,
            temperature=args.temperature,
            rng=rng, db=db,
        )

    def log_progress(depth, n_active, n_nodes, n_tips):
        elapsed = time.perf_counter() - t0
        print(f"  step {depth:3d} | {n_active:4d} active | {n_nodes:5d} nodes | {n_tips:5d} tips | {elapsed:.0f}s", flush=True)

    print(f"generating phylogeny (beta={args.beta}, psi={args.psi})...")
    phy = generate_phylogeny(
        start_dna=start_dna,
        ligand=ligand,
        mj_matrix=mj,
        db=db,
        n_steps=args.n_steps,
        Ne=args.Ne,
        beta=args.beta,
        psi=args.psi,
        temperature=args.temperature,
        min_active_lineages=args.min_active,
        max_active_lineages=args.max_active,
        max_total_nodes=args.max_nodes,
        rng=rng,
        fitness_cache=cache,
        progress_callback=log_progress,
    )

    n_tips = phy.metadata["n_tips"]
    print(f"tree: {len(phy.nodes)} nodes, {n_tips} tips")

    for extra_ligand in extra_ligands:
        print(f"annotating fitness against ligand {extra_ligand.sequence}...")
        extra_db = enumerate_conformations(args.chain_length, extra_ligand)
        annotate_extra_fitness(
            phy, extra_ligand, mj, temperature=args.temperature, db=extra_db,
        )

    phy.metadata["seed"] = args.seed
    phy.metadata["additional_ligands"] = [lig.sequence for lig in extra_ligands]

    print(f"writing to {args.output}")
    write_auspice_json(phy, args.output)


if __name__ == "__main__":
    main()

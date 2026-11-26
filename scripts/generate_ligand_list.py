"""Generate a deterministic list of unique random 4-mer ligand sequences."""

import argparse
import json

import numpy as np

from trellis.energy import AA_ALPHABET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-ligands", type=int, default=1000)
    parser.add_argument("--ligand-length", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="v2/simple-ligands.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    ligands = []
    seen = set()
    while len(ligands) < args.n_ligands:
        seq = "".join(rng.choice(list(AA_ALPHABET), size=args.ligand_length))
        if seq not in seen:
            seen.add(seq)
            ligands.append(seq)

    with open(args.output, "w") as f:
        json.dump(ligands, f, indent=2)
        f.write("\n")

    print(f"wrote {len(ligands)} ligands to {args.output}")


if __name__ == "__main__":
    main()

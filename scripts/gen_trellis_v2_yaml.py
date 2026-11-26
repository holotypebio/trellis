"""Generate the trajectories-repo config for v2 phylo datasets.

Writes ``../trajectories/defaults/trellis-v2.yaml`` (a config for the
`blab/trajectories <https://github.com/blab/trajectories>`_ workflow) with one ``analysis`` entry per
**seen (``split == "train"``) ligand**, mapping ``trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-phylo`` to its
Nextstrain URL under ``$NEXTSTRAIN_GROUP``'s ``trellis-v2`` namespace. Held-out (``ood_*``) ligands are
not processed. The trajectories Snakemake workflow consumes this to download each Auspice JSON, mark
held-out clades, and build the ``…-q<ID>-phylo/`` outputs.

    python scripts/gen_trellis_v2_yaml.py --manifest v2/parameters.json \
        --out ../trajectories/defaults/trellis-v2.yaml
"""

import argparse
import json

from _env import nextstrain_base

S3_PREFIX = "trellis-trajectories-v2"
SEQ_LENGTH = 54  # 18 aa x 3 nt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="v2/parameters.json")
    p.add_argument("--out", default="../trajectories/defaults/trellis-v2.yaml")
    args = p.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    NEXTSTRAIN_BASE = nextstrain_base()

    lines = [f"s3_prefix: {S3_PREFIX}", "trajectory_mode: forwards", "", "analysis:"]
    n = 0
    for entry in manifest:
        if entry["split"] != "train":
            continue
        name = f"{entry['sequence']}-{entry['shape']}-ne{entry['ne']}-q{entry['id']}"
        lines += [
            f"  trellis-18aa-{name}-phylo:",
            f"    dataset: {NEXTSTRAIN_BASE}/{name}",
            f"    gene: nuc",
            f"    seq_length: {SEQ_LENGTH}",
        ]
        n += 1

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    n_train = sum(1 for e in manifest if e["split"] == "train")
    print(f"wrote {n} phylo analysis entries to {args.out}")
    print(f"  ({n_train} train ligands of {len(manifest)}; ood_* ligands are not processed)")


if __name__ == "__main__":
    main()

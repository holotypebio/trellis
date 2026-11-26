"""AWS Batch worker: generate one v2 phylogeny, upload to S3, exit.

Unified over both ligand families via ``parameters.json``, one Yule-on-SSWM tree per ligand id.
v2 draws one Ne per ligand, so **block == id** and ``ne``/``q`` are READ from the manifest.
Held-out ligands are **not** skipped: every ligand gets a tree, and the entry's ``split``
label (metadata) decides downstream use, not whether to generate. The SSWM proposal is
spectrum-weighted (``q`` by name) under the continuous haploid fixation law.

Index math (spec §8):
    id      = BLOCK_START + AWS_BATCH_JOB_ARRAY_INDEX   # block == ligand id
    tree_id = TREE_ID env (default 0)                   # one child = one (ligand, tree)
Seed: default_rng(SeedSequence([PHYLO_SALT, id, tree_id])) — tree_id keys the seed so a second
tree (tree_id=1) is independent of tree 0 and appends without reseeding it. Trees stack in a
per-ligand directory (mirrors indep), so appends live next to existing trees, not overwrite them:
``trellis-phylogenies-v2/trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-phylo/tree_<NNN>.json``.

``setup`` and ``generate_tree`` are the whole generator; ``scripts/regenerate.py`` calls the same
two functions to rebuild any tree locally, without AWS. The bucket comes from ``$S3_BUCKET``.
"""

import json
import os
import tempfile
import time

import numpy as np

from trellis.auspice_io import write_auspice_json
from trellis.cache import FitnessCache
from trellis.energy import load_mj_matrix
from trellis.fold_enum import enumerate_conformations
from trellis.ligand import create_ligand_from_positions
from trellis.parameters import PHYLO_SALT
from trellis.phylogeny import generate_phylogeny
from trellis.sswm import fixation_probability_haploid, generate_start_sequence

from _env import bucket

MANIFEST_KEY = "trellis-trajectories-v2/parameters.json"
S3_PREFIX = "trellis-phylogenies-v2"

CHAIN_LENGTH = 18
N_STEPS = 100
TEMPERATURE = 1.0
MIN_FITNESS = 0.0


def dataset_name(entry):
    return (f"trellis-{CHAIN_LENGTH}aa-{entry['sequence']}-{entry['shape']}"
            f"-ne{entry['ne']}-q{entry['id']}-phylo")


def setup(entry, log=lambda msg: None):
    """The landscape for one manifest entry: ``(mj, ligand, db)``. Uses no randomness."""
    mj = load_mj_matrix()
    ligand = create_ligand_from_positions(entry["sequence"], tuple(tuple(p) for p in entry["positions"]))
    log("enumerating conformations...")
    db = enumerate_conformations(CHAIN_LENGTH, ligand)
    log(f"  {db.n_conformations} conformations")
    return mj, ligand, db


def generate_tree(entry, tree_id, mj, ligand, db, log=lambda msg: None, progress_callback=None):
    """Tree ``tree_id`` of the ligand in ``entry``, a pure function of ``(entry, tree_id)``."""
    rng = np.random.default_rng(np.random.SeedSequence([PHYLO_SALT, entry["id"], tree_id]))
    cache = FitnessCache()

    log("generating start sequence...")
    start_dna = generate_start_sequence(
        CHAIN_LENGTH, ligand, mj,
        min_fitness=MIN_FITNESS,
        temperature=TEMPERATURE,
        rng=rng,
        db=db,
    )

    log("generating phylogeny...")
    return generate_phylogeny(
        start_dna=start_dna,
        ligand=ligand,
        mj_matrix=mj,
        db=db,
        n_steps=N_STEPS,
        Ne=entry["ne"],
        temperature=TEMPERATURE,
        rng=rng,
        fitness_cache=cache,
        progress_callback=progress_callback,
        mutation_spectrum=entry["mutation_rates"],
        fixation_fn=fixation_probability_haploid,
    )


def main():
    import boto3

    t0 = time.perf_counter()
    BUCKET = bucket()

    block_start = int(os.environ.get("BLOCK_START", "0"))
    array_index = int(os.environ["AWS_BATCH_JOB_ARRAY_INDEX"])
    ligand_id = block_start + array_index
    tree_id = int(os.environ.get("TREE_ID", "0"))

    s3 = boto3.client("s3")
    try:
        s3.download_file(BUCKET, MANIFEST_KEY, "/tmp/parameters.json")
    except s3.exceptions.ClientError:
        raise SystemExit(
            f"manifest not found at s3://{BUCKET}/{MANIFEST_KEY}; run v2_indep_submit.py first "
            "(it uploads parameters.json), or upload the manifest before the phylo run"
        )
    with open("/tmp/parameters.json") as f:
        params = json.load(f)

    if ligand_id >= len(params):
        print(f"id {ligand_id} >= {len(params)}, nothing to do")
        return

    entry = params[ligand_id]
    assert entry["id"] == ligand_id, f"manifest id {entry['id']} != {ligand_id} (order corrupted)"
    s3_key = f"{S3_PREFIX}/{dataset_name(entry)}/tree_{tree_id:03d}.json"
    print(f"id {ligand_id}:{entry['sequence']}-{entry['shape']} | ne {entry['ne']} | tree {tree_id} | "
          f"split {entry['split']} | output {s3_key}")

    try:
        s3.head_object(Bucket=BUCKET, Key=s3_key)
        print("already exists on S3, skipping")
        return
    except s3.exceptions.ClientError:
        pass

    def log(msg):
        print(msg, flush=True)

    def log_progress(depth, n_active, n_nodes, n_tips):
        elapsed = time.perf_counter() - t0
        print(f"  step {depth:3d} | {n_active:4d} active | {n_nodes:5d} nodes | "
              f"{n_tips:5d} tips | {elapsed:.0f}s", flush=True)

    mj, ligand, db = setup(entry, log)
    phy = generate_tree(entry, tree_id, mj, ligand, db, log, log_progress)

    n_tips = phy.metadata["n_tips"]
    print(f"tree: {len(phy.nodes)} nodes, {n_tips} tips", flush=True)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        local_path = f.name
    write_auspice_json(phy, local_path)
    s3.upload_file(local_path, BUCKET, s3_key)
    os.unlink(local_path)

    elapsed = time.perf_counter() - t0
    print(f"done | {elapsed:.0f}s | uploaded {s3_key}")


if __name__ == "__main__":
    main()

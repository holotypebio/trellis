"""AWS Batch worker: generate one v2 indep trajectory, upload to S3, exit.

Unified over both ligand families (simple + complex) via the single ``parameters.json``
manifest. v2 draws **one Ne per ligand**, so a block of 1000 trajectories is one ligand
(**block == id**): ``ne`` and the mutation spectrum ``q`` are READ from
the manifest entry, never derived from a count (the additivity invariant, spec §3). The SSWM
proposal is spectrum-weighted (``q`` by name) under the continuous haploid fixation law.

Index math (spec §8):
    g        = BLOCK_START*1000 + AWS_BATCH_JOB_ARRAY_INDEX   # global child
    id       = g // 1000                                       # block == ligand id
    traj_id  = g %  1000                                       # 0..999
Seed: default_rng(SeedSequence([INDEP_SALT, id, traj_id]))  — direct index-keyed, no spawn, so
appending trajectory 1000+ never disturbs 0..999. Output prefix carries the id:
``trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-indep``.

``setup`` and ``generate_indep`` are the whole generator; ``scripts/regenerate.py`` calls the same
two functions to rebuild any trajectory locally, without AWS. The bucket comes from ``$S3_BUCKET``.
"""

import json
import os
import tempfile
import time

import numpy as np

from trellis.energy import load_mj_matrix
from trellis.fold_enum import enumerate_conformations
from trellis.ligand import create_ligand_from_positions
from trellis.parameters import INDEP_SALT
from trellis.sswm import (
    fixation_probability_haploid,
    generate_start_sequence,
    generate_trajectory,
)
from trellis.trajectory_io import write_trajectory_fasta

from _env import bucket

MANIFEST_KEY = "trellis-trajectories-v2/parameters.json"
S3_PREFIX = "trellis-trajectories-v2"

CHAIN_LENGTH = 18
N_STEPS = 100
TEMPERATURE = 1.0
MIN_FITNESS = 0.0
TRAJECTORIES_PER_BLOCK = 1000


def dataset_name(entry):
    return (f"trellis-{CHAIN_LENGTH}aa-{entry['sequence']}-{entry['shape']}"
            f"-ne{entry['ne']}-q{entry['id']}-indep")


def setup(entry):
    """The landscape for one manifest entry: ``(mj, ligand, db)``. Uses no randomness."""
    mj = load_mj_matrix()
    ligand = create_ligand_from_positions(entry["sequence"], tuple(tuple(p) for p in entry["positions"]))
    db = enumerate_conformations(CHAIN_LENGTH, ligand)
    return mj, ligand, db


def generate_indep(entry, traj_id, mj, ligand, db):
    """Trajectory ``traj_id`` of the ligand in ``entry``, a pure function of ``(entry, traj_id)``."""
    rng = np.random.default_rng(np.random.SeedSequence([INDEP_SALT, entry["id"], traj_id]))

    start_dna = generate_start_sequence(
        CHAIN_LENGTH, ligand, mj,
        min_fitness=MIN_FITNESS,
        temperature=TEMPERATURE,
        rng=rng,
        db=db,
    )
    return generate_trajectory(
        start_dna, ligand, mj,
        n_steps=N_STEPS,
        Ne=entry["ne"],
        temperature=TEMPERATURE,
        rng=rng,
        db=db,
        mutation_spectrum=entry["mutation_rates"],
        fixation_fn=fixation_probability_haploid,
    )


def main():
    import boto3

    t0 = time.perf_counter()
    BUCKET = bucket()

    block_start = int(os.environ["BLOCK_START"])
    combined_index = int(os.environ["AWS_BATCH_JOB_ARRAY_INDEX"])
    g = block_start * TRAJECTORIES_PER_BLOCK + combined_index
    ligand_id = g // TRAJECTORIES_PER_BLOCK
    traj_id = g % TRAJECTORIES_PER_BLOCK

    s3 = boto3.client("s3")
    s3.download_file(BUCKET, MANIFEST_KEY, "/tmp/parameters.json")
    with open("/tmp/parameters.json") as f:
        params = json.load(f)

    if ligand_id >= len(params):
        print(f"id {ligand_id} >= {len(params)}, nothing to do")
        return

    entry = params[ligand_id]
    assert entry["id"] == ligand_id, f"manifest id {entry['id']} != {ligand_id} (order corrupted)"
    s3_key = f"{S3_PREFIX}/{dataset_name(entry)}/traj_{traj_id:06d}.fasta"
    print(f"id {ligand_id}:{entry['sequence']}-{entry['shape']} | ne {entry['ne']} | trajectory {traj_id}")

    try:
        s3.head_object(Bucket=BUCKET, Key=s3_key)
        print("already exists on S3, skipping")
        return
    except s3.exceptions.ClientError:
        pass

    mj, ligand, db = setup(entry)
    traj = generate_indep(entry, traj_id, mj, ligand, db)

    with tempfile.NamedTemporaryFile(suffix=".fasta", delete=False) as f:
        local_path = f.name
    write_trajectory_fasta(traj, local_path, str(traj_id))
    s3.upload_file(local_path, BUCKET, s3_key)
    os.unlink(local_path)

    elapsed = time.perf_counter() - t0
    print(f"done | {elapsed:.0f}s | uploaded {s3_key}")


if __name__ == "__main__":
    main()

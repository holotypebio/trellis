"""Submit v2 indep array jobs to AWS Batch (spot).

v2 draws one Ne per ligand, so work is one block of 1000 trajectories **per ligand id**
(``block == id``); no Ne axis. Arrays cover <=10 consecutive ids (<=10,000 children).
Uploads ``parameters.json`` as the single manifest at submit time (the workers read it as
the one source of truth; the ``q<id>`` directory name joins each dataset back to its entry).
The bucket comes from ``$S3_BUCKET`` and is passed to the workers in the job environment.
"""

import argparse
import json
import time

import boto3

from _env import bucket

S3_PREFIX = "trellis-trajectories-v2"
MANIFEST_KEY = f"{S3_PREFIX}/parameters.json"
CHAIN_LENGTH = 18
BLOCKS_PER_ARRAY = 10          # <= 10,000 children/array
TRAJECTORIES_PER_BLOCK = 1000


def parse_ranges(spec, n):
    """Parse '0-9,125' (or 'all') into a sorted unique id list over [0,n)."""
    if spec.strip() == "all":
        return list(range(n))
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
    bad = [i for i in out if i < 0 or i >= n]
    if bad:
        raise SystemExit(f"id out of range [0,{n}): {sorted(bad)[:5]}")
    return sorted(out)


def contiguous_batches(indices):
    """Split into (start, count) runs of <=BLOCKS_PER_ARRAY consecutive ids."""
    batches, i = [], 0
    while i < len(indices):
        start, run = indices[i], 1
        while (i + run < len(indices) and indices[i + run] == start + run
               and run < BLOCKS_PER_ARRAY):
            run += 1
        batches.append((start, run))
        i += run
    return batches


def dataset_name(entry):
    return (f"trellis-{CHAIN_LENGTH}aa-{entry['sequence']}-{entry['shape']}-"
            f"ne{entry['ne']}-q{entry['id']}-indep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="v2/parameters.json")
    parser.add_argument("--ids", default="all",
                        help="ligand ids to run (block == id), e.g. '0-9,500'; 'all' for the full run.")
    parser.add_argument("--job-definition", default="trellis-v2-indep")
    parser.add_argument("--job-queue", default="trellis-queue",
                        help="trellis-queue (spot) for the v2 indep run.")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-manifest-upload", action="store_true")
    args = parser.parse_args()

    with open(args.manifest) as f:
        params = json.load(f)
    n = len(params)
    for i, e in enumerate(params):
        if e["id"] != i:
            raise SystemExit(f"manifest not id-ordered at index {i} (id={e['id']}); block==id requires it")

    ids = parse_ranges(args.ids, n)
    batches = contiguous_batches(ids)
    total_children = len(ids) * TRAJECTORIES_PER_BLOCK
    print(f"{len(ids)} ids -> {len(batches)} arrays, {total_children:,} children (queue={args.job_queue})")
    for start, count in batches:
        names = ", ".join(dataset_name(params[start + j]).replace(
            f"trellis-{CHAIN_LENGTH}aa-", "").replace("-indep", "") for j in range(count))
        print(f"  ids {start}-{start+count-1}: {names}")

    if args.dry_run:
        print("\ndry run complete (nothing submitted, nothing uploaded)")
        return

    BUCKET = bucket()
    s3 = boto3.client("s3")
    if not args.skip_manifest_upload:
        s3.upload_file(args.manifest, BUCKET, MANIFEST_KEY)
        print(f"uploaded manifest -> s3://{BUCKET}/{MANIFEST_KEY}")

    batch_client = boto3.client("batch", region_name=args.region)
    submitted = 0
    for start, count in batches:
        batch_client.submit_job(
            jobName=f"trellis-v2-indep-id{start:04d}-{start+count-1:04d}",
            jobDefinition=args.job_definition,
            jobQueue=args.job_queue,
            arrayProperties={"size": count * TRAJECTORIES_PER_BLOCK},
            containerOverrides={"environment": [
                {"name": "BLOCK_START", "value": str(start)},
                {"name": "S3_BUCKET", "value": BUCKET},
            ]},
        )
        submitted += 1
        if submitted % 10 == 0:
            print(f"  submitted {submitted}/{len(batches)}")
            time.sleep(0.5)

    print(f"\nsubmitted {submitted} array jobs ({total_children:,} total children)")


if __name__ == "__main__":
    main()

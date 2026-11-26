"""Submit v2 phylogeny array jobs to AWS Batch.

One child = one ligand id = one Yule-on-SSWM tree (``block == id``; no Ne axis). v2 generates
**all** ligands' trees — there is no holdout skip; ``split`` is metadata only. Use ``--job-queue``
for the two-pass strategy: on-demand by default (trees are long-running and interruption-sensitive),
spot if you accept partial completion + idempotent ``head_object`` refill. Assumes the v2 indep
submitter already uploaded ``parameters.json``. The bucket comes from ``$S3_BUCKET`` and is passed
to the workers in the job environment.
"""

import argparse
import json
import time

import boto3

from _env import bucket

MANIFEST_KEY = "trellis-trajectories-v2/parameters.json"
MAX_ARRAY = 10000


def parse_ranges(spec, n):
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


def contiguous_runs(indices):
    runs, i = [], 0
    while i < len(indices):
        start, run = indices[i], 1
        while i + run < len(indices) and indices[i + run] == start + run and run < MAX_ARRAY:
            run += 1
        runs.append((start, run))
        i += run
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="v2/parameters.json")
    parser.add_argument("--ids", default="all",
                        help="ligand ids to run (block == id); 'all' for the full run.")
    parser.add_argument("--job-definition", default="trellis-v2-phylo")
    parser.add_argument("--job-queue", default="trellis-ondemand-queue",
                        help="trellis-ondemand-queue (on-demand) or trellis-queue (spot).")
    parser.add_argument("--tree-id", type=int, default=0,
                        help="tree index per ligand; 0 is the first tree, use 1,2,... to APPEND more "
                             "trees later (independent seed, stored alongside as tree_<NNN>.json).")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.manifest) as f:
        params = json.load(f)
    n = len(params)
    for i, e in enumerate(params):
        if e["id"] != i:
            raise SystemExit(f"manifest not id-ordered at index {i} (id={e['id']}); block==id requires it")

    ids = parse_ranges(args.ids, n)
    runs = contiguous_runs(ids)
    print(f"{len(ids)} ids over {len(runs)} array(s); all generate (no holdout skip) "
          f"(queue={args.job_queue}, tree_id={args.tree_id})")
    for start, count in runs:
        print(f"  array: BLOCK_START={start} size={count} (ids {start}-{start+count-1})")

    if args.dry_run:
        print("\ndry run complete (nothing submitted)")
        return

    for _, count in runs:
        if count < 2:
            raise SystemExit(
                f"refusing array of size {count}; AWS Batch size-1 arrays don't set "
                "AWS_BATCH_JOB_ARRAY_INDEX (widen the --ids range; head_object skips finished trees)"
            )

    BUCKET = bucket()
    batch_client = boto3.client("batch", region_name=args.region)
    submitted = 0
    for start, count in runs:
        batch_client.submit_job(
            jobName=f"trellis-v2-phylo-t{args.tree_id}-id{start:04d}-{start+count-1:04d}",
            jobDefinition=args.job_definition,
            jobQueue=args.job_queue,
            arrayProperties={"size": count},
            containerOverrides={"environment": [
                {"name": "BLOCK_START", "value": str(start)},
                {"name": "TREE_ID", "value": str(args.tree_id)},
                {"name": "S3_BUCKET", "value": BUCKET},
            ]},
        )
        submitted += 1
        if submitted % 10 == 0:
            time.sleep(0.5)
    print(f"\nsubmitted {submitted} array job(s) covering {len(ids)} ids")


if __name__ == "__main__":
    main()

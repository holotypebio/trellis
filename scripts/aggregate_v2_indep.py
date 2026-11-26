"""Aggregate v2 indep FASTAs from S3 into per-ligand train/test shards.

v2 is block==id (one Ne per ligand). Single pass per ligand: list the per-trajectory FASTAs under
``trellis-trajectories-v2/trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-indep/``, apply a train/test split,
and upload ``forwards-train-000.tar.zst`` / ``forwards-test-000.tar.zst`` back under the same prefix.

The split is two-way train/test, using the committed per-ligand ``split`` field in
parameters.json as the holdout: ``train`` ligands split 95/5 with a per-ligand seed; ``ood_val`` /
``ood_test`` ligands send all their trajectories to test. Deterministic. The bucket comes from
``$S3_BUCKET`` (or ``--bucket``).
"""

import argparse
import json
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import numpy as np
from botocore.config import Config

from _env import bucket
from shards import list_fasta_keys, download_fasta, write_shards

S3_PREFIX = "trellis-trajectories-v2"
CHAIN_LENGTH = 18
TRAJECTORIES_PER_BLOCK = 1000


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
    return sorted(i for i in out if 0 <= i < n)


def dataset_name(entry):
    return (f"trellis-{CHAIN_LENGTH}aa-{entry['sequence']}-{entry['shape']}"
            f"-ne{entry['ne']}-q{entry['id']}-indep")


def _report_line(fastas):
    n_frames, tip_direct = [], []
    for _, content in fastas:
        headers = [ln for ln in content.splitlines() if ln.startswith(">")]
        n_frames.append(len(headers))
        tip_direct.append(int(headers[-1].split("|")[2]))
    nf, td = np.array(n_frames), np.array(tip_direct)
    return (f"frames {nf.min()}-{nf.max()} (med {int(np.median(nf))}); "
            f"tip direct-hamming med {int(np.median(td))} [{td.min()}-{td.max()}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="v2/parameters.json")
    parser.add_argument("--ids", default="all", help="Ligand ids to aggregate (block == id).")
    parser.add_argument("--bucket", default=None, help="default: $S3_BUCKET")
    parser.add_argument("--prefix", default=S3_PREFIX)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip blocks whose forwards-test shard already exists (resume).")
    args = parser.parse_args()

    args.bucket = args.bucket or bucket()
    with open(args.manifest) as f:
        manifest = json.load(f)
    n_lig = len(manifest)
    ids = parse_ranges(args.ids, n_lig)

    s3 = boto3.client("s3", config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))
    uploaded = failed = skipped = 0
    for lig_id in ids:
        entry = manifest[lig_id]
        assert entry["id"] == lig_id, f"manifest id {entry['id']} != {lig_id} (order corrupted)"
        block_index = lig_id
        is_holdout = entry["split"] != "train"
        dataset = dataset_name(entry)
        try:
            if args.skip_existing and not args.dry_run:
                shard_key = f"{args.prefix}/{dataset}/forwards-test-000.tar.zst"
                try:
                    s3.head_object(Bucket=args.bucket, Key=shard_key)
                    skipped += 1
                    continue
                except s3.exceptions.ClientError:
                    pass
            keys = [k for k in list_fasta_keys(s3, args.bucket, f"{args.prefix}/{dataset}/")
                    if k.split("/")[-1].startswith("traj_")]
            tag = f"HOLDOUT:{entry['split']}" if is_holdout else "split"
            if len(keys) != TRAJECTORIES_PER_BLOCK:
                print(f"[{block_index}] {dataset}: {len(keys)}/{TRAJECTORIES_PER_BLOCK} — INCOMPLETE ({tag})")
            if not keys:
                continue

            if args.dry_run and not args.report:
                print(f"[{block_index}] {dataset}: {len(keys)} present ({tag})")
                continue

            fastas = []
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(download_fasta, s3, args.bucket, k) for k in keys]
                for fut in as_completed(futs):
                    fastas.append(fut.result())
            fastas.sort(key=lambda x: x[0])

            if is_holdout:
                train_fastas, test_fastas = [], fastas
            else:
                split_rng = np.random.default_rng(args.split_seed + block_index)
                perm = split_rng.permutation(len(fastas))
                n_test = max(1, int(len(fastas) * args.test_fraction))
                test_set = set(perm[:n_test].tolist())
                train_fastas = [f for i, f in enumerate(fastas) if i not in test_set]
                test_fastas = [f for i, f in enumerate(fastas) if i in test_set]

            report = f" | {_report_line(fastas)}" if args.report else ""
            if args.dry_run:
                print(f"[{block_index}] {dataset}: {len(train_fastas)} train, "
                      f"{len(test_fastas)} test ({tag}){report}")
                continue

            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                for split, group in (("train", train_fastas), ("test", test_fastas)):
                    if not group:
                        continue
                    for p in write_shards(group, tmp_dir, len(group), split):
                        s3.upload_file(str(p), args.bucket, f"{args.prefix}/{dataset}/{p.name}")
            uploaded += 1
            print(f"[{block_index}] {dataset}: {len(train_fastas)} train, "
                  f"{len(test_fastas)} test ({tag}){report}")
        except Exception as e:
            failed += 1
            print(f"[{block_index}] {dataset}: ERROR {type(e).__name__}: {e}")

    if not args.dry_run:
        print(f"\nuploaded shards for {uploaded} blocks; skipped {skipped}; failed {failed}")


if __name__ == "__main__":
    main()

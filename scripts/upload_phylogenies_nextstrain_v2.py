"""Publish v2 Auspice JSON trees to a Nextstrain group.

Each tree is uploaded with ``nextstrain remote upload`` to
``https://nextstrain.org/groups/$NEXTSTRAIN_GROUP/trellis-v2/18aa/<SEQ>-<SHAPE>-ne<NE>-q<ID>``; ``q<ID>`` keeps
every dataset name unique. Two sources:

- default: each ligand's generated tree, from
  ``s3://$S3_BUCKET/trellis-phylogenies-v2/trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-phylo/tree_000.json``;
- ``--from-dir DIR``: local files ``DIR/trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-phylo/auspice.json`` (the layout
  of the public release, whose trees carry the train/test clade labels).

``--split train`` restricts to the 950 ligands with labeled trees.

Prereqs (run once, in whatever environment runs this):
    nextstrain login https://nextstrain.org      # needs membership of $NEXTSTRAIN_GROUP

Idempotent-ish: re-uploading overwrites. Use ``--dry-run`` to print the commands only.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from _env import bucket, nextstrain_base

PHYLO_PREFIX = "trellis-phylogenies-v2"
CHAIN_LENGTH = 18
TREE_ID = 0


def blocks(manifest, base, split=None):
    for entry in manifest:
        if split and entry["split"] != split:
            continue
        name = f"{entry['sequence']}-{entry['shape']}-ne{entry['ne']}-q{entry['id']}"
        yield f"trellis-{CHAIN_LENGTH}aa-{name}-phylo", f"{base}/{name}"


def upload(url, path):
    r = subprocess.run(["nextstrain", "remote", "upload", url, str(path)], capture_output=True, text=True)
    if r.returncode == 0:
        print(f"  uploaded {url}")
        return True
    print(f"  FAILED {url}: {r.stderr.strip().splitlines()[-1] if r.stderr else r.returncode}")
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="v2/parameters.json")
    p.add_argument("--from-dir", type=Path, default=None,
                   help="upload local <dir>/<dataset>-phylo/auspice.json files instead of the S3 trees")
    p.add_argument("--split", default=None, help="only ligands with this split (e.g. train)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="Only the first N (for a smoke).")
    args = p.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    base = nextstrain_base()
    items = list(blocks(manifest, base, args.split))
    if args.limit:
        items = items[:args.limit]
    print(f"{len(items)} Auspice JSONs to publish -> {base}/<name>")

    uploaded = missing = failed = 0
    if args.from_dir:
        for dataset, url in items:
            path = args.from_dir / dataset / "auspice.json"
            if args.dry_run:
                print(f"  nextstrain remote upload {url} {path}")
            elif not path.exists():
                print(f"  MISSING locally, skip: {path}")
                missing += 1
            elif upload(url, path):
                uploaded += 1
            else:
                failed += 1
    else:
        import boto3

        BUCKET = bucket()
        s3 = boto3.client("s3")
        for dataset, url in items:
            key = f"{PHYLO_PREFIX}/{dataset}/tree_{TREE_ID:03d}.json"
            if args.dry_run:
                print(f"  nextstrain remote upload {url} s3://{BUCKET}/{key}")
                continue
            try:
                s3.head_object(Bucket=BUCKET, Key=key)
            except s3.exceptions.ClientError:
                print(f"  MISSING on S3, skip: {key}")
                missing += 1
                continue
            with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
                s3.download_file(BUCKET, key, tmp.name)
                ok = upload(url, tmp.name)
            uploaded += ok
            failed += not ok

    if not args.dry_run:
        print(f"\nuploaded {uploaded}; missing {missing}; failed {failed}")


if __name__ == "__main__":
    main()

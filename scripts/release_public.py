"""Cut the public release of the v2 corpus from a full copy of it.

The release is the part of v2 that downstream analyses read (see DATA-V2.md, "Public release"):

- ``parameters.json``;
- every ``train`` ligand: its test shard and labeled tree unchanged, and its train shard reduced to the first
  ``--n-train-walks`` trajectories in member order (the lowest trajectory indices that were not drawn into test);
- every ``ood_val`` / ``ood_test`` ligand: its test shard unchanged.

Steps, each resumable:

1. mirror the source objects from ``s3://$S3_BUCKET/<src-prefix>/`` into ``<work>/src/`` and, with ``--expect``,
   check them against existing checksum lists (``shasum -a 256`` format, paths relative to the prefix);
2. build ``<work>/release/``: copies, plus the reduced train shards (a reduced shard's members are asserted to be
   the source shard's first N, byte for byte);
3. write the release's checksum list (``--out``, default ``v2/release.sha256``);
4. with ``--upload``, copy ``<work>/release/`` to ``--dest``, recording each object's sha256 as S3 metadata, and
   confirm every remote object reports the checksum in the list.

    python scripts/release_public.py --work release-work --dest s3://my-public-bucket/trellis/upstream           # dry
    python scripts/release_public.py --work release-work --dest s3://my-public-bucket/trellis/upstream --upload

Needs the AWS CLI with credentials that can read the source bucket and, for ``--upload``, write the destination.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _env import bucket
from shards import read_shard, write_shards

CHAIN_LENGTH = 18


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset(entry, kind):
    return (f"trellis-{CHAIN_LENGTH}aa-{entry['sequence']}-{entry['shape']}"
            f"-ne{entry['ne']}-q{entry['id']}-{kind}")


def plan(manifest):
    """The release's objects as ``(relative path, how)``; how is 'copy' or 'reduce'."""
    out = [("parameters.json", "copy")]
    for entry in manifest:
        indep = dataset(entry, "indep")
        if entry["split"] == "train":
            out += [(f"{indep}/forwards-train-000.tar.zst", "reduce"),
                    (f"{indep}/forwards-test-000.tar.zst", "copy"),
                    (f"{dataset(entry, 'phylo')}/auspice.json", "copy")]
        else:
            out.append((f"{indep}/forwards-test-000.tar.zst", "copy"))
    return out


def read_checksums(path):
    want = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            want[rel.strip()] = digest
    return want


def reduce_shard(src, dest, n):
    """Write the first ``n`` trajectories (member order) of train shard ``src`` to ``dest``."""
    members = sorted(read_shard(src))
    if len(members) < n:
        raise SystemExit(f"{src}: {len(members)} trajectories, fewer than {n}")
    (path,) = write_shards(members[:n], dest.parent, n, "train")
    assert path == dest, (path, dest)
    assert read_shard(dest) == members[:n], f"{dest}: round trip differs from the source's first {n}"


def remote_sha(url):
    """The sha256 recorded in an S3 object's metadata, or None."""
    b, key = url[len("s3://"):].split("/", 1)
    r = subprocess.run(["aws", "s3api", "head-object", "--bucket", b, "--key", key],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return json.loads(r.stdout).get("Metadata", {}).get("sha256")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="v2/parameters.json")
    p.add_argument("--src-prefix", default="trellis-trajectories-v2")
    p.add_argument("--dest", required=True, help="s3://bucket/prefix of the release")
    p.add_argument("--work", type=Path, required=True, help="local working directory (src/ and release/)")
    p.add_argument("--n-train-walks", type=int, default=100)
    p.add_argument("--expect", action="append", default=[],
                   help="checksum list the mirrored source objects must match (repeatable)")
    p.add_argument("--out", type=Path, default=Path("v2/release.sha256"))
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--upload", action="store_true", help="copy the release to --dest (default: stop before)")
    args = p.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    objects = plan(manifest)
    src_root, rel_root = args.work / "src", args.work / "release"
    src_url = f"s3://{bucket()}/{args.src_prefix}"
    print(f"{len(objects)} objects; {sum(how == 'reduce' for _, how in objects)} train shards to reduce "
          f"to {args.n_train_walks} trajectories")

    # 1. mirror
    def fetch(rel):
        dest = src_root / rel
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"{src_url}/{rel}", str(tmp)], check=True)
        tmp.rename(dest)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(fetch, [rel for rel, _ in objects]))
    if sha256(src_root / "parameters.json") != sha256(args.manifest):
        raise SystemExit(f"{src_url}/parameters.json differs from {args.manifest}")
    print(f"mirrored {len(objects)} source objects under {src_root}")

    with ThreadPoolExecutor(args.jobs) as pool:
        src_sha = dict(zip((rel for rel, _ in objects), pool.map(lambda o: sha256(src_root / o[0]), objects)))
    for path in args.expect:
        want = read_checksums(path)
        checked = [rel for rel in src_sha if rel in want]
        bad = [rel for rel in checked if want[rel] != src_sha[rel]]
        if bad:
            raise SystemExit(f"{len(bad)} source object(s) do not match {path}: {bad[:5]}")
        print(f"source matches {path} ({len(checked)} objects)")

    # 2. build
    for rel, how in objects:
        dest = rel_root / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if how == "copy":
            shutil.copyfile(src_root / rel, dest)
        else:
            reduce_shard(src_root / rel, dest, args.n_train_walks)
    with ThreadPoolExecutor(args.jobs) as pool:
        rel_sha = dict(zip((rel for rel, _ in objects), pool.map(lambda o: sha256(rel_root / o[0]), objects)))
    for rel, how in objects:
        assert (rel_sha[rel] == src_sha[rel]) == (how == "copy"), f"{rel}: unexpected checksum relation to source"

    # 3. checksum list
    args.out.write_text("".join(f"{rel_sha[rel]}  {rel}\n" for rel in sorted(rel_sha)))
    size = sum((rel_root / rel).stat().st_size for rel, _ in objects)
    print(f"built {rel_root} ({size / 1e6:.0f} MB); wrote {args.out}")

    if not args.upload:
        print("not uploaded (pass --upload)")
        return

    # 4. upload
    dest_url = args.dest.rstrip("/")

    def push(rel):
        url = f"{dest_url}/{rel}"
        if remote_sha(url) == rel_sha[rel]:
            return "unchanged"
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", str(rel_root / rel), url,
                        "--metadata", f"sha256={rel_sha[rel]}"], check=True)
        return "uploaded"

    with ThreadPoolExecutor(args.jobs) as pool:
        status = list(pool.map(push, sorted(rel_sha)))
    print(f"{status.count('uploaded')} uploaded, {status.count('unchanged')} unchanged -> {dest_url}")

    with ThreadPoolExecutor(args.jobs) as pool:
        remote = dict(zip(sorted(rel_sha), pool.map(lambda rel: remote_sha(f"{dest_url}/{rel}"), sorted(rel_sha))))
    bad = [rel for rel in remote if remote[rel] != rel_sha[rel]]
    if bad:
        sys.exit(f"{len(bad)} remote object(s) do not report the listed checksum: {bad[:5]}")
    print(f"verified {len(remote)} remote objects against {args.out}")


if __name__ == "__main__":
    main()

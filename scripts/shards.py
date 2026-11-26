"""Trajectory shards: ``forwards-<split>-NNN.tar.zst`` archives of per-trajectory FASTAs.

A shard is a zstd-compressed tar whose members are ``traj_NNNNNN.fasta`` files in sorted order. Members carry no
filesystem metadata (mtime 0, uid/gid 0, no user name), so the same FASTAs always give the same tar bytes.
"""

import io
import tarfile

import zstandard as zstd


def list_fasta_keys(s3, bucket: str, prefix: str) -> list[str]:
    keys = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".fasta"):
                keys.append(obj["Key"])
    return keys


def download_fasta(s3_client, bucket: str, key: str) -> tuple[str, str]:
    """Download a FASTA from S3, return (filename, content)."""
    obj = s3_client.get_object(Bucket=bucket, Key=key)
    text = obj["Body"].read().decode()
    filename = key.split("/")[-1]
    return filename, text


def write_shards(fastas, output_dir, max_per_shard, split):
    """Write list of (filename, content) into tar.zst shards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = []

    for shard_idx in range(0, len(fastas), max_per_shard):
        chunk = fastas[shard_idx : shard_idx + max_per_shard]
        shard_num = shard_idx // max_per_shard
        shard_name = f"forwards-{split}-{shard_num:03d}.tar.zst"
        shard_path = output_dir / shard_name

        cctx = zstd.ZstdCompressor()
        with open(shard_path, "wb") as fh:
            with cctx.stream_writer(fh) as zst_writer:
                with tarfile.open(mode="w|", fileobj=zst_writer) as tar:
                    for filename, content in chunk:
                        data = content.encode()
                        info = tarfile.TarInfo(name=filename)
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))

        shard_paths.append(shard_path)

    return shard_paths


def read_shard(shard_path):
    """Read a tar.zst shard, returning list of (filename, content) tuples."""
    fastas = []
    dctx = zstd.ZstdDecompressor()
    with open(shard_path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(mode="r|", fileobj=reader) as tar:
                for member in tar:
                    f = tar.extractfile(member)
                    if f:
                        fastas.append((member.name, f.read().decode()))
    return fastas

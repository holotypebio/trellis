"""Where a corpus lives. Nothing here has a default: point the scripts at your own bucket and Nextstrain group.

    export S3_BUCKET=my-bucket                 # the bucket the Batch workers write to
    export NEXTSTRAIN_GROUP=my-group           # the Nextstrain group the trees are published to
"""

import os


def bucket() -> str:
    """The S3 bucket holding the corpus, from ``$S3_BUCKET``."""
    name = os.environ.get("S3_BUCKET")
    if not name:
        raise SystemExit("S3_BUCKET is not set: export S3_BUCKET=<the bucket that holds the corpus>")
    return name


def nextstrain_base() -> str:
    """The Nextstrain URL prefix for the v2 trees, from ``$NEXTSTRAIN_GROUP``."""
    group = os.environ.get("NEXTSTRAIN_GROUP")
    if not group:
        raise SystemExit("NEXTSTRAIN_GROUP is not set: export NEXTSTRAIN_GROUP=<your Nextstrain group>")
    return f"https://nextstrain.org/groups/{group}/trellis-v2/18aa"

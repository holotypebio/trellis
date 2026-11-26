# Generating & landing the v2 corpus — playbook

An end-to-end runbook for how the **v2** corpus was generated on AWS Batch and landed as training data
(shards on S3 + trees on Nextstrain). Every phase below was actually run to produce the corpus. Use this to
regenerate it in your own AWS account, to **extend** v2 (more trajectories, more trees, more ligands — all
additive) or as the template for a later corpus.

- **What/where:** the corpus, its schema, and final counts → [DATA-V2.md](DATA-V2.md).
- **Why / design:** the three v2 changes and the additivity invariant →
  [`notes/2026-08-25-trellis-v2-generation-spec.md`](notes/2026-08-25-trellis-v2-generation-spec.md).
- This doc is the **how**.

You do not need AWS to reproduce a part of the corpus: `scripts/regenerate.py` rebuilds any trajectory or
tree on one machine (see the README). Batch is only how a million trajectories get done in a day.

## Pipeline at a glance

```
gen_*ligand* scripts ─► v2/{simple,complex}-ligands.json ─► build_parameters.py ─► v2/parameters.json ─► S3 manifest
        │
        ├─(Batch spot)  v2_indep_submit ─► 1M traj_*.fasta ─► aggregate_v2_indep ─► …-indep/forwards-*.tar.zst
        └─(Batch ondem) v2_phylo_submit ─► 1000 tree_000.json ─► upload_..._nextstrain_v2 ─► nextstrain trellis-v2/
                                                                        │
                                    gen_trellis_v2_yaml ─► trellis-v2.yaml ─► trajectories snakemake ─► …-phylo/auspice.json
```

## Constants & prerequisites

Nothing in the scripts names an account, bucket or group; they come from your environment.

| | |
|---|---|
| AWS account / region | yours (`$ACCOUNT`) / `$REGION` (the scripts default to `us-east-2`; pass `--region`) |
| S3 bucket | `$S3_BUCKET` (required by every script that touches S3; the submitters pass it to the workers) |
| Nextstrain group | `$NEXTSTRAIN_GROUP` (required by the two scripts that build Nextstrain URLs) |
| ECR image | `$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/trellis:latest` |
| Job role | an IAM role the Batch jobs assume, with read/write on `$S3_BUCKET` |
| Compute envs / queues | `trellis-spot` → `trellis-queue` (spot); `trellis-ondemand` → `trellis-ondemand-queue` (on-demand); both `c7a/c8a.medium`, maxvCpus 10000. The queue and job-definition names are script defaults (`--job-queue`, `--job-definition`) |
| Tools | `docker` (buildx), `aws` CLI, `jq`, `nextstrain` CLI, and the [blab/trajectories](https://github.com/blab/trajectories) repo with its `uv` env |

```bash
export ACCOUNT=<your 12-digit account id>
export REGION=us-east-2
export S3_BUCKET=<your bucket>
export NEXTSTRAIN_GROUP=<your group>
export ECR=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/trellis
export IMAGE=$ECR:latest
export JOB_ROLE_ARN=arn:aws:iam::$ACCOUNT:role/<your Batch job role>
```

---

## Phase 0 — Infrastructure (one-time; refresh the image whenever code changes)

### 0a. Build & push the Docker image
The Batch workers run `trellis:latest`. **Build for `linux/amd64`** if your Batch instances are x86 (`c7a`)
and your laptop is arm64: the Dockerfile has no platform pin, so a native build dies with an exec-format
error.

```bash
aws ecr get-login-password --region $REGION \
  | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.$REGION.amazonaws.com
docker buildx build --platform linux/amd64 -t $IMAGE --push .
# verify arch:
docker buildx imagetools inspect $IMAGE | grep -i platform      # -> linux/amd64
```
The Dockerfile bakes a numba warmup so Batch containers don't JIT on every start. **Rebuild + push any
time `trellis/` or `scripts/` changes.**

### 0b. Register the two Batch job definitions
Both are plain container jobs: 1 vCPU, 1500 MiB, the job role above, and the worker script as the command.

```bash
# indep (spot): 1 vCPU / 1500 MiB / retry 10 / 1800s
aws batch register-job-definition --job-definition-name trellis-v2-indep --type container --region $REGION \
  --container-properties "$(jq -nc --arg image "$IMAGE" --arg role "$JOB_ROLE_ARN" '{
     image: $image, jobRoleArn: $role, command: ["python","scripts/v2_indep_worker.py"],
     resourceRequirements: [{type:"VCPU",value:"1"},{type:"MEMORY",value:"1500"}]}')" \
  --retry-strategy attempts=10 --timeout attemptDurationSeconds=1800

# phylo (on-demand): 1 vCPU / 1500 MiB / retry 5 / 43200s (12h)
aws batch register-job-definition --job-definition-name trellis-v2-phylo --type container --region $REGION \
  --container-properties "$(jq -nc --arg image "$IMAGE" --arg role "$JOB_ROLE_ARN" '{
     image: $image, jobRoleArn: $role, command: ["python","scripts/v2_phylo_worker.py"],
     resourceRequirements: [{type:"VCPU",value:"1"},{type:"MEMORY",value:"1500"}]}')" \
  --retry-strategy attempts=5 --timeout attemptDurationSeconds=43200
```
Spot vs on-demand is set by the **queue** the submitter targets, not the job def. The original run cloned
these two definitions from older ones, with the resources, retries and timeouts shown; the from-scratch
commands above are a reconstruction and have not themselves been run. Verify:
```bash
for jd in trellis-v2-indep trellis-v2-phylo; do
  aws batch describe-job-definitions --job-definition-name $jd --status ACTIVE --region $REGION \
    --query 'jobDefinitions[0].{name:jobDefinitionName,rev:revision,image:containerProperties.image,
             command:containerProperties.command,timeout:timeout,retry:retryStrategy.attempts}'; done
```

---

## Phase 1 — Build the manifest (`v2/parameters.json`)

Pure geometry + RNG; no folding. All four outputs are committed, and each command reproduces its file byte
for byte.

```bash
python scripts/generate_ligand_list.py             # 1000 random 4-mers (seed 42)        -> v2/simple-ligands.json
python scripts/gen_complex_ligands_family.py       # 125 length-4 + 125 length-6 (seed 0) -> v2/complex-ligands-family.json
python scripts/gen_complex_ligands_extend.py       # +250 varied length-6 (seed 1)        -> v2/complex-ligands.json
python scripts/build_parameters.py                 # first 500 simple + 500 complex       -> v2/parameters.json
```
`parameters.json` commits per-ligand `q` (12-vector), `ne`, and `split` (950 train / 15 ood_val /
35 ood_test); it is the single source of truth read by every worker (the indep submitter uploads it to
`s3://$S3_BUCKET/trellis-trajectories-v2/parameters.json`).

---

## Phase 2 — Generate independent trajectories (Batch spot)

**Always pilot a few ids first, then the full run.** The submitter uploads the manifest, seeds each unit
`SeedSequence([INDEP_SALT=20260827, id, traj_id])`, is idempotent (`head_object` skip), and names outputs
`…-q<ID>-indep/traj_<NNNNNN>.fasta`.

```bash
# pilot: a canary id, then a spread (simple+complex, train+ood, len-4 FF/LL + len-6)
python scripts/v2_indep_submit.py --ids 0 --dry-run          # inspect the plan
python scripts/v2_indep_submit.py --ids 0                    # canary (1 array x 1000 children)
python scripts/v2_indep_submit.py --ids 2,500,508,625        # simple-ood, complex-FF, complex-LL, len-6

# full run: 1000 ligands x 1000 traj = 1,000,000 (100 arrays x 10,000 children on the SPOT queue)
python scripts/v2_indep_submit.py --ids all
```
Pilot ligands become real corpus data (idempotency skips them in the full run). Monitor + verify:
```bash
# child totals across the v2-indep arrays
IDS=$(for st in RUNNING RUNNABLE STARTING SUBMITTED PENDING SUCCEEDED FAILED; do
  aws batch list-jobs --job-queue trellis-queue --job-status $st --region $REGION \
    --query "jobSummaryList[?starts_with(jobName,'trellis-v2-indep-id')].jobId" --output text; done | tr '\t' '\n' | sort -u)
echo "$IDS" | xargs -n 100 sh -c 'aws batch describe-jobs --jobs "$@" --region $REGION \
  --query "jobs[].arrayProperties.statusSummary" --output json' _ | jq -s 'add | {SUCCEEDED:(map(.SUCCEEDED//0)|add),FAILED:(map(.FAILED//0)|add)}'
# S3: 1000 -indep/ dirs, each with 1000 traj_*.fasta
aws s3 ls s3://$S3_BUCKET/trellis-trajectories-v2/ | grep -c 'q[0-9].*-indep/'
```
**Reproducibility check (do this on the pilot):** re-generate a trajectory locally and byte-compare to
its S3 copy — a byte-match proves the worker used the right seed, `q`, `ne`, and fixation law:
```bash
python scripts/regenerate.py --id 0 --traj 0-2 --out check
aws s3 cp s3://$S3_BUCKET/trellis-trajectories-v2/trellis-18aa-CSQK-FF-ne45-q0-indep/traj_000000.fasta - \
  | cmp - check/trellis-18aa-CSQK-FF-ne45-q0-indep/traj_000000.fasta
```
(Byte-identical across arm64 and amd64 in the original run.)

Result: ~$850, wall time within ~24–36 h, up to ~10k concurrent vCPU; stateless + idempotent + 10 retries
absorb spot interruptions.

---

## Phase 3 — Generate phylogenies (Batch on-demand)

One Yule-on-SSWM tree per ligand, seeded `SeedSequence([PHYLO_SALT=20260828, id, tree_id])`, `tree_id`
from the `TREE_ID` env (default 0). Output is a **per-ligand directory**:
`trellis-phylogenies-v2/…-q<ID>-phylo/tree_<NNN>.json` (so a second tree appends, never overwrites).
The phylo worker reads the manifest the indep submitter uploaded — **run indep submit first**, or upload
`parameters.json` to S3 first.

```bash
# pilot: the size-1 array guard forces CONTIGUOUS pairs (AWS Batch doesn't set the array index for size-1)
python scripts/v2_phylo_submit.py --ids 2-3,508-509 --dry-run
python scripts/v2_phylo_submit.py --ids 2-3,508-509           # 2 arrays x size 2 (simple+complex, train+ood)

# full run: 1 array x 1000 on the ON-DEMAND queue
python scripts/v2_phylo_submit.py --ids all
```
Each tree takes ~2–2.5 h (~5k tips / ~11k nodes). ~$100 for 1000. Verify a completed tree JSON:
```bash
aws s3 ls s3://$S3_BUCKET/trellis-phylogenies-v2/ | grep -c 'q[0-9].*-phylo/'   # -> 1000
# inspect .meta.extensions.trellis: n_steps/Ne/mutation_spectrum/fixation_law/ligand — Ne + the 12 rates
# MUST match parameters.json for that ligand.
```
Held-out (`ood_*`) ligands **do** get trees (no holdout skip); `split` is metadata. For refills, always
resubmit a contiguous range ≥2; `head_object` skips finished trees.

---

## Phase 4 — Publish trees to Nextstrain

One-time: `nextstrain login https://nextstrain.org` (needs membership of `$NEXTSTRAIN_GROUP`). Publishes
the trees under the `trellis-v2` namespace, `q<ID>` keeping dataset names unique. The next phase reads
them from there.

```bash
python scripts/upload_phylogenies_nextstrain_v2.py --dry-run --limit 3    # sanity
python scripts/upload_phylogenies_nextstrain_v2.py                        # all 1000 (~1000 sequential CLI uploads, ~30-80 min)
# verify count; re-upload any transient failures by name:
nextstrain remote list https://nextstrain.org/groups/$NEXTSTRAIN_GROUP/trellis-v2 | grep -c 18aa   # -> 1000
```
(Two of 1000 failed transiently on the real run; diff the remote list against the expected names and
`nextstrain remote upload <url> <local.json>` just those.)

---

## Phase 5 — Generate the trajectories dataset config

```bash
python scripts/gen_trellis_v2_yaml.py        # -> ../trajectories/defaults/trellis-v2.yaml (950 TRAIN ligands)
```
Emits one `analysis` entry per **seen (`split == train`)** ligand (950), mapping
`trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-phylo` to its Nextstrain URL; `s3_prefix: trellis-trajectories-v2`.
The 50 `ood_*` ligands are excluded here.

---

## Phase 6 — Package the independent trajectories into shards

Turn the 1M loose `traj_*.fasta` into `forwards-{train,test}-000.tar.zst` shards. The committed `split` is
the holdout: `train` ligands 95/5, `ood_*` all-to-test. S3→S3, one pass per ligand. **Best run on an EC2
box in the bucket's region** (avoids ~5–6 GB egress); it also runs locally.

```bash
python scripts/aggregate_v2_indep.py --ids 0,2 --dry-run --report     # sanity: train 950/50, ood 0/1000
python scripts/aggregate_v2_indep.py --ids all --skip-existing        # ~1M GETs, ~2000 PUTs
# verify a ligand: train ligand has both shards, ood has only test
aws s3 ls s3://$S3_BUCKET/trellis-trajectories-v2/trellis-18aa-<…>-q<ID>-indep/ | grep forwards
```

---

## Phase 7 — Label the trees and build the phylo shards (trajectories repo)

The [blab/trajectories](https://github.com/blab/trajectories) Snakemake workflow, unchanged: a clade-based
within-tree split, `test_proportion 0.1`, `seed 42`. One-time: `nextstrain login`; `uv sync`.

```bash
cd ../trajectories
nextstrain login https://nextstrain.org       # if not already

# smoke ONE analysis, then the full 950 (upload_granular = per-analysis shards + auspice.json, NO pooling)
uv run snakemake --configfile defaults/trellis-v2.yaml --cores 8 -p upload_granular \
    --config target_analyses='["trellis-18aa-CSQK-FF-ne45-q0-phylo"]'
uv run snakemake --configfile defaults/trellis-v2.yaml --cores 8 -p upload_granular --keep-going
```
This downloads each tree (`nextstrain remote download`), reconstructs alignments, does the split, writes
`…-q<ID>-phylo/{auspice.json, forwards-{train,test}-NNN.tar.zst}` to `trellis-trajectories-v2/`. Gotchas:
a killed run needs `snakemake --unlock` then `--rerun-incomplete` to resume; the pipeline's
`data/`/`results/` are gitignored.

Verify: `aws s3 ls s3://$S3_BUCKET/trellis-trajectories-v2/ | grep -c 'q[0-9].*-phylo/'` → 950.

---

## End-state verification (whole corpus)

```bash
# trellis-trajectories-v2/: 950 -phylo/ dirs + 1000 -indep/ dirs
L=$(aws s3 ls s3://$S3_BUCKET/trellis-trajectories-v2/)
echo "$L" | grep -c 'q[0-9].*-phylo/'      # 950
echo "$L" | grep -c 'q[0-9].*-indep/'      # 1000
# 1000 trees on nextstrain
nextstrain remote list https://nextstrain.org/groups/$NEXTSTRAIN_GROUP/trellis-v2 | grep -c 18aa   # 1000
```

## Costs & timing (actual)

| Phase | Cost | Wall time |
|---|---|---|
| Indep (1M, spot) | ~$850 | ~24–36 h |
| Phylo (1000 trees, on-demand) | ~$100 | few hours (parallel) |
| Nextstrain publish | — | ~30–80 min |
| Indep packaging | ~$0.50 egress (local) | throughput-bound |
| Trajectories pipeline (950) | — | build ~15 min + one batch upload |

## Extending v2 (additivity — no regeneration)

The whole design is append-only. `(q, Ne)` are keyed on `id` alone, and seeds are index-keyed, so:

- **More trajectories per ligand:** `v2_indep_submit.py` with higher `traj_id` indices — trajectory 1000
  is `SeedSequence([INDEP_SALT, id, 1000])`, independent of 0–999; new `traj_001000.fasta` lands beside
  the existing files. (The submitter currently maps `BLOCK_START*1000 + array_index`; bump the block/traj
  math for the new range.)
- **More trees per ligand:** `python scripts/v2_phylo_submit.py --ids <range> --tree-id 1` → seeds
  `[PHYLO_SALT, id, 1]`, writes `…-q<ID>-phylo/tree_001.json` next to `tree_000.json`.
- **More ligands:** append entries to `parameters.json` with new `id`s (draw their own `q`/`Ne`/`split`
  via `build_parameters.py` over a larger family) and run the submitters for the new `id`s only.
  Existing entries' `q`/`Ne`/`split` never move.

## Blueprint for a later corpus

A corpus with different sampling rules is a clean break, not an edit of v2:
1. New salts (`Q/NE/INDEP/PHYLO`) + a version tag in `trellis/parameters.py`, and a new
   `FIXATION_CONVENTION_V3` if the fixation law changes.
2. New S3 prefixes (`trellis-trajectories-v3`, `trellis-phylogenies-v3`) and Nextstrain namespace
   (`trellis-v3/18aa/…`) in the workers/uploader.
3. New Batch job definitions (`trellis-v3-indep`, `trellis-v3-phylo`) pointing at a rebuilt image.
4. Adapt the generation and landing scripts and this playbook.

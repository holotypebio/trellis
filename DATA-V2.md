# Trellis synthetic datasets — v2

> The **v2** corpus is the one this repository generates. It is a clean break from v1, an earlier corpus
> that is not released: it bundles three changes none of which can reuse v1 trajectories — a per-ligand
> random **mutation spectrum** `q` that weights the SSWM proposal, a per-ligand **Ne** draw, and a
> continuous **haploid fixation** law — and is designed for **additivity** (more trajectories, more trees,
> or more ligands is always an append, never a regeneration). The generation scripts write it under
> `s3://$S3_BUCKET/trellis-trajectories-v2/`. Full design:
> [`notes/2026-08-25-trellis-v2-generation-spec.md`](notes/2026-08-25-trellis-v2-generation-spec.md).

## Public release

The part of v2 analyzed in the Pinion paper is public, in the S3 bucket `holotypebio-pinion` (us-east-2),
readable without credentials. It is 2,901 objects, 3.3 GB (the trees are 3.2 GB of that):

```
https://holotypebio-pinion.s3.us-east-2.amazonaws.com/trellis/upstream/     (s3://holotypebio-pinion/trellis/upstream/)
  parameters.json                                           the manifest, identical to v2/parameters.json
  trellis-18aa-<…>-q<ID>-indep/forwards-train-000.tar.zst   950 train ligands: 100 training trajectories
  trellis-18aa-<…>-q<ID>-indep/forwards-test-000.tar.zst    950 train ligands: their 50 test trajectories
                                                            50 ood ligands: all 1000 trajectories
  trellis-18aa-<…>-q<ID>-phylo/auspice.json                 950 train ligands: the labeled tree
```

- **Test shards and labeled trees** are the full corpus's own files, unchanged.
- **Train shards are reduced** from 950 trajectories to the first 100 in member order, which are the 100
  lowest trajectory indices that were not drawn into the ligand's test split:

  ```python
  test = set(np.random.default_rng(id).permutation(1000)[:50].tolist())
  train = [t for t in range(1000) if t not in test]      # the released train shard holds train[:100]
  ```

  Each released member is byte-identical to the member of the full shard.
- **A labeled tree** is the generated tree (`tree_000.json`) with two node attributes added by the
  [blab/trajectories](https://github.com/blab/trajectories) workflow, `train_test` (the held-out clades) and
  `node_id`, and a `train_test` coloring; topology, sequences, mutations and all other attributes are those
  of the generated tree (checked on ten of the 950).
- **Not released:** the other 850 training trajectories of each train ligand, the trees of the 50 ood
  ligands, and the root-to-tip phylo shards. `scripts/regenerate.py` rebuilds any trajectory or tree from
  `v2/parameters.json`; the phylo shards follow from a labeled tree through the trajectories workflow.

`v2/release.sha256` lists the sha256 of every object (`shasum -a 256` format, paths relative to the prefix),
and each object also carries it as S3 metadata (`x-amz-meta-sha256`). The release was cut from the full
corpus by `scripts/release_public.py`.

```bash
d=trellis-18aa-CSQK-FF-ne45-q0
aws s3 cp --no-sign-request --recursive s3://holotypebio-pinion/trellis/upstream/$d-indep/ $d-indep/
grep "$d-indep/" v2/release.sha256 | shasum -a 256 -c

# the released trajectories are what the generator produces
python scripts/regenerate.py --id 0 --traj 0-2 --against $d-indep/forwards-train-000.tar.zst
```

The same 950 labeled trees can be browsed at
`nextstrain.org/groups/holotypebio/trellis-v2/18aa/<SEQ>-<SHAPE>-ne<NE>-q<ID>`, for example
[CSQK-FF-ne45-q0](https://nextstrain.org/groups/holotypebio/trellis-v2/18aa/CSQK-FF-ne45-q0).

## Summary

1000 ligands (500 simple 4-mers + 500 complex bent multi-residue), each with a per-ligand `q` and `Ne`,
across the two structure axes — *independent* walks (`-indep`) and *phylogenetic* trees (`-phylo`). A
**trajectory** is one independent walk or one root-to-tip path; a **frame** is one FASTA record
(54 nt = 18 aa × 3). Indep counts are exact (deterministic); phylo trajectory counts are the measured
tip counts from the pipeline's `results/summary.json`.

| Family | Datasets | Ligands | Train traj | Test traj | Frames | Bases | S3 path |
|---|--:|--:|--:|--:|--:|--:|---|
| Indep | 1000 | 1000 | 902.5K | 97.5K | 101.0M | 5.45B | `…-q<ID>-indep/` |
| Phylo | 950 | 950 | 4.24M | 481.9K | ~244M | ~13.2B | `…-q<ID>-phylo/` |

- **Indep**: every ligand (1000) × 1000 trajectories = 1,000,000. Frames = 101/traj × 54 nt (exact).
- **Phylo**: only the 950 **seen** (`split == train`) ligands are processed into trajectories; the 50
  held-out ligands have trees, but they are not turned into shards (see
  [Train/test split](#traintest-split)). Trees average ~5,017 tips / ~11,263 nodes; frames/bases are
  approximate (measured path depths ≈ 51.7 frames/traj — exact via a shard count).

The shards carry a two-way train/test split (no `val`). The `parameters.json` `split` field commits a
ligand-level `train` / `ood_val` / `ood_test` partition (950 / 15 / 35); consumers decide how to use the
two held-out groups.

## What v2 changes (vs v1)

| | v1 | v2 |
|---|---|---|
| Mutation spectrum | uniform (μ cancels from the proposal) | **per-ligand random 12-vector `q`**, weights the proposal |
| Neutral fixation branch | diploid `s=0 → 1/(2Ne)` (discontinuous) | **continuous haploid** `s=0 → 1/Ne` (`fixation_probability_haploid`) |
| Ne | grid `{5,10,20,50}` (complex) / fixed 50 (simple) | **per-ligand draw** from `{10,15,…,50}` |
| Manifest | flat `ligands.json` + `complex-ligands.json` | **unified `parameters.json`** (one global `id` space) |
| Holdout | `default_rng(0).choice(n,50)` recomputed by consumers | **pinned `split` field** per entry |
| Directory name | `…-<SHAPE>-ne<NE>-<indep\|phylo>` | `…-<SHAPE>-ne<NE>-**q<ID>**-<indep\|phylo>` |
| Per-unit naming | flat `<…>.json` (phylo); loose `traj_*.fasta` (indep) | **per-ligand dir** with `tree_<NNN>.json` / `traj_<NNNNNN>.fasta` (additive) |

Landscapes are unchanged — the fitness of a sequence depends on neither `q`, `Ne`, nor the fixation
branch; v2 only changes how trajectories are **sampled** over a fixed landscape.

## Manifest (`parameters.json`)

The single source of truth, committed at `v2/parameters.json` (the indep submitter uploads it to
`s3://$S3_BUCKET/trellis-trajectories-v2/parameters.json` for the workers). 1000 entries, one per ligand,
`id`-ordered (`block == id`). Each entry:

```json
{ "id": 0, "sequence": "CSQK", "family": "simple",
  "positions": [[0,-1],[1,-1],[2,-1],[3,-1]], "length": 4, "shape": "FF", "anchor": [0,-1],
  "ne": 45,
  "mutation_rates": { "AC": …, "AG": …, …, "TG": … },
  "fixation_convention": { "name": "trellis-v2", "zero_dg_weight": 1.0, "ne_star_offset": 1.0 },
  "split": "train" }
```

- **`mutation_rates`** — the 12 named base-change rates (keyed `"AC"`,`"AG"`,…, never positional),
  geometric-mean-normalized to 1. This is `q`; the SSWM proposal weight for a candidate is
  `q[ref+alt] · P_fix(s)`. Built to look like a real spectrum (a Ts/Tv ratio ~2–9, a GC→AT pressure
  factor ~1–4, a strand asymmetry), not 12 iid numbers, so the recovered vectors are interpretable.
- **`ne`** ∈ `{10,15,…,50}`; the `fixation_convention` block is Ne-independent (a consumer forms
  `Ne* = ne − ne_star_offset`).
- **`split`** ∈ `{train, ood_val, ood_test}` (ligand-level). Family split of the 1000: 500 simple + 500
  complex; split counts 950 train / 15 ood_val / 35 ood_test.

## Simulation parameters

| Parameter | Value |
|---|---|
| Chain length | 18 amino acids (54 nucleotides) |
| Ligands | 1000 (500 simple 4-mers + 500 complex; `v2/parameters.json`) |
| Trajectories per ligand | 1,000 (indep); one Yule-on-SSWM tree per ligand (phylo) |
| Steps per trajectory | 100 substitutions |
| Effective population size (Ne) | per-ligand, `{10,15,…,50}` |
| Mutation spectrum | per-ligand `q` (12 named rates), weights the proposal |
| Fixation law | `fixation_probability_haploid` (continuous, `s=0 → 1/Ne`) |
| Temperature / min fitness | 1.0 / 0.0 |

## FASTA format

Each trajectory is a multi-record FASTA:

```
>{node_name}|{branch_hamming}|{direct_hamming}
```

`node_name` is `NODE_XXXX` for intermediate steps, `TIP_{id}` for the final step; 54 nt per record. The
per-ligand `q`, `Ne`, and fixation law are **not** in the header — they live in `parameters.json`, joined
by the `q<ID>` directory name. (The phylo Auspice JSON *does* embed them under
`.meta.extensions.trellis`: `n_steps`, `Ne`, `mutation_spectrum`, `fixation_law`, plus the ligand.)

## Train/test split

The shards carry a two-way train/test split, using the committed `split` as the holdout:

- **Indep** — the 950 `train` ligands split **950 train / 50 test** within-ligand
  (`default_rng(split_seed=0 + id)`, `test_fraction=0.05`); the 50 `ood_*` ligands send all 1000
  trajectories to **test**.
- **Phylo** — only the 950 `train` ligands are processed; each tree gets the clade-based within-tree split
  of the [blab/trajectories](https://github.com/blab/trajectories) workflow (`test_proportion=0.1`,
  `seed=42`), which marks whole clades as test and writes the labeled tree as `auspice.json`. The 50
  `ood_*` ligands' trees are **not processed**.

## Seeding & additivity

Four independent salts, direct index-keyed seeding (no `spawn`), so appends are trivially additive:

```python
Q_SALT, NE_SALT, INDEP_SALT, PHYLO_SALT = 20260825, 20260826, 20260827, 20260828
q    = draw_spectrum(id)                                        # SeedSequence([Q_SALT,  id])
ne   = draw_ne(id)                                              # SeedSequence([NE_SALT, id])
rng  = default_rng(SeedSequence([INDEP_SALT, id, traj_id]))     # traj_id = 0..999
rng  = default_rng(SeedSequence([PHYLO_SALT, id, tree_id]))     # tree_id = 0 for v2
```

`(q, Ne)` are keyed on `id` alone (stable under trajectory/tree appends). Trajectory 1000 would be
`SeedSequence([INDEP_SALT, id, 1000])`, independent of 0–999; a second tree is `--tree-id 1` →
`…/tree_001.json`, seeded independently, stored next to `tree_000.json`.

## Storage layout

Everything under `s3://$S3_BUCKET/trellis-trajectories-v2/`, per-ligand directories keyed by
the globally-unique `q<ID>`:

```
trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-indep/
  forwards-train-000.tar.zst        (950 trajectories; absent for ood ligands)
  forwards-test-000.tar.zst         (50 for train ligands, 1000 for ood)
trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-phylo/                  (950 train ligands only)
  auspice.json                      (labeled tree)
  forwards-{train,test}-NNN.tar.zst (root-to-tip paths, clade-based test split)
parameters.json                     (the 1000-entry manifest)
```

The generated trees (before labeling) live under a separate prefix,
`s3://$S3_BUCKET/trellis-phylogenies-v2/…-q<ID>-phylo/tree_000.json`. The workers also leave one loose
`…-indep/traj_<NNNNNN>.fasta` per trajectory; the shards are packed from those and are canonical.

## Nextstrain

`scripts/upload_phylogenies_nextstrain_v2.py` publishes trees to a Nextstrain group under the `trellis-v2`
namespace — `nextstrain.org/groups/$NEXTSTRAIN_GROUP/trellis-v2/18aa/<SEQ>-<SHAPE>-ne<NE>-q<ID>` — with
`q<ID>` guaranteeing unique dataset names.

## Pipeline & scripts

**Generation (AWS Batch, image `trellis:latest`):**
`trellis/parameters.py` (draws/salts/splits) → `scripts/build_parameters.py` (the manifest) →
`scripts/v2_indep_submit.py`/`v2_indep_worker.py` (spot, 1M trajectories) and
`scripts/v2_phylo_submit.py`/`v2_phylo_worker.py` (on-demand, 1000 trees). Core generator changes in
`trellis/sswm.py` (`compute_sswm_probabilities` gains `mutation_spectrum` + `fixation_fn`) and
`trellis/phylogeny.py`.

**Landing (as training data):**
1. `scripts/upload_phylogenies_nextstrain_v2.py` — publish the trees to Nextstrain.
2. `scripts/gen_trellis_v2_yaml.py` — emit `../trajectories/defaults/trellis-v2.yaml` (950 `train` ligands).
3. `scripts/aggregate_v2_indep.py` — package the 1M indep FASTAs into `forwards-{train,test}` shards.
4. [blab/trajectories](https://github.com/blab/trajectories): `snakemake --configfile
   defaults/trellis-v2.yaml -p upload_granular` — label each tree and build the phylo shards.

The step-by-step playbook is [GENERATE-V2.md](GENERATE-V2.md).

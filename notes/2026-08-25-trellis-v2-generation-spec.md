# Trellis v2 data generation — implementation spec

Trevor Bedford — 2026-08-25

_A spec for Claude Code to implement the v2 generation run in the `trellis` repo. v2 is a clean break from v1 that bundles three changes, none of which can reuse v1 trajectories: **fix the fixation discontinuity**, **randomize a per-ligand 12-vector mutation spectrum**, and **make the SSWM proposal spectrum-weighted**. The corpus mirrors v1 in size (500 simple + 500 complex ligands, 1000 independent trajectories per ligand, one ~5000-tip tree per ligand) but is **designed to be extended on three axes** — more trajectories, more trees, or more ligands — without regenerating or disturbing existing data. Scope is the Trellis repo: parameters, draws, the generator, seeding, naming, and the workers/submitters. Extraction, tree thinning, and the clade-level train/val/test split are downstream in `blab/trajectories` and are out of scope here (§13)._

## 1. Goal and the one invariant that shapes everything

The north star is **additivity**: every future "we need more data" must be an append, never a regeneration. That reduces to three concrete requirements the implementation must satisfy exactly (§3), and they are the reason for most of the design choices below (per-ligand `(q, Ne)` stored not derived, index-keyed seeds, a pinned holdout). Everything else is mechanical.

Landscapes are unchanged by all three v2 changes — the fitness of an amino-acid sequence depends on neither `q`, `Ne`, nor the fixation branch. v2 changes only how trajectories are **sampled** over a fixed landscape. So a v2 seen-ligand that overlaps a v1 ligand is the *same landscape*, sampled differently; this continuity is a convenience, not a requirement.

## 2. What v2 changes, at a glance

| | v1 | v2 |
|---|---|---|
| Neutral fixation branch | `fixation_probability`, diploid `s=0 → 1/(2Ne)`, discontinuous | `fixation_probability_haploid`, continuous `s=0 → 1/Ne` |
| `zero_dg_weight` (consumer) | 0.5 | **1.0** |
| `ne_star_offset` | 1.0 | **1.0 (unchanged)** |
| Neutral dN/dS | 2 | 1 |
| Mutation spectrum | uniform (μ cancels from proposal) | **per-ligand random 12-vector `q`**, weights the proposal |
| Ne | grid `{10,15,…,50}`, only `ne50` materialized | **per-ligand random draw** from `{10,15,…,50}` |
| Ligand manifest | flat `ligands.json` (simple) + `complex-ligands.json` | **structured `parameters.json`**, unified schema |
| Directory name | `trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-<source>` | `trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-<source>` |
| Holdout | `default_rng(0).choice(n_lig, 50)` recomputed by every consumer | **pinned explicit `split` field in `parameters.json`** |
| Held-out ligand trees | skipped | **generated, all nodes labeled test** |

## 3. Additivity: the three requirements

The corpus is extendable on three axes iff:

1. **`(q, Ne)` are stored per ligand and never derived from a count.** They live in `parameters.json` (§4), drawn once (§5), and are read — never recomputed — by every worker. If any worker inferred `Ne` or `q` from "how many trajectories exist," appending trajectories would change them.
2. **Seeds are keyed on stable indices, not on counts.** Each unit (trajectory, tree) is seeded from `(salt, ligand_id, unit_index)` (§8). Trajectory 1001 is `SeedSequence([INDEP_SALT, ligand_id, 1000])`, independent of the existing 1000. A `tree_id` is included **now** even though v2 generates one tree, so multi-tree is additive later without reseeding tree 0.
3. **The holdout is a committed explicit list, not `choice(n_lig)`.** `choice(n_lig, 50)` moves when `n_lig` changes, so appending ligands would silently reshuffle the holdout. v2 pins the split per entry in `parameters.json` (§10); appending appends entries with their own split and never touches existing ones.

These three are the acceptance bar for "additive" and are tested in §12.

## 4. `parameters.json` — the structured manifest

Replace the flat `ligands.json` and `complex-ligands.json` with a **single** `parameters.json`, a list of per-ligand objects under a **unified schema** (simple ligands carry explicit default geometry rather than relying on an implicit default). One file with a `family` field and a **global `id` space** so `q<id>` is globally unique; this is the recommended form (see §13 if two files are preferred, in which case the id space must be globally partitioned).

Per-entry schema:

```json
{
  "id": 34,
  "family": "complex",
  "sequence": "ADID",
  "positions": [[0, -1], [1, -1], [2, -1], [3, -1]],
  "length": 4,
  "shape": "RF",
  "anchor": [0, -1],
  "ne": 20,
  "mutation_rates": {
    "AC": 0.51, "AG": 2.03, "AT": 0.47,
    "CA": 0.55, "CG": 0.44, "CT": 2.31,
    "GA": 2.28, "GC": 0.49, "GT": 0.58,
    "TA": 0.46, "TC": 1.98, "TG": 0.52
  },
  "fixation_convention": {
    "name": "trellis-v2",
    "zero_dg_weight": 1.0,
    "ne_star_offset": 1.0
  },
  "split": "train"
}
```

Notes:
- **`id`** is the entry's global index at initial generation, **stored explicitly** and never recomputed from position — so an accidental reorder cannot remap ids to different `q`/`Ne`. It is the canonical key: the directory `q<id>` (§9) and the manifest entry are joined on it. `mutation_rates.id` duplicates it (this is the value `q<id>` matches, per the naming decision) and must equal the entry `id`.
- **`mutation_rates`** is keyed **by name** (`"AC"`, `"AG"`, …), never a bare array, and holds **exactly the 12 named rates — no echoed `id`.** Named keys make the vector order-free, which is the cross-repo safety property: Trellis writes by name and its consumers read by name, so the recovery gate can never compare a mis-ordered vector regardless of each repo's internal `MUT_ORDER`. The `q<id>` directory (§9) joins to the entry's **top-level `id`**, so no in-block echo is needed. Store full float precision — the μ recovery gate compares against these values, and a rounded copy (as in a directory name) cannot be the source of truth. Identification is up to a global scale (§5); store as drawn.
- **`fixation_convention`** is the self-contained v2 block and is **Ne-independent** — it carries only `name`, `zero_dg_weight`, `ne_star_offset`, and **no `ne`**. `ne` lives once at the ligand level (top-level field); a consumer forms `Ne* = ne − ne_star_offset` from it. The block is therefore identical across all entries.
- **`split`** ∈ `{"train", "ood_val", "ood_test"}` is the **ligand-level** designation (§10). `"train"` = a seen ligand whose tree contributes frame-level train/val/test carved downstream; `"ood_*"` = a held-out ligand, all nodes val or test.
- Simple ligands get explicit `positions`/`shape`/`anchor` (the default horizontal 4-mer placement) so the schema is uniform.

Upload `parameters.json` to S3 alongside the trajectories as the manifest, the same way `complex-ligands.json` is today.

## 5. Per-ligand draws: `q` and `Ne`

Both are drawn **once per ligand**, **independently of the landscape** (seeded only on a salt + the ligand id, never on any sequence/shape/fitness feature), and written to `parameters.json`. The landscape-independence of `q` is load-bearing, not incidental: it is what makes the held-out-ligand recovery gate a real test — the only way the model can recover a held-out ligand's `q` from sequence is the mutational imprint on composition, which requires `q` to carry no landscape information. Draw `Ne` under a **different salt** so it is independent of `q` as well.

**`q` — structured, not 12 iid numbers.** A raw-iid draw would not look like a real mutation spectrum and the recovered vectors would not be interpretable against the bacterial mutation-accumulation literature. Recommended recipe (ranges tunable; §13):

```
rng_q = np.random.default_rng(SeedSequence([Q_SALT, id]))
ts_tv   = exp(rng_q.uniform(log(2.0), log(9.0)))        # transition/transversion, ~2–9
gc_at   = exp(rng_q.uniform(log(1.0), log(4.0)))         # GC→AT pressure factor
strand  = exp(rng_q.uniform(log(1/1.5), log(1.5)))       # optional C→T vs G→A asymmetry
# base rates: transitions (AG, GA, CT, TC) high, transversions low, scaled to hit ts_tv;
# multiply the GC→AT changes (C→T, G→A, and GC→AT transversions) by gc_at;
# break C→T vs G→A (and A→G vs T→C) symmetry by strand;
# normalize to geometric mean 1 (only ratios matter — the proposal is invariant to a
# global scale of q).
```

Emit the 12 named rates. Round-1 is this global, context-free spectrum; a context-dependent `q(r→v | 3-mer)` is a deferred v2.x extension and not in scope.

**`Ne`** — `rng_ne = default_rng(SeedSequence([NE_SALT, id]))`, `ne = rng_ne.choice([10,15,20,25,30,35,40,45,50])`. Dropping `Ne=5` is deliberate: it is the extreme `Ne*` correction (20%) and the regime where the old zero-Δg discontinuity mattered most, which v2 removes anyway; starting at 10 caps `Ne*` near 10%. `Ne ⊥ q ⊥ landscape` by construction (three distinct salts), so no confound — the μ head is Ne-blind and synonymous φ(0)=1 identifies `q` at any `Ne`.

## 6. Fixation v2

Switch the neutral branch to the continuous haploid form and record the v2 convention. **`ne_star_offset` stays 1.0** — the `Ne* = Ne-1` detailed-balance ratio `P(s)/P(-s) = e^{2(Ne-1)s}` is a property of the *general* branch, which is byte-identical between the diploid and haploid variants; only the `s=0` branch differs. So v2 fixes convention 1 (the discontinuity) and keeps convention 2 (the finite-population offset):

```python
FIXATION_CONVENTION_V2 = {"name": "trellis-v2", "zero_dg_weight": 1.0, "ne_star_offset": 1.0}
```

`fixation_probability_haploid` already exists in `sswm.py`, deliberately kept unused for exactly this run — v2 makes it the generator's fixation law. Its `s=0 → 1/Ne` roughly **doubles synonymous fixation mass** vs v1's `1/(2Ne)`, which is desirable: it gives neutral dN/dS = 1 and more synonymous signal to identify `q`.

**Do not modify `fixation_probability` or its pinning test.** v1 reproducibility depends on the exact v1 behavior (34.75B bases on S3), and `tests/test_fixation_conventions.py` must continue to pass unchanged. v2 opts into the haploid law via a parameter (§7), it does not edit the v1 function.

## 7. The generator change: spectrum-weighted SSWM proposal

This is the scientific core. In v1, `compute_sswm_probabilities` enumerates the 3N single-nucleotide mutations, computes a fixation probability per mutation, and normalizes — and the per-site mutation rate **cancels** because every candidate shares it. Under a non-uniform `q` it no longer cancels: each candidate is a specific base change `r→v` and its proposal weight scales with `q[r→v]`. The sampling weight becomes the μ·φ factorization the v4 readout mirrors:

```
weight_i  ∝  q[type_i] · P_fix(s_i)        # type_i = (ref_base → alt_base) of mutation i
```

Concretely, in `compute_sswm_probabilities`:

```python
def compute_sswm_probabilities(
    dna, current_fitness, ligand, mj_matrix, Ne, temperature, fitness_cache, db=None,
    mutation_spectrum=None,          # dict {"AC": rate, ...} or None → uniform (v1)
    fixation_fn=fixation_probability # v2 passes fixation_probability_haploid
):
    ...
    for (mutant_dna, pos, ref, alt), s in zip(single_nt_mutations(dna), selection_coeffs):
        p_fix = fixation_fn(s, Ne)
        q_w   = 1.0 if mutation_spectrum is None else mutation_spectrum[ref + alt]
        weights.append(q_w * p_fix)
    probs = normalize(weights)
```

- `single_nt_mutations` already yields `(mutant_dna, pos, ref, alt)`, so `ref+alt` is the 2-letter type keying `q` **by name** — no positional `MUT_ORDER` in the generator, matching the manifest and its consumers.
- The `q` weight applies uniformly to synonymous and nonsynonymous candidates of the same type — a synonymous `C→T` and a nonsynonymous `C→T` share `q["CT"]` — which is exactly the v4 readout's `μ(m) = q(r→v)` for all candidates and is what makes synonymous fixations identify `q`.
- The AA-level fold deduplication is unchanged; `q` is applied at the per-nucleotide-mutation weighting step, orthogonal to folding.
- **Backward compatibility:** `mutation_spectrum=None, fixation_fn=fixation_probability` reproduces v1 exactly. v2 workers pass the ligand's `q` and `fixation_probability_haploid`.

Thread both parameters through `generate_trajectory` and `generate_phylogeny` to the SSWM call. The metadata each writes should reference the spectrum (or its id); the "μ cancels from the sampling weights" comment becomes false and must be removed.

**Oracle inheritance (a free correctness property).** `compute_sswm_probabilities` is *both* the trajectory sampler and the evaluation oracle (README "Evaluation interface"). Passing `q` through it means the oracle's `P_true` automatically reflects the same spectrum the sampler used — sampler and oracle stay consistent by construction, which is what the v4 parity gate relies on. There is no second place to update.

## 8. Seeding for additivity

Four independent salts, direct index-keyed seeding (no `spawn`, for unambiguous additivity):

```python
Q_SALT, NE_SALT, INDEP_SALT, PHYLO_SALT = <four distinct large constants + a version tag>

rng_q     = default_rng(SeedSequence([Q_SALT,     id]))
rng_ne    = default_rng(SeedSequence([NE_SALT,    id]))
rng_traj  = default_rng(SeedSequence([INDEP_SALT, id, traj_id]))     # traj_id = 0..999
rng_tree  = default_rng(SeedSequence([PHYLO_SALT, id, tree_id]))     # tree_id  = 0 for v2
```

Direct per-unit seeding makes appending trivially additive: trajectory 1000 is `SeedSequence([INDEP_SALT, id, 1000])`, mathematically independent of trajectories 0–999, which are byte-for-byte unchanged. `tree_id` is present from the start so a second tree per ligand (`tree_id = 1`) can be appended later without reseeding tree 0. `(q, Ne)` are keyed on `id` alone, so they are stable under trajectory/tree appends by construction. (If you prefer `spawn`, note `SeedSequence.spawn` is prefix-stable — `spawn(1001)[:1000] == spawn(1000)` — so it is also additive; direct indexing is just cleaner to reason about and to test.)

## 9. Directory naming

Both arms use a **per-ligand directory** whose contents are indexed per unit, so the "more trajectories" and "more trees" axes are additive in the *naming*, not just the seed (§8):

```
trellis-trajectories-v2/trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-indep/traj_<NNNNNN>.fasta   # traj_id 0..
trellis-phylogenies-v2/ trellis-18aa-<SEQ>-<SHAPE>-ne<NE>-q<ID>-phylo/tree_<NNN>.json        # tree_id 0..
    e.g.  …-q34-phylo/tree_000.json   (append …/tree_001.json later — independent seed, no overwrite)
```

`q<ID>` is the **uniqueness guarantor** — each ligand's `id` is unique, so the prefix is unique regardless of any `(SEQ, SHAPE)` collision (which is now possible since dropping the Ne grid makes the block keyed by ligand alone, and sequences can repeat across shapes). `SEQ`, `SHAPE`, `ne<NE>` remain as human-readable documentation; they are redundant with `parameters.json` but keep the paths self-describing. The exact `q` vector is never in the path — only the id — because paths are rounded and the recovery gate needs full precision (§4).

The per-unit index (`traj_id`, `tree_id`) is in the filename so an appended unit lands **next to** the existing ones rather than colliding: a second tree is `…-q<ID>-phylo/tree_001.json`, seeded `SeedSequence([PHYLO_SALT, id, 1])` (§8), leaving `tree_000.json` byte-for-byte unchanged. The phylo worker reads `tree_id` from the `TREE_ID` env (default 0); `v2_phylo_submit.py --tree-id N` sets it for an append run.

## 10. Holdout and split

The `split` field in `parameters.json` is the **single source of truth**, pinned explicitly, replacing every consumer's `default_rng(0).choice(n_lig, 50)`.

- **Generate trees for held-out ligands too**, marking them via `split` — a change from v1, which skipped holdout phylogenies. A held-out ligand now has a tree (all nodes `ood_val`/`ood_test`), so the OOD arm exercises the landscape/lookup pathway on an unseen but internally-clustered tree, not just a scatter of unrelated sequences. The phylo worker's holdout-skip is **removed**; it generates all ligands, and the `split` label (metadata) determines downstream use, not whether to generate.
- Consumers read `split` from `parameters.json`. No consumer recomputes `choice`. This converts "identical because five scripts happen to share a seed and length" into "identical because they read one committed list."
- **Append, never repurpose.** New ligands are appended with their own `split`; existing entries' splits are never edited. This is the invariant that keeps the holdout stable across growth.

The downstream assertion that no `ood_*` ligand contributes a train shard lives in aggregation/extraction (partly `blab/trajectories`, §13); it is worth an explicit check there now that held-out ligands carry tree-shaped data.

## 11. Workers and queues

Update the indep and phylo workers/submitters to:
- **Read `parameters.json`** (not `ligands.json`/`complex-ligands.json`); resolve each ligand's `sequence`, `positions`, `ne`, `mutation_rates`, and `split` by entry.
- **Pass `mutation_spectrum` (the ligand's `q`, by name) and `fixation_fn=fixation_probability_haploid`** into the generator (§7).
- **Seed** per §8, with `traj_id`/`tree_id` indices.
- **Name outputs** per §9 with `q<id>`.
- **Generate all ligands**, including held-out (§10).

Queues, as decided: **independent trajectories on the spot queue**, **phylogenies on the on-demand queue**. Trees are ~5000 tips as in v1; store **dense** trees (every node) — the multi-step-branch structure v4 wants is created downstream by sparse tip sampling and ancestor-collapsing at extraction, not by the generator, so the generator's job is the dense single-step tree and nothing here changes about tree topology generation beyond removing the holdout-skip.

## 12. Tests / acceptance

- **v1 reproduction unchanged.** `tests/test_fixation_conventions.py` passes untouched; `compute_sswm_probabilities(..., mutation_spectrum=None, fixation_fn=fixation_probability)` produces the v1 result on a fixed seed (add a regression fixture if one does not exist).
- **v2 fixation pin.** New test: `fixation_probability_haploid(0, Ne) == 1/Ne`, continuity across `s=0`, and `FIXATION_CONVENTION_V2` values.
- **Spectrum weighting correctness.** Hand-checked test: for a small fixed sequence and a known `q`, `compute_sswm_probabilities` returns weights proportional to `q[type] · P_fix(s)` normalized; verify a synonymous and a nonsynonymous candidate of the same base-change type receive the same `q` factor.
- **Proposal invariance to global `q` scale.** Scaling all 12 rates by a constant leaves `probs` unchanged (identification is up to scale).
- **Additivity / prefix-stability.** `SeedSequence([INDEP_SALT, id, k])` streams for `k = 0..999` are identical whether generated as a batch of 1000 or 1001; `(q, Ne)` for an entry are invariant to trajectory/tree counts.
- **Oracle = sampler.** The oracle path and the sampler path call the same `compute_sswm_probabilities` with the same `q`; a test asserts identical `probs` for a fixed state.
- **Naming uniqueness.** All emitted directory prefixes are unique across the full `parameters.json` (this is the `q<id>` guarantee; the test also catches any `(SEQ, SHAPE)` collision that would have broken v1-style names).
- **`parameters.json` schema.** Every entry validates: `mutation_rates` is **exactly** the 12 named rates (no echoed `id`), `fixation_convention` is the Ne-independent block (`name`/`zero_dg_weight`/`ne_star_offset`, **no `ne`**), top-level `ne ∈ {10,…,50}`, `split ∈ {train, ood_val, ood_test}`, ids globally unique. Consumers join on the top-level `id` and read the top-level `ne`.

## 13. Decisions to confirm, and out of scope

**Confirm before running:**
- **Which 500 simple** of v1's 1000 4-mers (recommend a stable prefix or an explicit committed subset), and **how to generate the 250 new complex** ligands to reach 500 — this reuses the existing complex-ligand generation and the ρ_AB screen (`complex_ligand_screen.py`, `gen_complex_ligands.py`), which are not re-specified here; append the new complex ligands to the existing 250.
- **Split counts** per family — the ligand-level `train` / `ood_val` / `ood_test` sizes. Prior discussion landed on most ligands seen, a small `ood_val` set (~15) added by a fresh draw over the non-holdout remainder, and the original held-out set as `ood_test` (~35), add-don't-repurpose. Whether v2's held-out ligands should be chosen to coincide with v1's (to avoid any ligand changing role between versions) is a bookkeeping call worth making explicit — it is not a training leak since v4 trains fresh on v2, but it affects cross-version comparison clarity.
- **`q`-draw distribution** — the Ts/Tv, GC→AT, and strand ranges in §5 are defaults; tune to the spectrum diversity you want the μ head to span.
- **One `parameters.json` vs two** (simple/complex). Recommended: one file, `family` field, global id space. Two files require a globally partitioned id space so `q<id>` stays unique.

**Out of scope (downstream, `blab/trajectories`):** extraction, tree thinning / sparse tip sampling, tip-to-retained-ancestor branch collapsing that manufactures the 2- and 3-step branches, and the frame-level clade train/val/test split (the `train_test_split.py` extension). The generator produces dense single-step trees and the labeled manifest; how branches are collapsed and split for training is a separate spec in that repo.

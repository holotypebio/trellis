# Decision: the two fixation conventions stay as they are

Trevor Bedford — 2026-07-25

_Decision record for `trellis.sswm.fixation_probability`. Pinned by `tests/test_fixation_conventions.py`;
sized by a scan of real trajectories (`scan_zero_dg.py`, a v1 script that is not in this repository).
Consumed by the downstream model's γ/κ readout._

> **Update (2026-08-25).** This record describes v1. trellis-v2 is generated with
> `fixation_probability_haploid` (87a3387; `FIXATION_CONVENTION_V2`, `zero_dg_weight` 1.0), so on v2 data
> neutral dN/dS is 1 and the "called nowhere" below no longer holds.

## Context

`fixation_probability` carries two conventions that were not deliberate design choices, discovered while
reparameterizing the downstream model's selection readout. Both are now load-bearing for 34.75B bases of generated data.

**1. The neutral branch is diploid; the general branch is haploid.** The general branch
$(1-e^{-2s})/(1-e^{-2N_es})$ is haploid Kimura for a new mutant at initial frequency $1/N_e$, so its neutral
limit is $1/N_e$ — the identity that a neutral allele fixes with probability equal to its starting frequency.
But the `s == 0.0` branch returns $1/(2N_e)$, the *diploid* result. The function is therefore discontinuous at
zero, by exactly a factor of two (measured at $N_e = 50$):

```
fixation_probability(-1e-9, 50) = 0.019999998...   # haploid limit, 1/Ne
fixation_probability( 0.0,  50) = 0.01            # diploid,       1/(2 Ne)
fixation_probability(+1e-9, 50) = 0.020000000...   # haploid limit, 1/Ne
```

Every exactly-neutral candidate — in practice every synonymous one, since a synonymous mutant resolves to the
parent's own cached `FitnessResult` and the subtraction is bitwise zero — receives half the weight of a
vanishingly-beneficial one. **Neutral dN/dS on trellis is 2, not 1.**

**2. The inverse temperature is $2(N_e-1)$, not $2N_e$.** The general branch's detailed-balance ratio is

$$\frac{P(s)}{P(-s)}=\frac{1-e^{-2s}}{1-e^{2s}}\cdot\frac{1-e^{2N_es}}{1-e^{-2N_es}}=(-e^{-2s})(-e^{2N_es})=e^{2(N_e-1)s},$$

verified numerically to $10^{-12}$. So the stationary distribution of the fixation chain is
$\pi \propto e^{2(N_e-1)f}$, and any consumer converting fitness to equilibrium log-odds must use
$N_e^\star = N_e - 1$. Unlike the first, **this one is not a bug**: the $-1$ is an exact finite-population
effect matching the Moran stationary odds $(1+s)^{N-1}$. It is a convention only in the sense that it is easy
to assume $2N_e$ and be wrong by 2% at $N_e{=}50$ — and by **20% at $N_e{=}5$**.

## Decision

**Neither is changed.** `fixation_probability` returns bit-identical values before and after this record
(verified over a 108-point $(s, N_e)$ grid including both underflow bands). Instead:

- Both conventions are **documented** in the function's docstring.
- Both are **pinned** by `tests/test_fixation_conventions.py`, whose stated job is to fail if someone later
  "fixes" the discontinuity — which would silently break parity with every dataset on S3. The file says
  plainly that it is a deliberate pin, not an assertion of correctness.
- `fixation_probability_haploid` is added, identical except that `s == 0.0` returns $1/N_e$, and is
  **called nowhere**. The corrected law is reviewed and available for future generation runs.
- **New** dataset manifests carry a `fixation_convention` block
  (`{name: "trellis-v1", zero_dg_weight: 0.5, ne_star_offset: 1.0, ne: <Ne>}`), emitted by
  the v1 submit script (per-block `ligand.json`) and `scripts/generate_trajectories.py`
  (`metadata.json`). Existing datasets are **not** rewritten; a missing block means v1.

The alternative — fixing the discontinuity — would require regenerating 34.75B bases, and both conventions
are fully absorbable by consumers at no cost to correctness. `zero_dg_weight` is absorbed on the
mutational-opportunity side ($\mu$), never inside the fixation law; `ne_star_offset` is consumed by
evaluation code only.

## The scan

`scan_zero_dg.py --ligands 0,1,2 --keyframes 60 --cores 9`, sampling keyframes from **each block's
own trajectories** (180 keyframes, 29,160 candidates per $N_e$; 116,640 candidate folds total):

| $N_e$ | keyframes | candidates | syn. fraction | **syn. share of $P_\text{fix}$ mass** | nonsyn with $\Delta g$ == 0.0 | in $0<\lvert\Delta g\rvert<10^{-16}$ |
|---|---|---|---|---|---|---|
| 5 | 180 | 29,160 | 0.2087 | **0.2684** | **0** | **0** |
| 10 | 180 | 29,160 | 0.1955 | **0.2347** | **0** | **0** |
| 20 | 180 | 29,160 | 0.1833 | **0.2064** | **0** | **0** |
| 50 | 180 | 29,160 | 0.1849 | **0.0845** | **0** | **0** |

Three readings:

- **No nonsynonymous candidate has $\Delta g$ exactly `0.0`.** This is what licenses a consumer that has no
  folded $\Delta g$ in hand (a model at inference) to key the zero weight on the *synonymous label*: on this
  data, synonymy and exact-zero coincide.
- **Nothing lands in the underflow band.** For the record, the numerator underflows for
  $\lvert s\rvert \lesssim 1.1\times10^{-16}$ (the function then silently returns `0.0`), and the denominator
  underflows for $\lvert 2N_es\rvert \lesssim 1.1\times10^{-16}$, where it **raises `ZeroDivisionError`** —
  not `nan`, as one might expect from float arithmetic. Neither band is reachable from real folded $\Delta g$.
- **The $\mu$ correction is large and $N_e$-dependent.** The synonymous *candidate* share is roughly constant
  at 18–21% (a property of the genetic code), but the synonymous share of the generator's probability *mass*
  runs from **26.8% at $N_e{=}5$ to 8.5% at $N_e{=}50$**, as sharper selection moves mass onto beneficial
  nonsynonymous candidates. A consumer that treats exactly-neutral candidates as $\phi(0)=1$ — the internally
  consistent choice — misweights a quarter of the distribution by 2× at low $N_e$. This is why the
  `zero_dg_weight` correction dominates $N_e^\star$ in the KL table below.

## Consequences

**For consumers.** Both corrections must land together. Mean KL (nats) from the generator to the
$\mu\,\phi(\gamma)$ readout, measured on **real keyframes** — 3 ligands × 8 keyframes per block, the block's
own trajectories, true folded $\Delta g$ (the downstream model's parity gate):

| $N_e$ | neither | $\mu$ only | $N_e^\star$ only | both |
|---|---|---|---|---|
| 5 | 7.25e-2 | 5.36e-2 | 5.52e-2 | **2.94e-2** |
| 10 | 6.70e-2 | 4.19e-2 | 6.25e-2 | **3.54e-2** |
| 20 | 3.77e-2 | 2.37e-2 | 3.79e-2 | **2.14e-2** |
| 50 | 3.95e-2 | 2.40e-2 | 3.96e-2 | **2.36e-2** |

$\mu$ is the dominant correction and **both together are always best**, so a consumer must not apply one
alone. Two deviations from the spec's projected table are worth recording, both traceable to it having
assumed $\lvert\Delta g\rvert \sim 0.05$: the absolute KLs are ~30× larger, and $N_e^\star$ alone is here
mildly *better* than neither rather than mildly worse. Real trellis $\Delta g$ is $O(1)$ — median 0.78, p90
4.62, max 12.02 over 1,369 nonsynonymous candidates — so $\gamma = 2N_e\Delta g$ has median 78 at $N_e{=}50$,
far outside the small-$\gamma$ regime where the dropped tilt is a ~10% effect.

**The exact decomposition.** The residual is not mysterious. For $s \neq 0$,

$$P_\text{fix}(s) = \frac{1}{N_e}\cdot\frac{\phi(2N_e s)}{\phi(2s)},\qquad \phi(\gamma)=\frac{\gamma}{1-e^{-\gamma}},$$

is an **identity**, not an approximation (verified to float64 over $N_e\in\{5,10,20,50\}$,
$\lvert s\rvert \le 12$; the only residual, 3e-8 at $s{=}10^{-9}$, is cancellation in trellis's own
`1 - exp(-2s)`, which the $\phi$ form does not suffer). Adding the $s{=}0$ branch as $\mu$ makes it exact
everywhere. So the generator's law factors into: a constant $1/N_e$ that cancels under normalization, the
convention weight $\mu$, the tilt $\phi(2s)$, and $\phi(\gamma)$ — and **the tilt is the only thing a
consumer drops.** Because $\phi(\gamma)/\phi(-\gamma) = e^{\gamma}$ exactly, the dropped tilt contributes
exactly $e^{-2s}$ to the fixation odds, which is precisely what $N_e^\star = N_e-1$ restores:
$\phi(2N_e^\star s)$ reproduces the generator's exact odds $e^{2(N_e-1)s}$ to machine precision (1e-15) at
every $s$, where the naive $\phi(2N_e s)$ is off by 400× at $s{=}3$. This is the derivation of $N_e^\star$
that makes it the right argument rather than a fudge.

**For trellis.** No behavior change; no regeneration. The pinning test is the guard. If a future dataset is
generated with `fixation_probability_haploid`, its manifest must carry `zero_dg_weight: 1.0` and consumers
will pick it up per-example with no global flag.

**For anyone hitting an off-by-two in a year.** Neutral dN/dS is 2 because of convention 1. An equilibrium
log-odds that looks 2% off at $N_e{=}50$ (or 20% at $N_e{=}5$) is convention 2. Neither is a fold bug.

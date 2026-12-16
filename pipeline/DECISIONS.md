# Decisions and measurements

Why the pipeline's defaults are what they are, and the evidence behind them. Not
day-to-day reading: [`README.md`](README.md) is the operational reference. Come
here before changing a default, and add to it when a measurement settles
something.

## Contents

- [Stage sizing](#stage-sizing)
- [Container version pins](#container-version-pins)
- [Mesh budgets](#mesh-budgets)
  - [Why mesh smoothing is off](#why-mesh-smoothing-is-off)
  - [Coarsening refine's input](#coarsening-refines-input)
  - [Why the deviation budget stopped being searched for](#why-the-deviation-budget-stopped-being-searched-for)
  - [Choosing the 0.1 cm budget](#choosing-the-01-cm-budget)
  - [Why decimate runs before ground-plane removal](#why-decimate-runs-before-ground-plane-removal)
  - [Why decimate shares the finish job](#why-decimate-shares-the-finish-job)
- [Texture budget](#texture-budget)
- [Cheirality gate](#cheirality-gate)
- [Cluster resolution](#cluster-resolution)
- [Ground removal](#ground-removal)
- [IR940 enhancement](#ir940-enhancement)
- [Registration gates](#registration-gates)
- [Web deployment](#web-deployment)

## Stage sizing

The `RECON_STAGES` table in `pipeline_recon.py`. Provenance of each `observed`
range in the README's table:

- **`calibrate`, `densify`, `reconstruct`** — the range across ~122 840-image
  reconstructions in two batches, 2026-07-31..09-01 and 2026-09-09.
  `reconstruct` peaks at 73.3 GiB in the Delaunay step, about 0.99 GiB per million
  dense points, so the dense cloud is what moves it.
- **`refine`** (`04:30:00`) — its two stages measured separately. `coarsen` is the
  2026-09-09 batch of twelve; `refine` is 2026-07-31's, because every refine job
  of that batch hung in OpenMVS's scale loop and was cancelled by hand. **This is
  the one row still waiting on a real measurement**: `04:30:00` is 2026-07-31's
  four hours plus half an hour for `coarsen`, which covers the 34.5M-face ceiling
  `reconstruct` has produced at the slowest `coarsen` rate measured.
- **`finish`** (`03:30:00`) — the 2026-09-08 and 2026-09-10 batches. Its two
  figures are its two halves: a single `decimate` *round* (10m–35m) plus the rest
  of the job over decimated meshes (34m–53m, down from 1h21m–1h28m before
  decimation existed). The decimate figure is taken from a shape the stage no
  longer has, so it is an upper bound rather than a measurement. `03:30:00` covers
  the worst of both at 1.63×; `03:00:00` would have managed 1.40× and failed this
  table's own 1.5× floor.

`finish`'s `76G` now carries more margin than it was sized for — peaks are
22.7–30.6 GiB against 39.0 GiB before decimation — and is left alone until more
than seven runs stand behind a change.

### Sizing the decimate stage

It has no resources of its own; it runs at the front of `finish` and inherits that
job's 16 cpus, 76G and 03:30:00.

**Memory contributes nothing.** Sequential stages in one pgs-recon call share the
*max* peak, not the sum, and `finish` peaks at 22.7–30.6 GiB against decimation's
5.9–9.8. Decimation's own figure is linear in the *input* face count and near-blind
to the target — **0.54 GiB per million input faces** over 19 runs in two batches,
from 6.2 GiB on 11.38M faces to 9.8 GiB on 18.19M, because the pristine input copy
dominates. A face target cannot raise it: the target caps the *output*, which is
the smaller of the two meshes held.

**Time contributes one round, 9–35 minutes.** All twelve runs of 2026-09-10
finished; their per-round costs are what the current shape pays, once:

| | input | 0.3× target | rounds | per round | old total |
|---|---|---|---|---|---|
| PHerc0019Cr04 | 12.23M | 3.67M | 4 | 9.0 min | 36m |
| PHerc0018Cr04 | 11.50M | 3.45M | 5 | 11.4 min | 57m |
| PHerc0002Cr1 | 11.60M | 3.48M | 7 | 11.3 min | 1h18m |
| PHerc0021Cr2 | 10.56M | 3.17M | 9 | 12.7 min | 1h54m |
| PHerc0009Cr5 | 10.83M | 3.25M | 9 | 15.1 min | 2h15m |
| PHerc0013Cr08 | 17.71M | 5.31M | 8 | 21.9 min | 2h55m |
| PHerc0026Cr01 | 11.80M | 3.54M | 8 | 22.5 min | 3h00m |
| PHerc0017Cr3 | 10.82M | 3.25M | 6 | 25.9 min | 2h35m |
| PHerc0006Cr05 | 12.22M | 3.67M | 6 | 28.8 min | 2h52m |
| PHerc0030Cr01 | 11.51M | 3.45M | 8 | 32.3 min | 4h18m |
| PHerc0013Cr04 | 17.69M | 5.31M | 9 | 32.7 min | 4h54m |
| PHerc0009Cr2 | 11.10M | 3.33M | 8 | 35.2 min | 4h41m |

**Expect 10–35 minutes, most likely 25–30.** Six of the twelve probed candidates
within ~30% of the 0.3× target, and those rounds cost 11.3–35.2 min, median 28.8.
The two 17.7M-face meshes target 5.3M rather than ~3.4M and sit near the top.

**The spread is the node, not the mesh.** At essentially identical candidate sizes
the cost varies 3× — PHerc0002Cr1 at a 2.91M mean candidate cost 11.3 min/round
while PHerc0013Cr04 at 3.04M cost 32.7 — and the cheapest rounds belong to the two
jobs that started latest, as the node emptied. `pgs-decimate` is single-threaded
and takes no `--threads`; the 2026-09-10 batch put 11 of its 12 on `gahnode005` at
once. A merged batch of twelve now stacks `finish` jobs there instead, which want
their 16 cores for `texture`. **Expect the top of the range when a batch runs
together.** The deviation pass would thread almost perfectly; that it does not is
why the merged job runs one thread in a 16-cpu allocation for those minutes.

One open question: **whether pgs-decimate still measures the deviation when the
face target binds.** If it does, the numbers above hold. If it skips the Hausdorff
pass the stage becomes `coarsen`-shaped, which does 34.5M-face inputs in
8m39s–20m44s, so 10.5–17.7M would be **4–12 min**. `decimate_rounds` in the
dataset record is the tell.

To re-size from a new batch, read each job's peak from its stage entry
(`environment.stages[].peak_rss_kb`) and pgs-recon's own per-stage figures from
`pipeline/logs/`.

## Container version pins

`common.CONTAINER_MIN_VERSIONS`. 2.0.0 is unreleased, so the pins name prereleases
— semver sorts every prerelease below the release, and a plain `>=2.0.0` would
refuse all of them.

**`pgs-recon >= 2.0.0-alpha.10`.** The chain requires 2.0 at all because the staged
`--from`/`--to` range is a 2.0 feature and because 2.0 renamed its manifest to
`pgs-recon.json`, freeing `metadata.json` for the dataset record. Within the 2.0
line, what each older alpha would cost:

| version | missing | how it fails |
|---|---|---|
| `alpha.1`, `alpha.2` | scan-directory `pgs-retexture` | fails on `--capture`, an hour into `finish` |
| `alpha.3` | `--filter-cc-area` | `finish`'s mesh filter rejects the flag |
| `alpha.4` | the `decimate` stage, `--decimate-max-error` | rejected at argument parsing |
| `alpha.5` | `--drop-below-ground` | rejected at argument parsing |
| `alpha.6` | the `coarsen` stage, `--mvs-coarsen` | rejected at argument parsing |
| `alpha.7`, `alpha.8` | `--mvs-decimate`, `--decimate-ratio` | rejected at argument parsing |
| `alpha.9` | `pgs-localize` | **registers down the old path and says nothing** |

**Two of these fail quietly, and they are the two worth knowing.**

`alpha.8` would read the zero `--decimate-max-error` this pipeline states to mean
"no deviation check" as "drop the stage" — so rather than failing on a flag it
would quietly ship an undecimated mesh.

`alpha.9` is the worse of the pair. It is the last build carrying `pgs-calibrate`,
which `alpha.10` deletes in favour of `pgs-localize`. A registration resolving it
would not fail on a missing binary — it would take the sparse resection path,
which over twelve measured datasets produced a pose every time, passed its own
`validate_localized_intrinsic` every time, and was wrong on six: held-out rms of
10.5–23.1 px against 1.8–2.5 px, with an empty gap between the clusters. The worst
case put a handwritten annotation on the mesh as two visibly offset copies.

That an older container keeps working is a feature during a transition and a trap
after it. Raising the floor is what closes it, and it has to be the floor rather
than a probe: there is no cheap way for the pipeline to tell a `pgs-calibrate`
result that is right from one that is wrong — that is the entire problem — so the
choice has to be made where the container is resolved.

The flag mismatches are the cheap failures, since `calibrate` rejects an unknown
flag at argument parsing; the rest cost an hour of `finish` first. The pin is
enforced where the container is resolved, so all of them become a login-node
failure instead.

The version comes from the **filename**. A container called plain `pgs-recon.sif`
cannot satisfy a requirement however new it is, and is refused with a message
saying so. Rename it rather than rebuilding.

**`registration-toolkit >= 2.0.0-alpha.3`**, where `rt_reorder_texture
--orientation canonical` lands. `finish` passes that flag unconditionally, because
without it reorder picks its sampling frame from an OBB whose axis signs follow no
convention and flattens the texture to an orientation unrelated to the mesh
`pgs-sfm-orient` just oriented — mirrored, on our scans.

## Mesh budgets

### Why mesh smoothing is off

`MVS_SMOOTH_DEFAULT = 0`, where pgs-recon defaults to 2. That default runs OpenMVS's
`PMP::smooth_shape`, which ran out of memory on ~16% of `reconstruct` jobs whatever
their `--mem`. The meshes it did finish decimated 2–37× slower in `refine`, which put
82% of the Osloense refines past their wall time. Turning it off fixed both across
seven paired reconstructions. The cost is a refined mesh ~18% coarser on the object,
which is below what this capture resolves.

### Coarsening refine's input

Before it refines anything, `RefineMesh` decimates its input by a single-threaded
CGAL Garland–Heckbert pass, silently — the stage log goes dead after `Mesh
loaded`, sixteen requested CPUs sit idle, and nothing tells a stalled job from a
slow one until Slurm kills it. **That pass is what put 14 of our 84 refine jobs
past the wall clock.**

Upstream measured it across 119 refine logs (several of them ours): at a fixed
target its cost varies **135×** between meshes, 2m12s to 8h36m57s, and input size
does not predict it — the largest mesh in the corpus finished in a fifth of the
time the worst one took, at 79% of its size. `pgs-decimate` does the same
reduction with a 1.7× spread, and does not even preserve CGAL's ordering: the mesh
CGAL finds hardest is the one vcglib finishes fastest. **The pathology is in the
implementation, not the geometry** (educelab/pgs-recon!86, ADR 0009).

**Why `--coarsen-ratio 0.375`.** It is not a guess: it is the target `RefineMesh`
computed for itself on all 119 of those runs — `6 × median projected face area ÷
--refine-max-face-area`, and densify reconstructs at one face per pixel, so the
median area is 1.0 px² against a default max of 16. It is a property of the rig and
of `--densify-resolution-level`, not of the fragment, which is why it never varied.

**Why a face count is the right contract here.** With a count there is nothing to
search for, so `pgs-decimate` runs exactly one round instead of the multi-round
descent `decimate` used to pay for. A geometric guarantee would also be the wrong
contract: `EnsureEdgeSize` immediately re-reduces the coarsened mesh by a further
3.6–4.1×, and *that* is what iteration zero starts from — refine moves this
surface afterwards regardless.

On the one fragment measured both ways (`PHerc0021Cr2_Osloense`), preparation went
from **37m07s to 7m40s**, and refine's input landed 7.0% larger from a 3.4% finer
edge target — so refinement costs about 7% more and resolves marginally finer. The
coarsened mesh deviates from the reconstruct mesh by 0.026 cm, well inside the
`decimate` stage's 0.1 cm budget. The 2026-09-09 batch bears that out at scale:
twelve meshes cut to 0.375 in one round each, at **0.016–0.041 cm** max deviation,
eleven of them under 0.026.

**Why it shares the refine job.** It had a link of its own for exactly one batch,
and the measurement closed the job. Twelve runs on 2026-09-09: **8m39s–20m44s** and
**7.8–16.5 GiB** peak, at 23,718–49,870 input faces/s (upstream saw 32,930–57,286
over three meshes, so the slow end is ours, and nothing in the twelve correlates
with the 2.1× spread — not mesh size, not node, not what else was on the node).
Memory came in at **0.515–0.536 GiB per million input faces**, the same model the
`decimate` stage measures at 0.54.

Both numbers disappear inside refine's own request — 20m44s against a four-hour
wall, 16.5 GiB against 168G. Against that, a link costs a queue wait per
reconstruction, and a batch of twelve puts twelve more small jobs against a
fair-share limit that is already what decides when the long jobs start. The
saturation a 4-CPU job wins back is smaller than the delay the extra link costs.

**What the merge cost** is the separate peak: pgs-recon reports one high-water mark
for two stages in one call, so `coarsen`'s own peak is no longer readable off a job
log. Affordable only because those twelve runs settled the memory model rather than
sampling it — from here the stage's memory is predicted from reconstruct's face
count. The other cost is idle: refine's 16 CPUs and its GPU sit unused for the 9–21
minutes `coarsen` runs single-threaded, 3–8% of the wall it is requested against.

Under-requesting is cheap here in a way it is not for `decimate`: one round, no
search state to lose, and the output is refine's input rather than the deliverable.

### Why the deviation budget stopped being searched for

The `decimate` stage used to search for the coarsest mesh inside
`--decimate-max-error`. Twelve runs on 2026-09-10 — the first batch carrying
educelab/pgs-recon!85's bisect and `--min-gain`, so the search was already as good
as upstream could make it — cost **36m–4h54m each, in 4–9 rounds, for reductions of
1.56–7.89×**.

All twelve delivered, and the `08:00:00` wall was adequate. So the case against the
search is its price, not its hit rate:

| | wall | rounds | reduction |
|---|---|---|---|
| PHerc0013Cr04 | 4h54m | 9 | 4.60× |
| PHerc0009Cr2 | 4h41m | 8 | **1.63×** |
| PHerc0030Cr01 | 4h18m | 8 | **1.69×** |
| PHerc0009Cr5 | 2h15m | 9 | **1.56×** |

Four and a half hours for a 1.6× reduction. Three measurements say why, and say the
search was not the fixable part.

**1. The objective is nearly flat in the variable being searched.** Within a single
object, over candidates spanning 12–67× in face count, the max deviation moves
1.36–3.86×:

| object | faces probed (fraction of input) | deviation | spread | monotone? |
|---|---|---|---|---|
| PHerc0019Cr04 | 0.011 – 0.127 (12×) | 0.0984 – 0.1336 | **1.36×** | yes |
| PHerc0026Cr01 | 0.011 – 0.469 (42×) | 0.0855 – 0.1276 | **1.49×** | yes |
| PHerc0013Cr04 | 0.009 – 0.379 (42×) | 0.0936 – 0.1555 | **1.66×** | yes |
| PHerc0017Cr3 | 0.013 – 0.516 (41×) | 0.0942 – 0.1877 | 1.99× | **no** |
| PHerc0006Cr05 | 0.012 – 0.559 (45×) | 0.0901 – 0.2849 | 3.16× | **no** |
| PHerc0009Cr5 | 0.012 – 0.641 (54×) | 0.0772 – 0.2983 | 3.86× | **no** |

Four of the twelve are not even monotone — they measured *less* deviation on a
coarser candidate. PHerc0013Cr04 returned 0.0936165 at 6.71M, 5.22M and 3.85M
faces: three probes, one number. **A bisection needs a gradient and there is none.**

**2. The floor is the same everywhere.** The smallest deviation any run measured, at
any face count, is 0.077–0.099 on nine of twelve. That is a property of the mesh
rather than of the decimation, and it follows from what the gate measures: it is
dominated by `original_to_decimated`, a noise spike is deleted in round one at
*any* decimation level, and once it is gone its contribution is fixed at the
spike's height. So the search was resolving where a near-constant quantity crosses
a threshold sitting 0–25% above its own floor.

That also explains the **0.07 cm result**: 3,282 faces removed of 11,371,050 —
0.03%, a 1.00× "reduction" for 1.3 hours of compute — and two of three runs
segfaulting after four to five rounds and eleven hours (exit 139: a tight budget
keeps every candidate near full size, so the Hausdorff pass samples ~10× the faces
a 0.1 run does). **0.07 is below the floor**, so it was unsatisfiable at any face
count rather than merely expensive. 0.1 cm is the bottom of the useful range, not
the top of it.

**3. Two-thirds of the rounds were travel, not search.** pgs-decimate seeds at
`100 × budget² × mean_face_area`, which came out at 2.25e-4 – 3.16e-4 on all twelve
— essentially constant, because mean face area is — while the answers span 1.3e-8
to 1.1e-6. Round one lands at 122–168k faces every time, ~1.2% of an 11–18M-face
input, when the answers are 1.55M–9.8M. **54 of 81 rounds across the twelve ran
before the search found its first in-budget candidate.** A per-object seed
(`--decimate-quadric-seed`, from the previous run's `search.quadric_error`) removes
that, and is why the log still prints one — but it needs a prior run of the same
object, which a pipeline that reconstructs an object once does not have, and it
would not have fixed the flatness above.

#### Why `--decimate-ratio 0.3`

**`0.3` has no geometric argument behind it**, because the evidence above says one
cannot be had at this price. What picks it is where the searches landed: over the
twelve, the search chose 0.127–0.641 of its input, **median ~0.30**. So it sits in
the middle of what an unbounded search paid hours to find. On the 10.5–17.7M-face
meshes this pipeline produces it delivers 3.2–5.3M faces.

Note that a *ratio* propagates input variation: the two 17.7M-face meshes come out
around 5.3M against everyone else's ~3.4M. If a consistent deliverable size ever
matters more than a consistent reduction, `--decimate-max-faces` takes a count and
overrides the ratio outright.

**What it costs is the guarantee, and the size of that is measured.**
Log-interpolating each object's own probes to 0.3 puts **seven of the twelve over
the 0.1 cm budget** — 0.109, 0.110, 0.124, 0.134, 0.145, 0.150, 0.159 — the seven
being exactly the meshes whose search could only reach 1.56–2.30×. The budget is
still stated, still handed to pgs-decimate and still measured on the result, and
both directions are recorded along with the `prefer` in force, so a run that spent
more than a millimetre says so in its own record. **It is a reported number now,
not a bound.**

**Reinstating the bound means fixing what it measures, not searching harder.** The
gate reads 0.856–0.998 mm on the delivered meshes while `decimated_to_original` is
0.028–0.096 mm, 10–32× inside it. Gate on that direction, or on a percentile rather
than a max, and the objective both stops charging the budget for spike deletion and
starts varying with face count — which is what would let a search converge in two
or three rounds. Filed upstream; until then this stage verifies rather than
searches.

### Choosing the 0.1 cm budget

What the budget buys, on the three finished reconstructions in
`~/temp/herculaneum-decimate` (the same three behind educelab/pgs-recon!81):

| budget | faces in | faces out | ratio | orig→dec max | dec→orig max | fwd RMS | wall |
|---|---|---|---|---|---|---|---|
| 0.10 cm | 11.2–16.7M | 5.9–6.2M | 1.8–2.8× | 842–988 µm | **30–65 µm** | 1.4–1.9 µm | 36m–1h32m |
| 0.15 cm | 11.2–16.7M | 1.1–1.9M | 8.7–12.2× | 1150–1466 µm | **66–168 µm** | 4.6–8.1 µm | 20m–34m |
| 0.20 cm | 11.2–16.7M | 0.08–0.4M | 27–196× | 1986–1991 µm | **329–472 µm** | 13.6–27.8 µm | 37m–43m |

**The two maxima answer different questions, and only the second is about the
deliverable.** The budget bounds the *symmetric* deviation, whose larger direction
is `original_to_decimated` — original geometry left with nothing near it, which on
a refined mesh is overwhelmingly spikes being deleted. How far the surface we
actually ship moved is `decimated_to_original`, and the two run 4–31× apart.
Reading the gate alone overstates what decimation did by an order of magnitude.

**What 0.1 cm protects is a papyrus layer**, and saying so takes a defensible
depth-error figure. The reference surface is the mounting board the fragments sit
on: physically flat-ish, and it survives ground-plane removal. Two obvious ways to
measure its scatter are both wrong, and both were tried:

- fitting a **plane** charges the bed's own ~1 mm bow to the error — that bow is
  why pgs-recon fits a degree-2 surface — and gives 358–492 µm RMS;
- fitting a quadratic but keeping everything within 2 mm of it sweeps in the
  **fragments lying on the board**, whose relief is the very thing being measured
  against, and gives 343–480 µm. The tell was p50/RMS of 0.20–0.31 where a Gaussian
  gives 0.67 — right-skewed, i.e. contaminated.

`board_noise.py` rejects outliers iteratively (3× MAD, refitting each round; it
drops 12–16% of the band as fragments and mounts) and converges on:

| scale | RMS | p50 | p90 | what it is |
|---|---|---|---|---|
| vs. the robust quadratic | **55–86 µm** | 36–57 | 92–144 | correlated error |
| vertex vs. its neighbours | 9–16 µm | 5.5–6.3 | 15 | high-frequency noise |

The second row is contamination-proof by construction — blind to anything a
neighbourhood is smooth over — and agrees with the 17–25 µm rms this repo already
measured perpendicular to the bed, which is the check that the rejection worked.

So depth error is **~55–86 µm RMS correlated, ~10–16 µm high-frequency**. A papyrus
layer at 150–500 µm (often 150–300) is therefore only two to three times the error:
**marginally resolved, not unresolvable** — so a decimation that moved the surface
by a layer really would merge two. The budget's job is to keep the *worst*
displacement under a thin layer:

| budget | worst surface shift | vs. a 150 µm layer | vs. the depth error |
|---|---|---|---|
| 0.10 cm | 46–87 µm | a third to half of one | about equal |
| 0.15 cm | 66–168 µm | reaches one | up to 2× over |
| 0.20 cm | 329–472 µm | two to three | 4–6× over |

`shift` is `decimated_to_original`. The *typical* displacement is far smaller than
the worst: **1.2–2.2 µm RMS** at 0.1 cm, some 30–50× inside the depth error. It is
the worst point that binds, and at 0.1 cm it sits at about the measurement's own
uncertainty, which is a principled place for a bound. At 0.15 cm it passes a thin
layer. That agrees with the eye, which judged 0.15 visibly worse before any of this
was measured.

> An earlier version of this argument claimed a "crossover" where decimation starts
> displacing the surface as far as the mesh's own high-frequency content. **That is
> withdrawn** — the content is mostly noise, since fragments run only 1.3–1.5×
> rougher than the flat board (p50 8.1–8.4 µm vs. 5.5–6.3), so there are a couple of
> microns of real papyrus micro-relief in there and no more.

The same batch re-measured 0.1 cm under the old search, for reference:

| mesh | faces in | faces out | ratio | gate | surface shift | rounds | wall |
|---|---|---|---|---|---|---|---|
| PHerc0002Cr1 | 11,371,050 | 6,755,126 | 1.68× | 965 µm | 46 µm | 5 | 1.3 h |
| PHerc0009Cr5 | 11,133,709 | 5,391,525 | 2.07× | 896 µm | 66 µm | 8 | 1.6 h |
| PHerc0021Cr2 | 10,530,397 | 3,500,445 | 3.01× | 906 µm | 87 µm | 10 | 1.4 h |

PHerc0021Cr2 used all ten rounds without converging. These ratios are what a search
*found*, and are here as evidence for the budget rather than as what the stage now
delivers.

### Why decimate runs before ground-plane removal

Roughly half the refined mesh is ground that `finish` deletes (47–49% of faces over
three runs) and a further fifth to third is the flat board. That suggests removing
the ground first would let the object decimate harder. **It does not.** Decimating
the ground-plane-removed meshes at the same budget reaches the same object mesh:

| mesh | pre-GP ratio | post-GP ratio | gate, pre / post |
|---|---|---|---|
| PHerc0002Cr1 | 1.68× | 1.40× | 965.3 / 895.4 µm |
| PHerc0009Cr5 | 2.07× | 2.07× | 896.4 / 896.4 µm |
| PHerc0021Cr2 | 3.01× | 3.02× | 906.4 / 906.4 µm |

The gates agree to a tenth of a micron on two of three: the worst original vertex is
the *same vertex* either way, so it sits on the object, not on the ground. **The
ground was never what pinned the search.** Netting the ground out of the pre-GP
outputs lands within 0.2% of the post-GP face counts (2.79M vs 2.785M, 1.79M vs
1.770M).

So reordering buys nothing — and it would cost a first-class ground-plane *stage in
pgs-recon*, since there is no way to splice one of our tools between two of its
stages without rebinding a role in its manifest from outside. Overwriting `refine`'s
output in place would go unnoticed by its dirtiness check, which compares recorded
bindings rather than content, and would leave the manifest attributing our mesh to
`refine`.

### Why decimate shares the finish job

It first got a chain link of its own **so that its cost could be measured**, with
folding it into `finish`'s range named as the likely end state. The face target got
it there.

**What blocked the merge was the search, not the stage.** Merging would have put a
bounded 40-minute packaging tail behind an *unbounded* one under a single wall, so a
slow decimation would take publication with it — and decimations ran 36m–4h54m. One
round is bounded, so the objection is gone, and what is left is the same trade that
folded `coarsen` into `refine`.

`decimate` and `texture` are adjacent in pgs-recon's stage order, so this is one
contiguous range and needs no new machinery.

**What the merge costs, in the order the costs matter:**

- **The cores.** `pgs-decimate` is single-threaded and takes no `--threads`, so
  decimation runs one thread inside a 16-cpu allocation and idles fifteen for 10–35
  minutes — a quarter to a third of the merged job's wall, against the 3–8% the same
  argument cost on `refine`. This is the real price, it is larger here than there,
  and it is why the alternative on the table was to cut the stage to one cpu and keep
  the job. Merging forecloses that: the cores are `texture`'s and it needs them.
- **The separate peak.** Two stages in one call report a single high-water mark, so
  decimation's own peak is no longer recoverable from a job log. Affordable for the
  reason `coarsen`'s was: the model is settled rather than sampled (0.54 GiB per
  million input faces over 19 runs), so it is predicted from refine's face count.
  Per-stage *elapsed* survives the merge.
- **The fallback gets teeth.** If the input mesh cannot be found or its header cannot
  be read, `pgs-decimate` falls back to searching the deviation budget: 36m–4h54m.
  Under a separate job that cost one stage; under this one it takes packaging and
  publication with it. `--decimate-max-rounds` is how to bound it if that ever
  happens twice.

The half of the argument that *did* hold up is that the tail gets cheaper. `texture`
now runs 6m20s–19m9s against the 30m–43m it cost on undecimated meshes, and `finish`
as a whole is 34m–53m against 1h21m–1h28m.

> **Historical note.** This pipeline resolved the decimate ratio itself for one
> commit, reading refine's output mesh header inside the `finish` job, because a
> ratio of a mesh that does not exist yet cannot go on a submit-time command line.
> pgs-recon 2.0.0-alpha.9 (educelab/pgs-recon!89) does it inside the stage, and
> upstream's own default is this same `0.3` reached from the same twelve runs. The
> header reader, the manifest walk and the per-job appended flag are all gone.
>
> Until alpha.9 there was also no `--mvs-decimate` switch and a budget *was* the
> enable flag, so zeroing every budget was the only way out. A zero
> `--decimate-max-error` now means only "no deviation check".

## Texture budget

`TEXTURE_MAX_SIZE = 8192`, stated as `--texture-max-size` on pgs-recon and
`--max-texture-size` on the IR940 retexture. pgs-recon defaults both to `0`
(unbounded); on this capture that is a single 16384-square atlas.

**The cap is a delivery decision, not a quality one.** OpenMVS `TextureMesh`
answers a mesh whose atlas overruns the limit by building a **multi-chart** atlas —
several pages at the cap — rather than by resampling the surface into one smaller
page. What changes is how the same texels are packaged: an 8192 ceiling is what
downstream web delivery (WebGL) can be relied on to take, and a single oversized
texture is the thing it cannot.

**What it costs the pipeline is file count, in the recon stage.** A textured mesh
is now an OBJ, an `.mtl`, and an unspecified number of images named `<stem>.jpg`,
`<stem>1.jpg`, … (pgs-recon's `wavefront.duplicate_mtllib`, and `CopyTextures` in
`sfm_orient` for the centered mesh, which agree on that convention). Consequences
worth holding on to:

- Publication was already safe: the working directory is rsynced whole, so pages
  ship without being named. The dataset record was not, so each published mesh now
  carries a `<mesh>_sidecars` list — its `.mtl` and every page, hashed.
- **Nothing may reach for `<stem>.jpg` as the texture of a mesh.** That assumption
  was correct for every dataset before this and is wrong after it.
- `rt_reorder_texture` accepts a multi-chart mesh (`-i` is documented as taking
  exactly that) and writes a single ordered image, so `*_final.obj` stays one page.
  The multi-page meshes are `*_centered.obj` and `*_IR940.obj`.
- No container pin moves. `--texture-max-size` and `--max-texture-size` both
  predate the `alpha.10` pin, so every container this pipeline already accepts
  takes them.

The one figure in the repo that bears on the resolution is in
`spectral-selfcal-workplan.md`: the uncapped IR940 atlas allocates 40.3 µm/texel
against a 39.9 µm/px rig GSD, at 33.6% utilization. **That is about the atlas, not
about the cap** — the pages hold the same texels — but it is the number to
re-measure if the split ever turns out to cost utilization.

## Cheirality gate

The check exists because openMVG's global engine occasionally returns a
**cheirality-inverted** scene — every pose a proper rotation, but the structure
reflected through the camera centres so that it sits *behind* them. That is not a
gauge freedom, it is a wrong solve, and reprojection error cannot see it: a pinhole
projects a point at negative depth to the same pixel, so the sign cancels.

The run this was written against (`PHerc0002Cr1`, 2026-09-08) finished bundle
adjustment at 0.345934 px against a correct solve's 0.346034 — four significant
figures apart, in the wrong direction — and surfaced only twenty-three minutes
later, when `pgs-global-scaler` could not triangulate a single one of the 32
sample-square corners and exited 4 with `Not enough landmarks to estimate scale!`.

**The measurement separates the two cases completely**, so the 0.5 threshold is a
midpoint and not a tuned value:

| solve | median | >50% in front | <1% in front | min |
|---|---|---|---|---|
| inverted (the failure) | 0.000 | 0/840 | 611/840 | 0.000 |
| correct, no priors | 1.000 | 839/840 | 0/840 | 0.494 |
| correct, with pose priors | 1.000 | 839/840 | 0/840 | 0.482 |

**The median, not the minimum.** A correct solve has one pose sitting on the
threshold in both runs above, because a camera at the edge of the raster looks
across the bed rather than down at it and half the cloud falls behind it. Any gate
reading the tail would fire on a healthy scan.

**Why re-solve rather than fail.** The inversion is not a property of the data. Six
runs of `PHerc0002Cr1` — same images, same matches, same container, same arguments
— inverted twice:

| run | verdict | final RMSE | triplet estimates | scale factor |
|---|---|---|---|---|
| `recon_20260908_133515` | INVERTED | 0.345934 | 22,972 | — |
| `TEST_FLIP_1` | clean | 0.345983 | 22,976 | 0.001621 |
| `TEST_FLIP_2` | INVERTED | 0.345938 | 22,974 | — |
| `TEST_FLIP_3` (162249) | clean | 0.345927 | 22,972 | 26.168363 |
| `TEST_FLIP_3` (173108) | clean | 0.345948 | 22,963 | 2.649740 |
| `TEST_FLIP_4` | clean | 0.345946 | 22,969 | 5.561513 |

The solve is nondeterministic — the triplet estimates differ run to run from an
identical 641,745 triplets, and that differing subset is where the two outcomes part
company. The final RMSE spans 0.000056 px across all six, with the inverted runs
mid-pack, so **no reprojection figure could ever have separated them.**

**The gauge is not a health signal.** The four clean solves scale by 0.0016 to 26.17
cm/unit — a 16,000× spread — every one at `cv <6e-05`. `TEST_FLIP_1` has the same
runaway coordinates the first inverted run had and is nonetheless a perfectly good
solve, which is exactly why the gate reads cheirality rather than scale. Autoscale
absorbs the gauge in every case.

The re-solve is `pgs-recon --from sfm --to sfm --rerun`, because a solve that has to
be thrown away is recorded as a perfectly successful `sfm` and nothing about the
arguments changes to invalidate it.

**Why four retries.** At 1-in-3, three solves still lose 3.7% of jobs where five lose
0.4%, and the wall clock has room: `calibrate` measures ~24m against its `01:30:00`
request and a retry re-runs `sfm` alone at four to nine minutes, so even four land
near 1h12m from the slowest calibrate on record. That is what the `01:30:00` is sized
around, and the reason it is not the hour the unretried runs would justify. **That
1-in-3 rate is this scan's own, not the corpus's** — the twelve-scan batch it came
out of inverted once (~8%). It is sized for the prone end, where over-retrying costs
queue time nobody notices. Five inversions running is not a lottery and wants an
operator rather than a sixth draw.

## Cluster resolution

`--cluster` used to reach only accounts, partitions, gres and containers. The paths
were derived once, when `common` was imported, which was before any driver had read
its flag — so a `--cluster` run queued jobs on one cluster's queues against
another's filesystem, and said nothing. A driver now resolves its profile once, up
front, and hands it down as a value; there is no "active cluster" for the rest of the
process to consult or change.

## Ground removal

**Why `--drop-below-ground` rather than a bigger `--filter-cc-area`.** The bed's
fiducial squares reconstruct as shallow recesses under the bed, a few tenths below
its band rather than inside it, so ground removal cannot take them. They measure
0.51–2.84 cm², straddling the ~1 cm² a real fragment reads at, so any area threshold
that clears them eats the fragments the 0.5 default exists to keep. Which side of the
bed a component is on separates them completely — on three measured captures every
island topped out at −0.02 while the artifact reached +2.5 to +3.0, with not one of
its vertices below +0.02 — and the test needs no tolerance of its own, because ground
removal has already taken everything within `--gp-threshold` of the surface.

It is worth more than tidiness: the islands frame the artifact on a ~7.6 cm lattice,
so on one capture they inflated the kept geometry's bounding box by 1.4× in area, and
the orthographic reorder derives its sampling frame from that box — the difference is
spent on empty bed.

**Why `--gp-threshold`'s health band is 0.1–0.25.** The seven cm-scaled meshes the
default was tuned on report ~0.13. Above 0.4 the fit is refused outright: the
residuals have stopped hugging a sheet and are filling the band, which means the
surface bent into the object (uniform over the band would be 0.577).

**Why `--gp-threshold` is 0.02.** Noise perpendicular to the bed is 17–25 µm rms, so
0.02 cm is 8–12 sigma. 0.01–0.05 works. At 0.005 the fit was refused on four scans in
seven, and at 0.1 removal reached into the artifact on two in seven.

**Why `--filter-cc-area` is 0.5.** It sits under the ~1 cm² of a 1×1 cm fragment and
about 500× above the debris: on the Fackelmann tray's 16.7M-face mesh, the surface is
one 3315 cm² component and the other seven are under 0.001 cm² each.

## IR940 enhancement

Capture 1 is fixed-exposure on this rig, which puts the fragment inside raw
[0.063, 0.19] on every scan measured. `IR940_CONVERT_ARGS` spends its output range
there and compresses the mount and highlights above it.

## Registration gates

The expected standoff was validated on twelve datasets whose mesh Z extent ran
1.55–3.85 cm, and it varied by sd 0.395 cm across the corpus. The same camera serves
every band because the 940 and 1050 frames differ by a median of only 0.17–0.23 px.

## Web deployment

**Why the upload order is assets, then the index.** Each of `pipeline_deploy.py`'s
uploads is harmless alone; what makes the published catalog consistent is that no
index is ever uploaded before the assets it names. A run that dies between the
assets and the index has published files nothing points at, which is invisible
and self-corrects on the next run. The same run in the other order publishes an
index naming files that 404, which is visible to every visitor and corrects only
when someone notices. The index is one rsync of one file, which rsync writes to
a temporary name and renames, so the viewer never reads half of one.

Retraction is the same rule run backwards: the index without the object goes up
first, and its directories are deleted after, so a run that dies in between
leaves assets nothing references rather than an index entry that 404s. The
object stays in `deployed.json` until its directories are gone, so the next
run's retraction finishes the job.

Nothing about this is enforced by a type or a return value, so
`tests/test_web_deploy.py` asserts the recorded command order directly.

**Why `deployed.json` is written after the uploads, not before.** The record is
what stops an object being republished, so a record written first turns an upload
that then failed into an object that is never retried. Written last, the failure
mode is a redundant redeploy, which costs an rsync that transfers nothing.

**Why the state file lives in project storage.** It is the diff input *and* the
source the index is generated from, so losing it is not a missed record: the
next run would publish an index holding only that run's objects. It therefore
has to outlive scratch, which rules out the layout's shared dir. It lived in the
website repo while the deploy also committed the viewer index there; once the
web host began reading the catalog through a symlink, the repo left the deploy
entirely, and keeping it for one file would have kept its push credentials too.

It is not on the data host beside the catalog, where it could never drift from
what is served, because everything under the catalog root is public through the
web host's `data/` symlink.

**Why the deploy regenerates the index instead of merging catalogs.** An earlier
design had `preppy-merge-items` merging each new object into a local copy of the
served catalog, which meant keeping that copy — the whole corpus — on scratch,
and wanted an incremental mode added to preppy so a three-object delta did not
re-copy it. Generating the index from `deployed.json` removes the copy and the
preppy change at once: the job stages nothing, rsyncs each object straight out of
its own dataset directory, and writes an index that is a pure function of the
record. preppy's own merged `voyager/index.json` is not published at all; the
viewer reads only the tree at the catalog root.

**Why the UUID lookup is its own file.** A viewer that starts from the database
holds an object's EduceLab UUID and needs the manifest published for it. Adding
the UUID to `index.json`'s leaves would answer that only by walking the sidebar
tree, and would change a schema the website documents and owns; a flat map at the
catalog root answers it in one lookup and leaves the index alone.

A UUID is assigned to a single object, so the map is one-to-one and a collision
is refused before any upload: it means a dataset was built against the wrong
sample, or an object was republished under a new id while the old one is still
live. Either needs a person, and publishing one of the two would hide it.

The UUID is the one the webify dataset recorded, which is the one its parents
carried when they were processed. hercdb can later *replace* an artifact's UUID
(its `REPLACES` chain), and the map is not rewritten when that happens — the
deploy reads no database. A consumer resolving from hercdb should look up the
artifact's whole chain, as hercdb's own dataset queries do, not only its current
UUID.

**Why `--delete` is scoped to an object's own directory.** preppy mints hashed
asset names, so a rebuilt object's new files land beside the old ones and the old
ones are never overwritten. Something has to collect them, and a per-object
`--delete` does it at exactly the moment the new manifest goes up. Scoped, so a
mistaken batch can damage only the objects in it; a `--delete` at the catalog
root would treat every object not in this run as deleted.

Retraction deletes with `ssh <host> rm -rf` on the object's two directories
rather than an rsync `--delete` from an empty source, whose filter rules would
make a mistake reach the whole of `voyager/`. The id is required to be one
ordinary path component before anything runs. It assumes a shell on the data
host, which `--rsync-path 'mkdir -p ... && rsync'` already does.

**Why retraction is capped.** A retraction is recoverable — the datasets are
still archived — but only by re-staging each object through Globus, so a wrong
one is a catalog that stays dark for hours. The likely wrong one is not a typo
but a work-list that came back short, which the job cannot tell from a real mass
retraction. So past `--max-retract` it refuses, before any upload, and a person
decides. The scheduled caller applies its own, list-aware guard; this one is
what still holds when that caller has a bug or the run is by hand.

The window this opens is one revalidation long: manifests and the index are served
`no-cache` and assets `immutable`, so a client holding a manifest whose assets
have just been collected re-fetches the manifest before the next asset. Widening
it means `preppy --prune --prune-keep N` and dropping the per-object `--delete`.

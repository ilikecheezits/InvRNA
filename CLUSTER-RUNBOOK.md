# Cluster runbook

**Read this first.** It is the entry point for running the benchmark campaign
and is written to be followed in order. Everything needed is already in the
repository; nothing below requires design decisions.

Reading order:

1. this file — what to run, in what order, and what to do when something fails
2. `benchmark/README.md` — the preregistration: frozen outcome, frozen targets,
   analysis plan, and §8, the table that says what each result means
3. `PUBLICATION-CHECKLIST.md` — what reviewers will ask for and what answers it

---

## 0. The one rule

**Submit all four arms in the same allocation.** This is the only irreversible
scheduling decision here. If the headline comparison does not favour the
policy, the window-1 ablation arm becomes the paper's remaining contribution —
and collecting it afterwards means queueing for compute a second time. It is
one method on the same targets, so it is cheap. Do not defer it.

---

## 1. Pre-flight (about an hour, do not skip)

**Why this step exists.** Everything in this repository was developed and
tested on a laptop with no GPU and no SAMFEO checkout. Two paths therefore
reached the cluster **never having been executed**:

* **The GPU path.** torch ran CPU-only locally, so `cfg.resolved_device()`
  has never returned a CUDA device in anger, and no policy has trained on a
  GPU here. The code paths are exercised (the smoke test trains a policy, and
  a CPU-parity run uses the same code with `--device cpu`), but CUDA itself
  is unverified.
* **SAMFEO actually running.** The adapter is tested against its own
  self-test, and its absence is handled gracefully, but no SAMFEO subprocess
  has ever been launched from this harness.

Everything else is tested: the smoke test passes in two environments, 45 unit
and edge-case assertions pass, a two-arm dress rehearsal produced correctly
separated results, and the paper builds against generated macros.

So this step is not a formality. It is where those two unknowns are resolved,
in the first hour, rather than after the allocation has been spent.

```bash
# a. Fetch the headline comparator. It is not vendored.
tools/fetch_samfeo.sh            # clones and pins shanry/SAMFEO into $RNAGFN_DATA

# b. Confirm the environment and that SAMFEO is visible.
make check                       # runs run.py smoke; prints comparator availability
```

`make check` must end with `all checks passed`. It also prints one line per
external comparator. **SAMFEO must report as available.** If it does not, the
campaign still runs — SAMFEO skips gracefully rather than crashing — but it is
the comparator the paper is measured against, and its absence is the single
reviewer-critical gap. Fix it before submitting, not after.

LEARNA reporting as unavailable is expected and fine. It needs a TensorFlow 1.4
/ Python 3.6 environment that is deliberately not part of this project's; the
adapter ships so the comparison is possible, not required. It is off by default.

```bash
# c. Pilot: 4 targets x 2 seeds x 5 methods, 60 s each (~40 min).
bash benchmark/pilot.sh              # or: bash benchmark/pilot.sh 120 results/pilot
```

It writes to `results/pilot/`, a subdirectory, so it cannot pool into the
campaign's results. Set `RNAGFN_PY` to pick the interpreter.

The pilot exists to catch the two outcomes that can force a second allocation,
**before** 300 node-hours are spent:

* **Seed variance too wide to separate anything.** If two seeds already
  disagree wildly at a short budget, raise the seed count now, not after a
  hundred jobs. (Row 11 of `benchmark/README.md` §8.)
* **SAMFEO failing or timing out on long targets.** (Row 12.)

A comparator that crashes no longer costs the whole cell — the failure is
recorded as a row and the other methods keep their results — but a comparator
that crashes *every* cell still has to be fixed.

---

## 2. The campaign

```bash
make campaign        # prints the grid size and the exact sbatch lines
```

It prints `--array=0-99` (20 frozen targets x 5 seeds) and four submissions.
Submit all of them:

| Arm | Partition | Tag | What it answers |
|---|---|---|---|
| main | GPU | *(none)* | the headline, on the hardware each method would really use |
| cpuparity | CPU | `cpuparity` | is the method better, or is it the GPU? |
| markov | GPU | `markov` | does long-range context explain any advantage? |
| eterna | CPU | — | the external benchmark, per method |
| hitrate | CPU | — | the **independent** difficulty estimate |

`hitrate` is not optional. The crossover test needs a difficulty estimate that
does not come from the comparison it is testing; reading difficulty off the
budget runs is circular and `run.py crossover` will refuse to do it.

### Cost

Per array task (one target, one seed) at the 600 s budget: 7 methods x 600 s,
plus up to 60 s of unique-MFE verification each, is **1.3–1.5 hours**. This is
budget-bound, not length-bound, so a 193 nt target costs the same as a 12 nt one.

| Arm | Tasks | Node-hours |
|---|---|---|
| main (GPU) | 100 | ~140 |
| cpuparity (CPU) | 100 | ~140 |
| markov (GPU, 1 method) | 100 | ~18 |
| eterna | 10 shards | ~3 |
| hitrate | 8 shards | ~4 |
| **Total** | | **~305** |

Wall-clock is `1.4 h x ceil(100 / array concurrency)`. At 20 concurrent tasks
that is roughly 7–8 hours per array, and the GPU and CPU arrays run on
different partitions at the same time — about a day including queue, not weeks.

---

## 3. Analysis

```bash
make analysis        # compare, crossover, tables, figures+export, then summary
```

Every one of those targets depends on `verify`, so it runs first and runs once.

`verify` re-folds every stored design and **everything downstream depends on
it**. If it reports any failure, stop: a design that does not re-fold means the
results cannot be trusted, and no table should be built until that is
explained.

`crossover` is allowed to fail in the Makefile. `Error 1 (ignored)` there means
"`hitrate` has not run yet", not "broken" — the line above it says which.

Analysis commands default to `--arm main`. Pass `--arm cpuparity` or
`--arm markov` for the others. **Arms share method labels and must never be
pooled**; this is why the arm is a column in every table and in the CSV export.

Everything in `csv/`, `figures/` and `paper/generated/` is regenerated by this
step. Stale copies of all three are currently in the tree from the pre-campaign
code and will be overwritten by name where names still match.

---

## 4. What is already quarantined

`results-superseded/` holds 33 result files from before the 2026-12-20 harness
corrections — the `budget`, `eterna` and `hitrate` families. They were moved
out of `results/` because `load()` collects files by filename prefix, so they
would otherwise have been pooled into the new campaign's `main` arm and
silently averaged into the primary outcome. See that directory's README for why
they cannot be reused.

`results/` still contains `sweep_*`, `amortized_*` and `designability.json`.
The campaign does **not** regenerate these and they remain live inputs to fig3
and the summary. Leave them.

`results/old/` is an older archive, untouched and not read by anything
(`load()` does not recurse).

---

## 5. When the results come back

Four things remain, and none of them are cluster work:

1. **Clear the eight `\remeasure{}` flags in `paper/proposal.tex`.** Every claim
   resting on a stale number is flagged and renders in red bold in the PDF, so
   none can be missed. They cover the abstract headline, every row of the budget
   table, the RNAinverse overrun, the Eterna GFlowNet claim, the 43/74 count,
   the puzzle 72 control, the diversity claim, and the SAMFEO absence.
2. **Author contributions**, `paper/proposal.tex:982` — currently
   `[to be completed]`.
3. **The repository URL** in Data and code availability — currently
   `[repository URL to be added on acceptance]`. Most venues want a real
   archive (a Zenodo DOI or similar).
4. **The write-up**, including which framing the results support. Do not argue
   this after the fact: `benchmark/README.md` §8 decides it in advance, and 9 of
   its 12 rows need no new runs.

Numbers reach the prose through `paper/generated/macros.tex`, which
`make tables` writes. Write `\NTargets` and `\BoltzmannRatioRange`, never a
typed-in number — that is what keeps the paper and the results from drifting
apart. `make tables` refuses to emit duplicate macro definitions rather than
letting the LaTeX build fail later.

---

## 6. Failure modes worth recognising

| Symptom | Meaning |
|---|---|
| `make check` ends without `all checks passed` | Stop. Do not submit. |
| `no SAMFEO checkout at ...` | Run `tools/fetch_samfeo.sh`. |
| `learna not found` | Expected. LEARNA is off by default. |
| `crossover ... Error 1 (ignored)` | `hitrate` has not run yet. |
| `invalid choice: 'adaptive'` | The method key is `adaptive_walk`. Unknown names are rejected on purpose, so a typo cannot silently drop a method from every cell. |
| `no rows in arm 'X'; arms present: [...]` | The tag is the arm name; use one that is listed. |
| A method row says `FAILED: ...` | That method crashed; its row is excluded from every statistic rather than counted as zero. The rest of the cell is intact. |
| `verify` reports any failure | Stop and explain it before building any table. |
| `not in the catalogue (raise --max-length?)` | The frozen list reaches 193 nt; pass `--max-length 200`, as `make campaign` does. |

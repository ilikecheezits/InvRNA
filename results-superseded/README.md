# Superseded results — do not analyse these

33 result files produced **before** the harness corrections of 2026-12-20.
They are kept because the current `paper/proposal.pdf` was built from them and
because they are the evidence for the bugs described below. They are **not**
inputs to the new campaign.

They were moved out of `results/` because `run.py`'s `load()` collects files by
filename prefix. Left in place, `budget_*.json` (which carry `tag=""`, i.e. the
`main` arm) and `hitrate_*.json` would have been pooled with the new campaign's
output and silently averaged into the primary outcome.

## Why they cannot be reused

* **Shared folding cache.** Methods ran against one oracle, so a sequence
  folded by an earlier method was free for a later one. Every per-second rate
  is inflated by an amount that depends on run order.
* **RNAinverse batch bug.** The budget harness calibrated a batch size and
  applied it to `RNA.inverse_fold`, issuing 2,048 restarts per yielded batch.
  The method could not stop at the budget and overran it (to 4,799 s against
  600 s in one recorded run).
* **No unique-MFE check.** Acceptance was MFE-tie only, which is not the
  campaign's primary outcome.
* **One seed, no replication**, and filenames that did not carry the seed, so
  array cells overwrote each other.
* **`hitrate_*`**: 2,000 samples per target; the campaign uses 20,000.

## What replaces each family

| Superseded | Replaced by |
|---|---|
| `budget_*.json` | the four campaign arms (`main`, `cpuparity`, `markov`) |
| `eterna_*.json` | `run.py eterna --method ...`, method recorded per row |
| `hitrate_*.json` | `run.py hitrate --n-samples 20000` |

`results/` still holds `sweep_*`, `amortized_*` and `designability.json`, which
the campaign does **not** regenerate and which remain live inputs to fig3 and
the summary.

#!/usr/bin/env python
"""SAMFEO (Zhou et al. 2023) as a comparator in this project's budget harness.

SAMFEO is the comparator that matters: unlike the combinatorial samplers it
targets the same question this project does -- many successful designs for one
structure -- and it reports both MFE-tie and unique-MFE solution counts. It is
a separate program, so it is driven here as a subprocess rather than imported,
and nothing it reports is taken on trust: every sequence it returns goes back
through this project's own FoldingOracle under the same acceptance rule as
every other method's output.

Interface, from the upstream repository (shanry/SAMFEO):

    echo "<structure>" | python main.py --online --step N --start S

* online mode reads one structure per line from stdin and designs each in turn;
* randomness is seeded as 2020 + start * 2021 and nothing else varies, so two
  invocations with the same --start return byte-identical designs. Restarts
  therefore have to walk --start, which is what `candidates_samfeo` does;
* each structure writes results_<timestamp>_<random>.json into the working
  directory, holding "mfe" (every sequence whose MFE ties with the target),
  "umfe" (the subset with the target as unique MFE) and "kbest" (the frontier).
  Only the last five of each are printed, so the JSON is read, not the stdout.

Install:  tools/fetch_samfeo.sh     (clones upstream into $RNAGFN_DATA/SAMFEO)
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import rnagfn as R

# How many search iterations one SAMFEO restart gets. Upstream's default of
# 5,000 can run for many minutes on a long target, and the harness cannot
# interrupt a restart once it starts -- so the budget comparison sets this
# small enough that a restart is short relative to the budget, and records the
# value it used. Override with $SAMFEO_STEP.
DEFAULT_STEP = int(os.environ.get("SAMFEO_STEP", 500))

SEQUENCE = re.compile(r"^[ACGU]+$")


def samfeo_root() -> str:
    """Where the upstream checkout lives; $SAMFEO_ROOT wins if set."""
    return os.environ.get(
        "SAMFEO_ROOT", os.path.join(R.DATA_ROOT, "SAMFEO"))


def available() -> tuple[bool, str]:
    """Is SAMFEO runnable here? Returns (ok, explanation)."""
    root = samfeo_root()
    script = os.path.join(root, "main.py")
    if not os.path.isfile(script):
        return False, (f"no SAMFEO checkout at {root} -- run "
                       f"tools/fetch_samfeo.sh")
    try:
        import RNA                                            # noqa: F401
    except ImportError:
        return False, "ViennaRNA is not importable, which SAMFEO needs"
    return True, f"SAMFEO at {root}"


def version() -> dict:
    """Pin the comparator: the exact commit that produced the numbers."""
    root = samfeo_root()
    info = {"root": root, "step": DEFAULT_STEP}
    try:
        info["commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, check=True).stdout.strip()
    except Exception:
        info["commit"] = "unknown"
    return info


def run_once(structure: str, start: int, step: int = DEFAULT_STEP,
             objective: str = "pd", k: int = 10, temperature: float = 1.0,
             timeout: float | None = None) -> dict:
    """One SAMFEO restart. Returns the parsed results JSON (plus `stdout`).

    Runs in a throwaway directory because upstream writes its results file
    into the working directory: a shared one would leave this function picking
    results out of a pile written by other restarts.
    """
    root = samfeo_root()
    workdir = tempfile.mkdtemp(prefix="samfeo_")

    try:
        completed = subprocess.run(
            [sys.executable, os.path.join(root, "main.py"), "--online",
             "--step", str(step), "--start", str(start),
             "--object", objective, "--k", str(k),
             "--t", str(temperature)],
            input=structure + "\n", capture_output=True, text=True,
            cwd=workdir, timeout=timeout,
            # Upstream imports from its own package directory.
            env={**os.environ, "PYTHONPATH": root},
        )

        produced = sorted(glob.glob(os.path.join(workdir, "results_*.json")))
        payload: dict = {"stdout": completed.stdout[-4000:],
                         "stderr": completed.stderr[-4000:],
                         "returncode": completed.returncode}
        if produced:
            with open(produced[-1]) as handle:
                payload.update(json.load(handle))
        return payload
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def harvest(payload: dict, length: int) -> list[str]:
    """Every design in one restart's output, before any verification.

    Takes the "mfe" list (SAMFEO's own solutions), the frontier, and the named
    bests. Also scrapes the stdout as a fallback, so a restart whose JSON
    failed to appear still contributes rather than silently scoring zero.
    """
    found: list[str] = []

    for key in ("mfe", "umfe"):
        found.extend(s for s in payload.get(key, []) if isinstance(s, str))
    for entry in payload.get("kbest", []):
        if isinstance(entry, dict) and isinstance(entry.get("seq"), str):
            found.append(entry["seq"])
    for key in ("ned_best", "prob_best", "dist_best"):
        pair = payload.get(key)
        if isinstance(pair, (list, tuple)):
            found.extend(s for s in pair if isinstance(s, str))

    if not found:
        for token in re.findall(r"[ACGU]{%d}" % length, payload.get("stdout", "")):
            found.append(token)

    ordered, seen = [], set()
    for seq in found:
        seq = seq.strip().upper().replace("T", "U")
        if len(seq) == length and SEQUENCE.match(seq) and seq not in seen:
            seen.add(seq)
            ordered.append(seq)
    return ordered


def candidates_samfeo(oracle, rng, batch_size: int = 1, step: int | None = None,
                      objective: str = "pd"):
    """Budget-harness generator: one SAMFEO restart per yield.

    `batch_size` is ignored (`R.FIXED_BATCH`), for the same reason as
    RNAinverse: a restart is an uninterruptible subprocess, so one per yield is
    the finest granularity at which the harness can respect the budget.

    The restart index comes from `rng`, so a replicate with a different seed
    walks a different stretch of SAMFEO's own seed sequence instead of
    repeating the identical deterministic design.
    """
    ok, why = available()
    if not ok:
        raise RuntimeError(why)

    start = int(rng.integers(0, 1_000_000))
    step = step or DEFAULT_STEP

    while True:
        payload = run_once(oracle.target, start=start, step=step,
                           objective=objective)
        designs = harvest(payload, oracle.length)
        start += 1

        if designs:
            yield np.array([R.sequence_to_array(s) for s in designs])
        else:
            # Still yield, so the harness gets to check the clock: a restart
            # that found nothing is a real (and reportable) outcome.
            yield np.zeros((0, oracle.length), dtype=np.int64)


if __name__ == "__main__":
    ok, why = available()
    print(why)
    if ok:
        print(json.dumps(version(), indent=1))
        target = sys.argv[1] if len(sys.argv) > 1 else "(((.(((....))).)))"
        payload = run_once(target, start=0, step=50)
        designs = harvest(payload, len(target))
        print(f"{len(designs)} designs from one 50-step restart on {target}")
        for seq in designs[:5]:
            print("  ", seq)

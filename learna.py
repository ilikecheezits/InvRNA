#!/usr/bin/env python
"""LEARNA / Meta-LEARNA (Runge et al. 2019) as a comparator, if it will run.

Why this file exists but is not in the default method list
----------------------------------------------------------
A reviewer is entitled to ask whether the advantage is about GFlowNets or
merely about learning something, and LEARNA is the obvious learned comparator.
But upstream (`learna_tools`, the only packaged release, 0.1.0, 2024) pins
TensorFlow 1.4.0 and Python 3.6. Neither has wheels for a current interpreter,
so it needs a legacy conda environment built beside the main one -- which is a
real cost and a real risk of never working at all.

The judgement taken here: SAMFEO (2023) is the stronger comparator and targets
exactly this paper's objective, many designs per structure, so it carries the
head-to-head. This adapter is written and ready so that LEARNA can be added
without redesigning anything, and the paper states the reason it is absent
rather than passing over the question.

Running it
----------
    conda create -n learna python=3.6
    conda activate learna
    pip install learna-tools
    which learna            # -> export LEARNA_BIN=/path/to/learna

Then, from the main environment:

    LEARNA_BIN=/path/to/learna python run.py budget --methods learna ...

The subprocess runs under its own interpreter, so the legacy environment never
has to coexist with this project's.

Fairness note
-------------
LEARNA is built to find *a* solution per puzzle, not many. Comparing it on
"distinct solutions in a fixed budget" is a use it was not tuned for, so
`--num_solutions` is set high and every candidate it reports is harvested, not
just its final answer. That is the most favourable fair reading of its output.
Any paper reporting this comparison should say so in as many words.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import numpy as np

import rnagfn as R

# Seconds per LEARNA invocation. The harness can only stop between yields, so
# this is also the granularity at which the budget is respected.
DEFAULT_TIMEOUT = float(os.environ.get("LEARNA_TIMEOUT", 30))

# Candidates requested per invocation. High on purpose: see the fairness note.
DEFAULT_SOLUTIONS = int(os.environ.get("LEARNA_SOLUTIONS", 100))

VARIANTS = ("learna", "meta-learna", "meta-learna-adapt")


def learna_binary(variant: str = "learna") -> str | None:
    """$LEARNA_BIN wins; otherwise whatever is on PATH."""
    if variant == "learna" and os.environ.get("LEARNA_BIN"):
        return os.environ["LEARNA_BIN"]
    override = os.environ.get(f"{variant.upper().replace('-', '_')}_BIN")
    return override or shutil.which(variant)


def available(variant: str = "learna") -> tuple[bool, str]:
    binary = learna_binary(variant)
    if not binary:
        return False, (f"{variant} not found: build the legacy environment "
                       f"(see learna.py) and set $LEARNA_BIN")
    return True, f"{variant} at {binary}"


def version(variant: str = "learna") -> dict:
    binary = learna_binary(variant)
    info = {"variant": variant, "binary": binary,
            "timeout": DEFAULT_TIMEOUT, "num_solutions": DEFAULT_SOLUTIONS}
    try:
        info["help"] = subprocess.run([binary, "--help"], capture_output=True,
                                      text=True, timeout=60).stdout[:400]
    except Exception as error:
        info["help"] = f"unavailable: {error}"
    return info


def run_once(structure: str, variant: str = "learna",
             timeout: float = DEFAULT_TIMEOUT,
             num_solutions: int = DEFAULT_SOLUTIONS,
             hamming_tolerance: int = 0) -> str:
    """One invocation. Returns stdout; a timeout returns what it printed."""
    binary = learna_binary(variant)
    command = [binary, "--target_structure", structure,
               "--num_solutions", str(num_solutions),
               "--timeout", str(int(timeout))]
    if hamming_tolerance:
        command += ["--hamming_tolerance", str(hamming_tolerance)]

    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=timeout + 30)
        return completed.stdout
    except subprocess.TimeoutExpired as expired:
        # Its own --timeout should have fired first; if it did not, keep
        # whatever it managed to print rather than scoring the restart zero.
        output = expired.stdout or b""
        return output.decode() if isinstance(output, bytes) else output


def harvest(stdout: str, length: int) -> list[str]:
    """Every sequence of the right length LEARNA printed, deduplicated.

    Upstream prints a table whose columns have shifted between versions, so
    this scrapes for nucleotide strings of the target's length rather than
    trusting a column position. Over-collection is safe: the oracle verifies
    every one, and a non-solution is simply discarded.
    """
    seen, found = set(), []
    for token in re.findall(r"\b[ACGU]{%d}\b" % length, stdout.upper()):
        if token not in seen:
            seen.add(token)
            found.append(token)
    return found


def candidates_learna(oracle, rng, batch_size: int = 1,
                      variant: str = "learna",
                      timeout: float = DEFAULT_TIMEOUT):
    """Budget-harness generator: one LEARNA invocation per yield."""
    ok, why = available(variant)
    if not ok:
        raise RuntimeError(why)

    while True:
        stdout = run_once(oracle.target, variant=variant, timeout=timeout)
        designs = harvest(stdout, oracle.length)

        if designs:
            yield np.array([R.sequence_to_array(s) for s in designs])
        else:
            yield np.zeros((0, oracle.length), dtype=np.int64)


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else "learna"
    target = sys.argv[2] if len(sys.argv) > 2 else "...(((((....)))))..."

    ok, why = available(variant)
    print(why)
    if ok:
        stdout = run_once(target, variant=variant, timeout=20,
                          num_solutions=10)
        designs = harvest(stdout, len(target))
        print(f"{len(designs)} candidate(s) from a 20 s {variant} run")
        for sequence in designs[:5]:
            print("  ", sequence)
        if not designs:
            print("\n--- stdout, for working out the output format ---")
            print(stdout[:2000])

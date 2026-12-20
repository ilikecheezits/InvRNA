#!/usr/bin/env python
"""Every experiment and figure in this project, behind one command.

    python run.py smoke                      # end-to-end check, run this first
    python run.py hitrate --n-samples 20000
    python run.py designability
    python run.py budget --seconds 600       # the decisive experiment
    python run.py sweep --list               # how many array tasks
    python run.py sweep --task-id 7
    python run.py amortized --family junction
    python run.py eterna --method gflownet_training --shard 0 --n-shards 10
    python run.py compare --reference 'SAMFEO (Zhou et al. 2023)'
    python run.py tables                     # the paper's numbers, from the data
    python run.py verify                     # re-fold every saved solution
    python run.py figures
    python run.py summary

Every subcommand writes one self-describing JSON to --out (default results/).
Nothing reads another subcommand's output at runtime except to pick targets,
and that always falls back -- which is what lets them run as independent Slurm
jobs, in any order, sharded across an array.

torch is imported only by the subcommands that need it, so hitrate /
designability / eterna run on a CPU partition with no GPU build installed.
"""
from __future__ import annotations

import argparse
import getpass
import itertools
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time

import numpy as np

import rnagfn as R

HARD_FALLBACK = ["junction_d4_s3", "junction_d5_s3", "junction_d3_s3",
                 "chain_m4_s4"]

# The frozen benchmark target list. Written once, before the comparison runs,
# and read by default from then on -- a target set chosen after seeing results
# is not a target set, it is an outcome.
TARGET_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "benchmark", "targets.txt")


# --------------------------------------------------------------------------
# Result files
# --------------------------------------------------------------------------
def metadata(args) -> dict:
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": socket.gethostname(), "user": getpass.getuser(),
        "python": platform.python_version(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
        "args": {k: v for k, v in vars(args).items() if k != "func"},
    }
    try:
        meta["git"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True,
            text=True, check=True, cwd=os.path.dirname(os.path.abspath(__file__))
        ).stdout.strip()
    except Exception:
        meta["git"] = "unknown"
    try:
        import RNA
        meta["viennarna"] = RNA.__version__
    except ImportError:
        pass
    if "torch" in sys.modules:
        import torch
        meta["torch"] = torch.__version__
        meta["gpu"] = (torch.cuda.get_device_name(0)
                       if torch.cuda.is_available() else None)
    return meta


def save(payload: dict, args, name: str, tag: str = "") -> None:
    os.makedirs(args.out, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(args.out, f"{name}{suffix}.json")
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=1, default=str)
    print(f"wrote {path}")


def load(out_dir: str, prefix: str) -> list[dict]:
    """Every JSON whose name starts with `prefix`; missing shards are fine."""
    if not os.path.isdir(out_dir):
        return []
    found = []
    for filename in sorted(os.listdir(out_dir)):
        if filename.startswith(prefix) and filename.endswith(".json"):
            with open(os.path.join(out_dir, filename)) as handle:
                found.append(json.load(handle))
    return found


def hit_rate_rows(out_dir: str) -> list[dict]:
    seen, rows = set(), []
    for payload in load(out_dir, "hitrate"):
        for row in payload.get("rows", []):
            if row["target"] not in seen:
                seen.add(row["target"])
                rows.append(row)
    return rows


def sweep_records(out_dir: str, policy: str = "full-history") -> list[dict]:
    """Sweep records for ONE policy, tagged with which policy they came from.

    The Markov ablation writes sweep_markov_task*.json, which `load` picks up
    under the same "sweep" prefix. Pooling the two averages a window-1 run
    into the full-history number for every target they share, so every reader
    of the sweep goes through here -- the alternative is a filter that is
    remembered in one place and forgotten in another.

    `policy` is "full-history", "markov", or "all".
    """
    records = []

    for payload in load(out_dir, "sweep"):
        fallback = (payload.get("meta", {}).get("args", {})
                    .get("attention_window"))

        for record in payload.get("records", []):
            window = record.get("attention_window", fallback)
            label = "markov" if window == 1 else "full-history"

            if policy in (label, "all"):
                records.append({**record, "attention_window": window,
                                "policy": label})

    return records


def rank_hardest(out_dir: str, n: int) -> list[str] | None:
    """Rank by the BEST baseline, not uniform alone: many targets tie at
    exactly zero on uniform, and an arbitrary tiebreak can land on one where
    the Boltzmann sampler still works perfectly well."""
    rows = hit_rate_rows(out_dir)
    if not rows:
        return None
    rows.sort(key=lambda r: r.get("best_baseline", 1.0))
    return [r["target"] for r in rows[:n]]


def hamming_spread(solutions: np.ndarray, cap: int = 200) -> float:
    """Mean pairwise Hamming distance over the solutions found.

    Diversity is the whole point of a sampler, so a distinct count alone is
    not enough: 200 solutions one mutation apart from each other are not the
    same result as 200 spread across the space. Capped because this is
    quadratic and the estimate stops moving well before 200.
    """
    sample = np.atleast_2d(np.asarray(solutions))[:cap]

    if len(sample) < 2:
        return float("nan")

    differs = sample[:, None, :] != sample[None, :, :]
    distances = differs.sum(axis=2)
    upper = np.triu_indices(len(sample), k=1)

    return float(distances[upper].mean())


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def cmd_hitrate(args) -> None:
    """How often is a merely-compatible sequence actually a solution?"""
    targets = R.load_targets(include_taneda=not args.no_taneda,
                             max_length=args.max_length)
    names = sorted(targets)[args.shard::args.n_shards]
    print(f"shard {args.shard}/{args.n_shards}: {len(names)} targets")

    rng = np.random.default_rng(args.seed + args.shard)
    rows, started = [], time.time()

    for name in names:
        structure = targets[name]
        oracle = R.FoldingOracle(structure, workers=args.workers)

        worst = R.soundness_gate(oracle, R.sample_uniform, args.gate_samples, rng)
        if worst < -R.HIT_TOLERANCE:
            print(f"{name}: DROPPED (folder missed the target, {worst:+.3f})")
            continue

        row = {"target": name, "structure": structure,
               "length": len(structure), "pairs": R.n_pairs(structure),
               "source": "Rfam" if name.startswith("taneda") else "synthetic"}

        for key, sampler in R.SAMPLERS.items():
            solutions, drawn, gc_total = [], 0, 0.0
            while drawn < args.n_samples:
                size = min(args.chunk, args.n_samples - drawn)
                seqs = sampler(oracle.table, size, rng)
                hit = oracle.hits(seqs)
                if hit.any():
                    solutions.append(seqs[hit])
                gc_total += float(np.isin(seqs, [R.C, R.G]).mean()) * size
                drawn += size

            found = (np.concatenate(solutions) if solutions
                     else np.zeros((0, oracle.length), dtype=np.int64))
            row[f"{key}_hit"] = len(found) / args.n_samples
            row[f"{key}_distinct"] = int(len(np.unique(found, axis=0))) \
                if len(found) else 0
            row[f"{key}_gc"] = gc_total / args.n_samples

        row["best_baseline"] = max(row[f"{k}_hit"] for k in R.SAMPLERS)
        rows.append(row)
        print(f"{name:<22} " + "  ".join(
            f"{k} {row[f'{k}_hit'] * 100:6.2f}%" for k in R.SAMPLERS))

    R.FoldingOracle.shutdown_pools()
    save({"experiment": "hitrate", "meta": metadata(args),
          "n_samples": args.n_samples, "seconds": time.time() - started,
          "rows": rows}, args, "hitrate",
         args.tag or (f"shard{args.shard:02d}" if args.n_shards > 1 else ""))


def cmd_designability(args) -> None:
    """Are the zero-hit targets actually solvable?

    A 0% hit rate only means something if the target can be solved at all --
    some structures are provably undesignable, and for those 0% is correct.
    Every solution is independently re-verified; the search's own bookkeeping
    is never trusted.
    """
    catalogue = R.load_targets(include_taneda=not args.no_taneda,
                               max_length=args.max_length)
    names = args.targets or rank_hardest(args.out, args.n_targets)
    if names is None:
        print("no hitrate results found; using the built-in hard list")
        names = HARD_FALLBACK
    names = [n for n in names if n in catalogue]

    rng = np.random.default_rng(args.seed)
    rows = []

    for name in names:
        oracle = R.FoldingOracle(catalogue[name], workers=args.workers)
        started = time.time()
        solutions, best_gap = R.adaptive_walk(oracle, rng,
                                              n_walkers=args.n_walkers,
                                              n_steps=args.n_steps)
        reverified = int(oracle.hits(solutions).sum()) if len(solutions) else 0
        elapsed = time.time() - started

        rows.append({"target": name, "structure": catalogue[name],
                     "designable": len(solutions) > 0,
                     "n_distinct": int(len(solutions)),
                     "reverified": reverified, "best_gap": best_gap,
                     "seconds": elapsed,
                     "examples": [R.array_to_sequence(s)
                                  for s in solutions[:5]]})
        verdict = (f"DESIGNABLE -- {len(solutions)} distinct "
                   f"(re-verified {reverified}/{len(solutions)})"
                   if len(solutions)
                   else f"none found; best gap {best_gap:.2f} kcal/mol")
        print(f"{name:<22} {verdict}   [{elapsed:.0f}s]")

    R.FoldingOracle.shutdown_pools()
    save({"experiment": "designability", "meta": metadata(args), "rows": rows},
         args, "designability", args.tag)


def identity_tag(*parts) -> str:
    """Join the things that identify a run into one filename fragment.

    Every component of a run's identity goes in -- the arm's tag, the target,
    the seed, the method -- because anything left out makes two different runs
    share a filename, and the second one to finish silently replaces the
    first. That has happened twice in this project: once when an array's cells
    all wrote budget_<target>.json without the seed, and once when a tag
    REPLACED the target so that a twenty-target arm wrote a single file.

    A tag names the arm, not the cell, so it qualifies the identity rather
    than standing in for it.
    """
    return "_".join(str(part) for part in parts if part not in (None, ""))


def prespecified_targets(args, catalogue: dict) -> list[str]:
    """Which targets the comparison runs on, in a fixed order.

    Priority: an explicit --target, then a --targets-file, then the frozen
    benchmark list if one exists, and only then the hardest target by baseline
    hit rate. That last route is the one to avoid for the headline: ranking
    targets by the same baseline rates that go on to enter the comparison
    selects for targets where the baseline had an unlucky run, which inflates
    the gap all by itself.
    """
    if args.target:
        chosen = [args.target]
    elif args.targets_file:
        chosen = read_target_list(args.targets_file)
    elif os.path.exists(TARGET_LIST):
        print(f"using the frozen target list {TARGET_LIST}")
        chosen = read_target_list(TARGET_LIST)
    else:
        chosen = rank_hardest(args.out, 1) or []
        if chosen:
            print("WARNING: no target list; falling back to the hardest "
                  "target by baseline hit rate. That selection is circular "
                  "for a headline comparison -- see benchmark/README.md.")

    missing = [n for n in chosen if n not in catalogue]
    if missing:
        raise SystemExit(f"not in the catalogue (raise --max-length?): {missing}")
    if not chosen:
        raise SystemExit("no --target, no --targets-file, and no hitrate "
                         "results to rank by")
    return chosen


def read_target_list(path: str) -> list[str]:
    """One target name per line; blank lines and # comments ignored."""
    with open(path) as handle:
        return [line.split("#")[0].strip() for line in handle
                if line.split("#")[0].strip()]


def budget_replicate(args, name: str, structure: str, seed: int) -> dict:
    """One target, one seed: every method under the same budget.

    Each method gets a FRESH oracle. A shared one hands the second method
    every fold the first one already paid for, and because the reuse shows up
    as speed rather than as an error there is nothing in the output to notice
    it by. The process pool is shared (it holds no cache), so the isolation
    costs startup time, not worker processes.
    """
    def new_oracle() -> R.FoldingOracle:
        return R.FoldingOracle(structure, workers=args.workers)

    results, train_seconds = [], None
    umfe_cap = args.umfe_seconds if args.umfe_seconds > 0 else None

    # Which hardware the policy ran on is part of the result, not a detail of
    # the environment: a wall-clock comparison where one method had an
    # accelerator and the rest had cores is measuring two things at once.
    device_used = None

    def record(result: dict) -> None:
        results.append(result)
        at_cutoff = R.solutions_at(result, args.seconds)
        umfe = result.get("umfe_solutions")
        note = "" if at_cutoff == result["distinct_solutions"] else \
            f"  ({at_cutoff:,} by {args.seconds:.0f}s)"
        print(f"  {result['method']:<32} "
              f"{result['distinct_solutions']:>7,} distinct"
              + (f"  {umfe:>7,} uMFE" if umfe is not None else "")
              + note)

    for key in args.methods:
        if key in R.CANDIDATE_GENERATORS:
            generator = R.CANDIDATE_GENERATORS[key]
        elif key in R.EXTERNAL_METHODS:
            try:
                generator = R.external_generator(key)
            except Exception as error:         # not installed: say so, go on
                print(f"  {R.GENERATOR_LABELS[key]:<32} SKIPPED ({error})")
                continue
        else:
            continue

        # A third-party comparator that dies mid-run must not take the rest
        # of the cell with it: the other methods have already spent their
        # budget, and losing their rows to a crash in the last one means
        # re-running the whole cell. The failure is recorded as a row, so it
        # is visible in the results rather than looking like a method that
        # was never run.
        try:
            record(R.run_under_budget(
                R.GENERATOR_LABELS[key], generator, new_oracle(),
                args.seconds, np.random.default_rng(seed),
                batch_size=R.FIXED_BATCH.get(key),
                check_unique_mfe=not args.no_umfe, umfe_seconds=umfe_cap,
                keep_solutions=args.keep_solutions))
        except Exception as error:
            print(f"  {R.GENERATOR_LABELS[key]:<32} FAILED: "
                  f"{type(error).__name__}: {error}")
            results.append({"method": R.GENERATOR_LABELS[key],
                            "failed": f"{type(error).__name__}: {error}",
                            "distinct_solutions": None, "solutions": [],
                            "timeline": [], "batch_ends": []})

    if any(m.startswith("gflownet") for m in args.methods):
        try:
            import torch
            from model import (TrajectoryBalanceTrainer, build_policy,
                               gflownet_generator)
        except ImportError as error:
            # The CPU-parity arm runs on a partition where torch may not be
            # installed. Skipping with a clear line keeps the baseline rows of
            # that arm, which are still wanted, instead of losing the whole
            # cell to an import error at the end of a 600 s run.
            print(f"  GFlowNet rows SKIPPED: {error}")
            return {"target": name, "structure": structure, "seed": seed,
                    "train_seconds": None, "break_even": None,
                    "device": None, "results": results}

        cfg = R.gflownet_from_args(args).replace(log_every=0)
        device_used = str(cfg.resolved_device())
        print(f"  (GFlowNet on {device_used}; every other method is CPU-only -- "
              f"run --device cpu for the parity arm)")

        # The policy's label carries its attention window. Without this, a
        # window-1 ablation arm writes rows named exactly like the
        # full-history arm, and `compare` averages two different policies
        # into one method -- the same pooling mistake `sweep_records` exists
        # to prevent, which is easy to make twice.
        suffix = ("" if cfg.attention_window is None
                  else f" window-{cfg.attention_window}")

        if "gflownet_training" in args.methods:
            record(R.run_under_budget(
                f"GFlowNet{suffix} (training included)",
                lambda o, r, batch_size=512: gflownet_generator(
                    o, r, cfg, seed=seed, workers=args.workers,
                    batch_size=batch_size),
                new_oracle(), args.seconds, np.random.default_rng(seed),
                check_unique_mfe=not args.no_umfe, umfe_seconds=umfe_cap,
                keep_solutions=args.keep_solutions))

        if "gflownet_inference" in args.methods:
            torch.manual_seed(seed)
            train_oracle = new_oracle()
            trainer = TrajectoryBalanceTrainer(build_policy(structure, cfg),
                                               cfg, workers=args.workers)
            trainer.oracles[structure] = train_oracle
            started = time.time()
            trainer.fit(structure)
            train_seconds = time.time() - started
            print(f"  (training took {train_seconds:.0f}s)")

            # The trained policy samples against its own fresh oracle, so the
            # inference-only number does not inherit training's folds either.
            inference_oracle = new_oracle()
            trainer.oracles[structure] = inference_oracle

            def trained(o, r, batch_size=512):
                while True:
                    yield trainer.sample(structure, batch_size,
                                         chunk_size=batch_size)

            record(R.run_under_budget(
                f"GFlowNet{suffix} (inference only)", trained, inference_oracle,
                args.seconds, np.random.default_rng(seed),
                check_unique_mfe=not args.no_umfe, umfe_seconds=umfe_cap,
                keep_solutions=args.keep_solutions))

    analysis = None
    inference = [r for r in results if r["method"].endswith("(inference only)")]
    baselines = [r for r in results if not r["method"].startswith("GFlowNet")]
    if inference and baselines and train_seconds is not None:
        analysis = R.break_even(train_seconds, inference[0]["per_second"],
                                max(r["per_second"] for r in baselines))

    return {"target": name, "structure": structure, "seed": seed,
            "train_seconds": train_seconds, "break_even": analysis,
            "device": device_used, "results": results}


def cmd_budget(args) -> None:
    """Compute-matched comparison. The experiment that decides the paper.

    Every method gets the same wall-clock budget on a fresh fold cache, every
    candidate is verified under both acceptance rules, and solutions are
    deduplicated -- raw hit counts can be inflated by resampling what you
    already found. Two phases: training inside the budget (the number for a
    one-off design job) and training paid up front (the number if the model is
    reused).

    `--seeds` runs independent replicates of the whole comparison. One seed per
    target cannot separate a method difference from run-to-run variation, and
    that is the headline claim.
    """
    catalogue = R.load_targets(include_taneda=not args.no_taneda,
                               max_length=args.max_length)
    seeds = args.seeds or [args.seed]

    # A (target, seed) grid, so the whole campaign is one Slurm array and a
    # failed cell is rerunnable on its own. --target still runs one target
    # with every seed in sequence, which is what a pilot wants.
    grid = [(name, seed)
            for name in prespecified_targets(args, catalogue)
            for seed in seeds]

    if args.list:
        print(f"{len(grid)} tasks  ->  #SBATCH --array=0-{len(grid) - 1}")
        for index, (name, seed) in enumerate(grid):
            print(f"  {index:>3}  {name:<22} seed {seed}")
        return

    if args.task_id is not None:
        if not 0 <= args.task_id < len(grid):
            raise SystemExit(f"--task-id {args.task_id} outside 0-{len(grid) - 1}")
        name, seed = grid[args.task_id]
        seeds = [seed]
    else:
        names = sorted({n for n, _ in grid})
        if len(names) != 1:
            raise SystemExit(
                f"{len(names)} targets selected. Run them as an array "
                f"(--task-id, see --list) or pick one with --target.")
        name = names[0]

    structure = catalogue[name]
    print(f"target {name} ({len(structure)} nt), {args.seconds:.0f}s per method")
    print(f"methods: {args.methods}")
    print(f"seeds:   {seeds}\n")

    replicates = []
    for seed in seeds:
        print(f"seed {seed}")
        replicates.append(budget_replicate(args, name, structure, seed))
        print()

    for replicate in replicates:
        analysis = replicate["break_even"]
        if analysis and analysis["reachable"]:
            print(f"seed {replicate['seed']}: break-even at "
                  f"~{analysis['solutions']:.0f} solutions.")
        elif analysis:
            print(f"seed {replicate['seed']}: the trained policy is SLOWER per "
                  f"second than the best baseline -- no single-target "
                  f"break-even.")

    R.FoldingOracle.shutdown_pools()

    # The flat `results` key is kept so existing figures and exports keep
    # working: it holds the FIRST replicate, and `replicates` holds them all.
    save({"experiment": "budget", "meta": metadata(args), "target": name,
          "structure": structure, "seconds": args.seconds,
          "seeds": seeds, "replicates": replicates,
          "train_seconds": replicates[0]["train_seconds"],
          "break_even": replicates[0]["break_even"],
          "results": replicates[0]["results"]},
         args, "budget",
         # Target, seed and tag are ALL part of a run's identity, and the
         # filename carries all three. The seed, because without it every
         # cell of an array writes budget_<target>.json and a five-seed
         # campaign silently becomes a one-seed campaign. The target even
         # when a tag is given, because a tag names the ARM (`cpuparity`,
         # `markov`), not the cell: with the tag standing in for the target,
         # all twenty targets of an arm write one filename and nineteen of
         # them are lost.
         identity_tag(args.tag, name,
                      f"seed{seeds[0]}" if args.task_id is not None else ""))


def sweep_tasks(args) -> list[tuple[dict, int]]:
    """Spread across the difficulty range rather than taking the n hardest --
    the claim is a crossover, so the easy end has to be represented too."""
    rows = [r for r in hit_rate_rows(args.out)
            if r["length"] <= args.sweep_max_length]
    if not rows:
        raise SystemExit("run `python run.py hitrate` first")
    rows.sort(key=lambda r: r.get("best_baseline", 1.0))

    # An explicit list is for ablations: pairing a second policy against the
    # exact targets the main sweep already ran, rather than re-deriving a
    # selection that might drift if the hit-rate table ever changes.
    if getattr(args, "targets", None):
        by_name = {r["target"]: r for r in rows}
        missing = [n for n in args.targets if n not in by_name]
        if missing:
            raise SystemExit(f"not in the hit-rate table: {missing}")
        chosen = [by_name[n] for n in args.targets]
    else:
        positions = np.linspace(0, len(rows) - 1,
                                min(args.n_targets, len(rows)))
        chosen = [rows[int(round(p))] for p in positions]

    return list(itertools.product(chosen, args.seeds))


def cmd_sweep(args) -> None:
    """Many targets, many seeds. One target is an anecdote.

    Built for Slurm arrays: --task-id runs ONE (target, seed) pair and writes
    its own shard, so N*M tasks run in parallel.
    """
    tasks = sweep_tasks(args)
    if args.list:
        print(f"{len(tasks)} tasks  ->  #SBATCH --array=0-{len(tasks) - 1}")
        for index, (row, seed) in enumerate(tasks):
            print(f"  {index:>3}  {row['target']:<22} seed {seed}")
        return

    import torch
    from model import TrajectoryBalanceTrainer, build_policy

    cfg = R.gflownet_from_args(args)
    selected = [tasks[args.task_id]] if args.task_id is not None else tasks
    records = []

    for row, seed in selected:
        structure = row["structure"]
        oracle = R.FoldingOracle(structure, workers=args.workers)

        torch.manual_seed(seed)
        trainer = TrajectoryBalanceTrainer(build_policy(structure, cfg), cfg,
                                           workers=args.workers)
        trainer.oracles[structure] = oracle

        started = time.time()
        history = trainer.fit(structure)
        elapsed = time.time() - started

        draws = trainer.sample(structure, args.eval_samples)
        hit = oracle.hits(draws)

        solutions = np.unique(draws[hit], axis=0) if hit.any() else draws[:0]
        distinct = int(len(solutions))

        # Everything a later figure might want is kept HERE, because a 15-minute
        # training run is not something to repeat for a column that was cheap to
        # record: the learning curve, a diversity number, and the sequences
        # themselves so any future metric is computable without the GPU.
        records.append({"target": row["target"], "structure": structure,
                        "length": row["length"], "seed": seed,
                        "gflownet_hit": float(hit.mean()),
                        "gflownet_distinct": distinct,
                        "mean_hamming": hamming_spread(solutions),
                        "solutions": R.arrays_to_sequences(solutions[:200]),
                        "best_baseline": row.get("best_baseline"),
                        "uniform_hit": row.get("uniform_hit"),
                        "boltzmann_hit": row.get("boltzmann_hit"),
                        "attention_window": cfg.attention_window,
                        "train_seconds": elapsed,
                        "history": history[-400:]})
        print(f"{row['target']:<22} seed {seed}  hit {hit.mean() * 100:6.2f}%  "
              f"distinct {distinct:>5}  [{elapsed:.0f}s]")

    R.FoldingOracle.shutdown_pools()
    # A tag names the RUN (an ablation, say), the task id names the shard, and
    # an array job needs BOTH -- with the tag alone all its tasks write the
    # same filename and only the last one to finish survives.
    parts = [args.tag] if args.tag else []
    if args.task_id is not None:
        parts.append(f"task{args.task_id:03d}")
    tag = "_".join(parts) or "all"
    save({"experiment": "sweep", "meta": metadata(args), "records": records},
         args, "sweep", tag)


def cmd_amortized(args) -> None:
    """One policy, many targets, zero-shot on held-out structures.

    No combinatorial sampler can do this at all, and it is the only argument
    that justifies paying a training cost -- so if `budget` does not favour the
    GFlowNet on a single target, this is where the contribution has to live.
    """
    import torch
    from model import TrajectoryBalanceTrainer, build_policy

    catalogue = R.load_targets(include_taneda=not args.no_taneda,
                               max_length=args.max_length)
    family = sorted(n for n in catalogue if n.startswith(args.family))
    if len(family) < args.holdout + 2:
        raise SystemExit(f"family '{args.family}' has only {len(family)} targets")

    holdout = family[1::3][:args.holdout]
    train_family = [n for n in family if n not in holdout]
    print(f"family '{args.family}': {len(family)} targets")
    print(f"  train:    {train_family}")
    print(f"  held out: {holdout}\n")

    cfg = R.gflownet_from_args(args)
    torch.manual_seed(args.seed)
    trainer = TrajectoryBalanceTrainer(
        build_policy([catalogue[n] for n in family], cfg), cfg,
        workers=args.workers)

    started = time.time()
    history = trainer.fit([catalogue[n] for n in train_family])
    train_seconds = time.time() - started
    print(f"\ntrained across {len(train_family)} targets in {train_seconds:.0f}s")

    if args.checkpoint:
        trainer.save(args.checkpoint)
        print(f"checkpoint -> {args.checkpoint}")

    baselines = {r["target"]: r.get("best_baseline")
                 for r in hit_rate_rows(args.out)}
    rows = []

    for name in family:
        structure = catalogue[name]
        oracle = R.FoldingOracle(structure, workers=args.workers)
        draws = trainer.sample(structure, args.eval_samples)
        hit = oracle.hits(draws)
        distinct = int(len(np.unique(draws[hit], axis=0))) if hit.any() else 0

        rows.append({"target": name, "structure": structure,
                     "split": "holdout" if name in holdout else "train",
                     "amortized_hit": float(hit.mean()),
                     "amortized_distinct": distinct,
                     "best_baseline": baselines.get(name)})
        print(f"{name:<22} {rows[-1]['split']:<8} hit {hit.mean() * 100:6.2f}%  "
              f"distinct {distinct:>5}")

    held = [r for r in rows if r["split"] == "holdout"]
    if held:
        mean_hit = float(np.mean([r["amortized_hit"] for r in held]))
        print(f"\nzero-shot on held-out targets: mean hit {mean_hit * 100:.2f}% "
              f"-- no per-target training was done for those rows.")

    R.FoldingOracle.shutdown_pools()
    save({"experiment": "amortized", "meta": metadata(args),
          "family": args.family, "holdout": holdout,
          "train_family": train_family, "train_seconds": train_seconds,
          "rows": rows, "history": history[-200:]},
         args, "amortized", args.tag or args.family)


def eterna_generator(args, method: str):
    """(label, factory, fixed batch size) for one Eterna method.

    The GFlowNet has to be runnable here. An earlier version of this command
    hard-wired the adaptive walk, and its puzzle counts were then reported as
    the model's -- so the method now comes from `--method`, and the name of
    whatever actually ran is written into every result file.
    """
    if method in R.CANDIDATE_GENERATORS:
        return (R.GENERATOR_LABELS[method], R.CANDIDATE_GENERATORS[method],
                R.FIXED_BATCH.get(method))

    if method in R.EXTERNAL_METHODS:
        return (R.GENERATOR_LABELS[method], R.external_generator(method),
                R.FIXED_BATCH.get(method))

    if method == "gflownet_training":
        from model import gflownet_generator

        cfg = R.gflownet_from_args(args).replace(log_every=0)

        def factory(oracle, rng, batch_size: int = 512):
            return gflownet_generator(oracle, rng, cfg, seed=args.seed,
                                      workers=args.workers,
                                      batch_size=batch_size)

        window = cfg.attention_window
        label = ("GFlowNet (training included)" if window is None
                 else f"GFlowNet window-{window} (training included)")
        return label, factory, None

    raise SystemExit(f"unknown --method {method!r}")


def cmd_eterna(args) -> None:
    """Eterna100 with a negative control.

    Puzzles never solved under the unique-MFE criterion are the control: a
    method reporting a solution there is either making a discovery or has a
    bug. Self-correcting, because every claimed solution is re-verified -- and
    re-verified under BOTH rules, because the published Eterna counts are uMFE
    counts and this project's search optimises the weaker MFE tie. Reporting a
    tie-count against an Eterna uMFE column compares two different quantities.
    """
    label, factory, fixed_batch = eterna_generator(args, args.method)

    frame = R.eterna100()
    skipped = int((frame["length"] > args.max_puzzle_length).sum())
    frame = frame[frame["length"] <= args.max_puzzle_length]
    subset = frame.iloc[args.shard::args.n_shards]
    print(f"method: {label}")
    print(f"shard {args.shard}/{args.n_shards}: {len(subset)} puzzles "
          f"({int((subset['solved_umfe'] == 0).sum())} never solved)")
    if skipped:
        print(f"NOT RUN: {skipped} puzzles longer than "
              f"{args.max_puzzle_length} nt. Any 'of 100' claim must either "
              f"raise --max-puzzle-length or count these as failures.")
    print()

    rows = []
    for row in subset.itertuples():
        oracle = R.FoldingOracle(row.structure, workers=args.workers)
        result = R.run_under_budget(
            label, factory, oracle, args.seconds,
            np.random.default_rng(args.seed + int(row.puzzle)),
            batch_size=fixed_batch, check_unique_mfe=not args.no_umfe,
            umfe_seconds=args.umfe_seconds if args.umfe_seconds > 0 else None,
            keep_solutions=args.keep_solutions)
        umfe = result.get("umfe_solutions") or 0
        rows.append({"puzzle": int(row.puzzle), "name": row.name,
                     "length": int(row.length), "method": label,
                     "known_solvable_umfe": bool(row.solved_umfe),
                     "known_solvable_mfe": bool(row.solved_mfe),
                     "n_distinct": result["distinct_solutions"],
                     "n_umfe": umfe,
                     "umfe_exact": result.get("umfe_exact"),
                     "solved_here": result["distinct_solutions"] > 0,
                     "solved_here_umfe": umfe > 0,
                     "examples": result["solutions"][:5]})
        flag = "" if row.solved_umfe else "   <- NEGATIVE CONTROL"
        print(f"  #{row.puzzle:>3} {row.name[:38]:<40} "
              f"{result['distinct_solutions']:>6} distinct  "
              f"{umfe:>6} uMFE{flag}")

    solvable = [r for r in rows if r["known_solvable_umfe"]]
    unsolved = [r for r in rows if not r["known_solvable_umfe"]]
    breaches = [r for r in unsolved if r["solved_here_umfe"]]

    print(f"\nknown-solvable: {sum(r['solved_here'] for r in solvable)}"
          f"/{len(solvable)} solved (MFE tie), "
          f"{sum(r['solved_here_umfe'] for r in solvable)}/{len(solvable)} "
          f"under the published uMFE rule")
    print(f"negative control: {len(breaches)}/{len(unsolved)} reported solved "
          f"under the uMFE rule")
    if breaches:
        print("  Every solution was re-verified under the strict rule, so a "
              "criterion\n  difference no longer explains this. Check the "
              "puzzle list and the folder\n  version before claiming "
              "anything.")
        for r in breaches:
            print(f"    #{r['puzzle']} {r['name']}")

    R.FoldingOracle.shutdown_pools()
    save({"experiment": "eterna", "meta": metadata(args),
          "method": label, "method_key": args.method,
          "seconds": args.seconds, "puzzles_not_run": skipped,
          "max_puzzle_length": args.max_puzzle_length,
          "rows": rows}, args, "eterna",
         # Same rule: the method is identity, the tag is a qualifier on top
         # of it, never a replacement for it.
         identity_tag(args.tag, args.method,
                      f"shard{args.shard:02d}" if args.n_shards > 1 else ""))


def cmd_smoke(args) -> None:
    """Fast end-to-end check. Run before submitting anything to a queue.

    Asserts the invariants that have actually broken in this project: the
    folder must never report an MFE above a specific structure's energy, and
    sampled sequences must stay inside the compatible set.
    """
    structure = "(((.(((....))).(((....))).)))"
    started = time.time()
    rng = np.random.default_rng(0)

    def check(label, ok):
        print(f"  [{'ok' if ok else 'FAIL'}] {label}")
        if not ok:
            raise SystemExit(f"smoke test failed: {label}")

    print("structures")
    table = R.pair_table(structure)
    plan = R.GenerationPlan(table)
    check("plan covers every position",
          len(plan) == int((table >= 0).sum()) // 2 + int((table == -1).sum()))

    print("oracle")
    oracle = R.FoldingOracle(structure, workers=args.workers or 2)
    worst = R.soundness_gate(oracle, R.sample_uniform, 64, rng)
    check(f"soundness gate (worst gap {worst:+.4f} >= 0)",
          worst >= -R.HIT_TOLERANCE)

    print("samplers")
    allowed = set(R.CANONICAL_PAIRS)
    for name, sampler in R.SAMPLERS.items():
        seqs = sampler(table, 64, rng)
        pairs = {(int(s[i]), int(s[int(table[i])]))
                 for s in seqs for i in range(len(table)) if table[i] > i}
        check(f"{name} stays inside the compatible set", pairs <= allowed)
    check("stacking table is finite", bool(np.isfinite(R.stacking_table()).all()))

    print("local search")
    solutions, best = R.adaptive_walk(oracle, rng, n_walkers=32, n_steps=40)
    if len(solutions):
        check("every reported solution re-verifies",
              bool(oracle.hits(solutions).all()))
    else:
        print(f"  [--] no solution in 40 steps (best gap {best:.2f}); fine")

    print("acceptance criteria")
    tie_only = "GGGAGGGAAAACCCAGGGAAAACCCACCC"
    if len(tie_only) == len(structure):
        tie = bool(oracle.hits(R.sequence_to_array(tie_only))[0])
        unique = bool(oracle.unique_mfe(R.sequence_to_array(tie_only))[0])
        check(f"uMFE check runs and is no weaker than the tie check "
              f"(tie={tie}, uMFE={unique})", tie or not unique)
    sample = R.sample_uniform(table, 64, rng)
    strict = oracle.unique_mfe(sample)
    loose = oracle.hits(sample)
    check("no sequence passes uMFE while failing the MFE tie",
          bool((~strict | loose).all()))

    print("cache isolation")
    oracle.clear_cache()
    probe = R.sample_uniform(table, 32, rng)
    oracle.gaps(probe)
    first_folds = oracle.n_folds
    oracle.gaps(probe)
    check("a repeat lookup is served from the cache",
          oracle.n_folds == first_folds)
    oracle.clear_cache()
    oracle.gaps(probe)
    check("clear_cache actually drops the stored folds, not just the counters",
          oracle.n_folds == first_folds)

    print("budget harness")
    result = R.run_under_budget("boltzmann", R.candidates_boltzmann, oracle,
                                3.0, rng, check_unique_mfe=False)
    check(f"harness respects its budget (overshoot {result['overshoot']:.1f}s)",
          result["overshoot"] < 0.5 * max(result["elapsed"], 1.0))
    # Deterministic, and tests the invariant directly rather than inferring
    # it from a fold count: pre-poison the cache with a sequence the method
    # will yield, and require the harness to fold it again anyway. Comparing
    # folds against candidates looked equivalent but was flaky -- a sampler
    # that happens to draw a duplicate folds fewer times than it evaluates.
    poisoned = R.sample_uniform(table, 1, rng)
    oracle._cache[R.array_to_sequence(poisoned[0])] = -999.0

    def replay(o, r, batch_size=1):
        while True:
            yield poisoned

    replayed = R.run_under_budget("cache probe", replay, oracle, 0.2, rng,
                                  batch_size=1, check_unique_mfe=False)
    check("the harness re-folds a sequence an earlier method had cached",
          replayed["folds"] >= 1)
    check("the poisoned value did not survive into the result",
          oracle._cache[R.array_to_sequence(poisoned[0])] != -999.0)
    check("solutions are kept for later re-verification",
          len(result["solutions"]) == min(result["distinct_solutions"], 2000))
    check("batch end times are recorded",
          result["n_batches"] > 0 and len(result["batch_ends"]) > 0)
    check("the last recorded batch end carries the run's full total",
          result["batch_ends"][-1][1] == result["distinct_solutions"])
    check("solutions_at(0) is zero", R.solutions_at(result, 0.0) == 0)
    check("solutions_at(budget) does not exceed the total",
          R.solutions_at(result, 3.0) <= result["distinct_solutions"])

    print("fixed-batch methods")
    check("RNAinverse is pinned to one restart per yield",
          R.FIXED_BATCH.get("rnainverse") == 1)
    calibrated = R.calibrate_batch(oracle, rng, 600.0)
    check(f"an unpinned method would have been calibrated to {calibrated} "
          f"(and RNAinverse must not be)", calibrated > 1)
    inverse = R.run_under_budget(
        "RNAinverse", R.candidates_rnainverse, oracle, 3.0, rng,
        batch_size=R.FIXED_BATCH["rnainverse"], check_unique_mfe=False)
    check(f"RNAinverse ran {inverse['n_batches']} restarts, one per yield",
          inverse["batch_size"] == 1 and inverse["n_batches"] >= 1)

    print("result identity")
    names = {identity_tag(tag, target, f"seed{seed}")
             for tag in ("", "cpuparity", "markov")
             for target in ("taneda_4", "taneda_8")
             for seed in (0, 1)}
    check(f"every (arm, target, seed) gets its own filename ({len(names)}/12)",
          len(names) == 12)
    check("an arm tag qualifies the target rather than replacing it",
          identity_tag("markov", "taneda_4", "seed0")
          != identity_tag("markov", "taneda_8", "seed0"))

    print("macro names")
    taken: set = set()
    keys = [macro_key(m, taken, qualify=m.startswith("GFlowNet"))
            for m in ("GFlowNet (training included)",
                      "GFlowNet (inference only)",
                      "GFlowNet window-1 (training included)",
                      "SAMFEO (Zhou et al. 2023)")]
    check("LaTeX macro names are unique", len(set(keys)) == len(keys))
    check("LaTeX macro names contain no digits",
          not any(c.isdigit() for k in keys for c in k))

    print("diversity")
    pool = R.arrays_to_sequences(R.sample_uniform(table, 64, rng))
    scored = R.diversity_at_n(pool, 10, repeats=5)
    check("diversity at a fixed n is a percentage",
          scored["enough"] and 0.0 <= scored["mean_percent_differing"] <= 100.0)
    check("too small a pool is a shortfall, not a smaller comparison",
          not R.diversity_at_n(pool[:3], 10)["enough"])

    print("comparator")
    ok, why = __import__("samfeo").available()
    print(f"  [{'ok' if ok else '--'}] {why}")

    try:
        import torch
        from model import TrajectoryBalanceTrainer, build_policy

        print(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}")
        cfg = R.GFlowNetConfig(iterations=3, batch_size=16, d_model=32,
                               n_layers=1, n_heads=2, log_every=0)
        torch.manual_seed(0)
        trainer = TrajectoryBalanceTrainer(build_policy(structure, cfg), cfg,
                                           workers=2, progress=False)
        trainer.oracles[structure] = oracle
        history = trainer.fit(structure)
        check("training produced finite losses",
              all(np.isfinite(r["loss"]) for r in history))

        draws = trainer.sample(structure, 32)
        pairs = {(int(s[i]), int(s[int(table[i])]))
                 for s in draws for i in range(len(table)) if table[i] > i}
        check("policy samples stay inside the compatible set", pairs <= allowed)

        markov = cfg.replace(attention_window=1)
        torch.manual_seed(0)
        other = TrajectoryBalanceTrainer(build_policy(structure, markov),
                                         markov, workers=2, progress=False)
        other.oracles[structure] = oracle
        other.fit(structure)
        check("Markov ablation (attention window 1) runs", True)

        family = list(R.difficulty_ladder().values())[:3]
        torch.manual_seed(0)
        amortized = TrajectoryBalanceTrainer(build_policy(family, cfg), cfg,
                                             workers=2, progress=False)
        amortized.fit(family)
        check("amortised training over several targets runs", True)
    except ImportError:
        print("  [--] torch not installed; GPU path skipped")

    R.FoldingOracle.shutdown_pools()
    print(f"\nall checks passed in {time.time() - started:.1f}s")


# --------------------------------------------------------------------------
# Figures and summary
# --------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
YELLOW, PINK, VIOLET = "#eda100", "#e87ba4", "#4a3aa7"
INK, MUTED = "#0b0b0b", "#52514e"
METHOD_COLOURS = {
    "uniform (RNAblueprint)": BLUE, "Boltzmann (RNARedPrint)": ORANGE,
    "RNAinverse (Hofacker 1994)": YELLOW,
    "adaptive walk (local search)": PINK,
    "GFlowNet (training included)": VIOLET,
    "GFlowNet (inference only)": AQUA,
    "GFlowNet window-1 (training included)": YELLOW,
    "GFlowNet window-1 (inference only)": PINK,
}


def cmd_figures(args) -> None:
    """Rebuild every figure from whatever results exist. Missing ones are
    skipped, so this works on partial array output."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    try:
        import seaborn as sns
        sns.set_theme(style="whitegrid", context="paper")
    except ImportError:
        pass

    os.makedirs(args.figures, exist_ok=True)

    def write(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(os.path.join(args.figures, f"{name}.{extension}"),
                        dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.figures}/{name}.png")

    # --- fig1: the collapse -------------------------------------------------
    rows = hit_rate_rows(args.out)
    if rows:
        payloads = load(args.out, "hitrate")
        n_samples = payloads[0].get("n_samples", 2000)
        frame = pd.DataFrame(rows).sort_values("best_baseline").reset_index(drop=True)
        uniform = frame["uniform_hit"].to_numpy() * 100
        boltzmann = frame["boltzmann_hit"].to_numpy() * 100
        floor = 100 / (n_samples * 3)
        y = np.arange(len(frame))

        fig, ax = plt.subplots(figsize=(9, 0.32 * len(frame) + 2.2))
        ax.barh(y - 0.2, np.maximum(uniform, floor), height=0.32, color=BLUE,
                label="uniform (RNAblueprint)", zorder=3)
        ax.barh(y + 0.2, np.maximum(boltzmann, floor), height=0.32,
                color=ORANGE, label="Boltzmann (RNARedPrint)", zorder=3)

        # Zeros cannot be drawn on a log axis; label them rather than drop them.
        for index, (u, b) in enumerate(zip(uniform, boltzmann)):
            for value, offset in ((u, -0.2), (b, 0.2)):
                if value == 0:
                    ax.text(floor * 1.25, index + offset, f"0 / {n_samples:,}",
                            va="center", fontsize=6.5, color=MUTED, zorder=4)

        ax.axvline(1.0, color=MUTED, linestyle=":", linewidth=1, zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [f"{r.target}{'  (Rfam)' if r.source == 'Rfam' else ''}"
             for r in frame.itertuples()], fontsize=7.5)
        for tick, source in zip(ax.get_yticklabels(), frame["source"]):
            tick.set_color(INK if source == "Rfam" else MUTED)
            tick.set_fontweight("bold" if source == "Rfam" else "normal")
        ax.set_xscale("log")
        ax.set_xlim(floor * 0.8, 160)
        ax.set_xlabel("compatible samples whose MFE is the target (%, log)")
        ax.set_title("Compatible-set sampling collapses as targets get harder\n"
                     f"ViennaRNA, {n_samples:,} samples per target; "
                     "bold labels are real Rfam structures",
                     fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
        ax.legend(fontsize=8, loc="lower right")
        write(fig, "fig1_collapse")

    # --- fig2: compute-matched ---------------------------------------------
    # Grouped by (arm, target, budget), pooling across FILES. A Slurm array
    # writes one file per (target, seed), so a figure built from one payload
    # at a time would claim "median of 1 seed" and then be overwritten by the
    # next seed's file -- the same identity collision as the filenames, one
    # layer up. The seeds of a cell belong on one figure, which is the whole
    # point of the dots.
    groups: dict = {}
    for payload in load(args.out, "budget"):
        arm = payload.get("meta", {}).get("args", {}).get("tag") or "main"
        key = (arm, payload["target"], payload["seconds"])
        bundle = groups.setdefault(key, [])
        bundle.extend(payload.get("replicates") or [
            {"seed": payload.get("meta", {}).get("args", {}).get("seed"),
             "results": payload["results"]}])

    for (arm, target, budget), replicates in sorted(groups.items()):
        replicates = sorted(replicates, key=lambda r: (r.get("seed") is None,
                                                      r.get("seed")))
        payload = {"target": target, "seconds": budget}
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

        # Left: one seed's trajectory, named. Overlaying every seed turns this
        # panel into a thicket, and the panel is there to show the SHAPE of
        # each method's accumulation, not to carry the comparison.
        shown = replicates[0]
        for result in shown["results"]:
            timeline = result["timeline"]
            axes[0].step([p[0] for p in timeline], [p[1] for p in timeline],
                         where="post", linewidth=2, label=result["method"],
                         color=METHOD_COLOURS.get(result["method"], MUTED))
        axes[0].axvline(budget, color=INK, linewidth=0.8, linestyle=":")
        axes[0].set_xlabel("wall-clock seconds")
        axes[0].set_ylabel("distinct verified solutions")
        axes[0].set_title(f"{payload['target']}: solutions per unit compute "
                          f"(seed {shown.get('seed')})",
                          loc="left", fontsize=10)
        axes[0].legend(fontsize=7.5, loc="upper left")

        # Right: the primary outcome. Bar = median across seeds of what the
        # method had FINISHED by the cutoff; dots = the individual runs, so a
        # bar resting on one run, or on two runs that disagree, cannot be
        # mistaken for a settled difference.
        rows = [{"method": r["method"], "seed": replicate.get("seed"),
                 "count": R.solutions_at(r, budget), "elapsed": r["elapsed"]}
                for replicate in replicates for r in replicate["results"]]
        frame = pd.DataFrame(rows)
        order = (frame.groupby("method")["count"].median()
                 .sort_values().index.tolist())

        medians = [frame.loc[frame["method"] == m, "count"].median()
                   for m in order]
        bars = axes[1].barh(range(len(order)), medians, height=0.6, zorder=3,
                            color=[METHOD_COLOURS.get(m, MUTED) for m in order])
        for position, method in enumerate(order):
            part = frame[frame["method"] == method]
            axes[1].scatter(part["count"],
                            np.full(len(part), position), s=18, zorder=4,
                            color=INK, alpha=0.75, linewidths=0)
        axes[1].set_yticks(range(len(order)))
        # A method whose own call cannot be interrupted mid-flight can run past
        # the budget (RNAinverse has gone to 4799s against 600s). The bar
        # already counts only the batches that finished in time; the tick says
        # how long the method actually ran, so the two cannot be confused.
        labels = []
        for method in order:
            longest = frame.loc[frame["method"] == method, "elapsed"].max()
            labels.append(f"{method}  [ran {longest:.0f}s]"
                          if longest > 1.1 * budget else method)
        axes[1].set_yticklabels(labels, fontsize=7.5)
        seeds = frame["seed"].nunique()
        axes[1].set_xlabel(f"distinct solutions completed by {budget:.0f}s")
        axes[1].set_title(f"Primary outcome: median of {seeds} "
                          f"seed{'s' if seeds != 1 else ''}, dots are runs",
                          loc="left", fontsize=10)
        axes[1].grid(axis="y", visible=False)
        span = max(frame["count"].max(), 1)
        for bar, method, value in zip(bars, order, medians):
            # Past the widest run, not past the bar: otherwise the median
            # label lands on top of the dots it is meant to summarise.
            rightmost = max(bar.get_width(),
                            frame.loc[frame["method"] == method, "count"].max())
            axes[1].text(rightmost + 0.02 * span,
                         bar.get_y() + bar.get_height() / 2, f"{value:,.0f}",
                         va="center", fontsize=7.5, color=MUTED)
        axes[1].set_xlim(0, span * 1.18)
        # Target, budget AND arm are all part of the run's identity. taneda_28
        # was run at both 600s and 300s, and a name keyed on the target alone
        # overwrote the 600s figure with the 300s one; the campaign's three
        # arms would do the same thing again to each other.
        write(fig, identity_tag("fig2_budget", arm, target,
                                f"{budget:.0f}s"))

    # --- fig3: the crossover ------------------------------------------------
    records = sweep_records(args.out)
    if records:
        frame = pd.DataFrame(records)
        summary = (frame.groupby("target")
                   .agg(best_baseline=("best_baseline", "first"),
                        mean=("gflownet_hit", "mean"),
                        std=("gflownet_hit", "std"),
                        seeds=("seed", "nunique"))
                   .sort_values("best_baseline").reset_index())

        floor = 100 / (args.eval_samples * 3)
        baseline = np.maximum(summary["best_baseline"] * 100, floor)
        gflownet = np.maximum(summary["mean"] * 100, floor)

        fig, ax = plt.subplots(figsize=(6.5, 5.8))
        ax.errorbar(baseline, gflownet, yerr=summary["std"].fillna(0) * 100,
                    fmt="o", markersize=8, capsize=3, color=AQUA,
                    ecolor=MUTED, elinewidth=1, zorder=3)

        # Limits from the data, not a fixed floor -- otherwise most of the
        # panel is empty space below the lowest point.
        low = min(baseline.min(), gflownet.min()) / 2.5
        high = max(baseline.max(), gflownet.max()) * 2.5
        limits = [low, high]
        ax.plot(limits, limits, linestyle="--", color=MUTED, linewidth=1,
                zorder=1)

        # Points bunch up near saturation, so alternate the label side.
        order = np.argsort(baseline.to_numpy())
        side = {int(i): (1 if rank % 2 == 0 else -1)
                for rank, i in enumerate(order)}
        for i, row in summary.iterrows():
            x = max(row["best_baseline"] * 100, floor)
            y = max(row["mean"] * 100, floor)
            offset = (10, 7) if side[int(i)] > 0 else (-10, -15)
            ax.annotate(row["target"], (x, y), textcoords="offset points",
                        xytext=offset, fontsize=7, color=INK,
                        ha="left" if side[int(i)] > 0 else "right")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*limits)
        ax.set_ylim(*limits)
        ax.set_xlabel("best compatible-set sampler, hit rate (%)")
        ax.set_ylabel("GFlowNet hit rate (%)")
        ax.set_title(f"Above the line = GFlowNet wins\n"
                     f"mean +/- sd over {int(summary['seeds'].max())} seeds",
                     loc="left", fontsize=10)
        write(fig, "fig3_crossover")
        print(f"GFlowNet ahead on {int((gflownet > baseline).sum())}"
              f"/{len(summary)} targets")


def cmd_summary(args) -> None:
    """Headline numbers from every experiment that has results."""
    import pandas as pd

    def section(title):
        print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")

    rows = hit_rate_rows(args.out)
    if rows:
        frame = pd.DataFrame(rows)
        section("hitrate")
        print(f"{len(frame)} targets; "
              f"{int((frame['best_baseline'] < 0.01).sum())} below 1%; "
              f"{int((frame['best_baseline'] == 0).sum())} with no solution")
        print(frame.nsmallest(8, "best_baseline")[
            ["target", "length", "uniform_hit", "boltzmann_hit"]
        ].to_string(index=False))

    rows = [r for p in load(args.out, "designability") for r in p.get("rows", [])]
    if rows:
        section("designability control")
        print(pd.DataFrame(rows)[["target", "designable", "n_distinct",
                                  "reverified", "seconds"]].to_string(index=False))

    runs = budget_runs(args.out)
    if runs:
        # The PRIMARY outcome, reported the one way the paper reports it:
        # distinct verified solutions completed by the cutoff, median over
        # independent seeds, per target. Anything else -- raw counts, a single
        # seed, a ratio from the best target -- belongs to a secondary
        # analysis, and mixing the two is how a headline range ends up
        # disagreeing with its own table.
        frame = pd.DataFrame([{k: v for k, v in r.items() if k != "solutions"}
                              for r in runs])
        section("budget: primary outcome (distinct solutions by the cutoff)")
        index = ["arm", "target", "method"]
        table = (frame.pivot_table(index=index,
                                   values=["distinct_at_cutoff", "umfe"],
                                   aggfunc="median")
                 .join(frame.pivot_table(index=index, values="seed",
                                         aggfunc="nunique")
                       .rename(columns={"seed": "seeds"})))
        print(table.sort_values(["arm", "target", "distinct_at_cutoff"],
                                ascending=[True, True, False]).to_string())

        single = table[table["seeds"] < 2]
        if len(single):
            print(f"\n{len(single)} (target, method) cells rest on a single "
                  f"seed. A ratio between two of those is not a measurement "
                  f"of a method difference -- rerun with --seeds.")

        overran = frame[frame["overshoot"] > 0.05 * frame["budget_seconds"]]
        if len(overran):
            print(f"\n{len(overran)} runs overran their budget by more than "
                  f"5%:")
            print(overran[["target", "method", "seed", "budget_seconds",
                           "elapsed", "slowest_batch_seconds"]]
                  .to_string(index=False))

        estimated = frame[frame["umfe_exact"] == False]        # noqa: E712
        if len(estimated):
            print(f"\n{len(estimated)} uMFE counts are extrapolated from a "
                  f"verified subsample, not exact totals.")

    for payload in load(args.out, "budget"):
        for replicate in (payload.get("replicates")
                          or [{"seed": None,
                               "break_even": payload.get("break_even")}]):
            analysis = replicate.get("break_even")
            if analysis:
                print(f"break-even ({payload['target']}, seed "
                      f"{replicate.get('seed')}):",
                      "unreachable (trained policy is slower per second)"
                      if not analysis["reachable"]
                      else f"~{analysis['solutions']:.0f} solutions")

    records = sweep_records(args.out)
    if records:
        section("sweep")
        print(pd.DataFrame(records).groupby("target").agg(
            seeds=("seed", "nunique"), baseline=("best_baseline", "first"),
            gflownet=("gflownet_hit", "mean"), sd=("gflownet_hit", "std"),
        ).sort_values("baseline").to_string())

    ablation = pd.DataFrame(sweep_records(args.out, "all"))
    if not ablation.empty and (ablation["policy"] == "markov").any():
        paired = (ablation.pivot_table(index="target", columns="policy",
                                       values="gflownet_hit", aggfunc="mean")
                  .dropna())

        if not paired.empty and "markov" in paired:
            paired["ratio"] = paired["full-history"] / paired["markov"]
            section("Markov ablation (attention window 1, shared targets)")
            print(paired.sort_values("ratio", ascending=False).to_string())

    for payload in load(args.out, "amortized"):
        section(f"amortisation (family '{payload['family']}')")
        print(pd.DataFrame(payload["rows"])[
            ["target", "split", "amortized_hit", "amortized_distinct",
             "best_baseline"]].to_string(index=False))

    rows = [r for p in load(args.out, "eterna") for r in p.get("rows", [])]
    if rows:
        frame = pd.DataFrame(rows)
        if "method" not in frame:
            frame["method"] = "unrecorded (pre-dates --method)"
        frame["method"] = frame["method"].fillna("unrecorded")

        # Grouped by method, because an Eterna count belongs to the search
        # that produced it: pooling them reports one method's puzzles under
        # another's name, which is exactly what went wrong before.
        for method, part in frame.groupby("method"):
            part = part.drop_duplicates("puzzle")
            solvable = part[part["known_solvable_umfe"]]
            unsolved = part[~part["known_solvable_umfe"]]
            section(f"Eterna100 -- {method}")
            print(f"puzzles attempted: {len(part)} of 100")
            print(f"known-solvable (uMFE): {int(solvable['solved_here'].sum())}"
                  f"/{len(solvable)} solved under the MFE-tie rule"
                  + (f", {int(solvable['solved_here_umfe'].sum())}/"
                     f"{len(solvable)} under the published uMFE rule"
                     if "solved_here_umfe" in part else
                     "  (uMFE not recorded in this file)"))
            print(f"negative control: {int(unsolved['solved_here'].sum())}"
                  f"/{len(unsolved)} reported solved (MFE tie)")

            strict = (unsolved[unsolved["solved_here_umfe"]]
                      if "solved_here_umfe" in part else
                      unsolved[unsolved["solved_here"]])
            if len(strict):
                print("  CHECK THESE -- solutions on never-solved puzzles:")
                print(strict[["puzzle", "name", "n_distinct"]]
                      .to_string(index=False))


def cmd_export(args) -> None:
    """Flatten results/*.json into tidy CSVs for plotting.

    The JSONs are nested because that is how the experiments produce them;
    plotting wants one row per observation. This is the bridge, and it is
    deliberately dumb -- no analysis happens here, so a figure built from a
    CSV and a figure built from the JSON can never disagree.
    """
    import pandas as pd

    os.makedirs(args.csv, exist_ok=True)
    written = []

    def dump(name: str, rows: list[dict]) -> None:
        if not rows:
            print(f"skip {name}: nothing in {args.out}")
            return
        path = os.path.join(args.csv, f"{name}.csv")
        frame = pd.DataFrame(rows)
        frame.to_csv(path, index=False)
        written.append((name, frame.shape))
        print(f"wrote {path}  {frame.shape[0]} rows x {frame.shape[1]} cols")

    # --- hit-rate collapse ------------------------------------------------
    dump("hitrate", hit_rate_rows(args.out))

    # --- designability ----------------------------------------------------
    designability, examples = [], []

    for payload in load(args.out, "designability"):
        for row in payload.get("rows", []):
            designability.append({k: v for k, v in row.items()
                                  if k != "examples"})
            for rank, sequence in enumerate(row.get("examples", [])):
                examples.append({"target": row["target"], "rank": rank,
                                 "sequence": sequence})

    dump("designability", designability)
    dump("designability_examples", examples)

    # --- compute-matched budget ------------------------------------------
    # One row per (target, seed, method). The nested lists -- timeline, batch
    # ends, the sequences themselves -- go to their own files: a list stuffed
    # into a CSV cell is neither readable nor parseable, and the solutions are
    # what `verify` and the diversity comparison need as rows.
    budget, timeline, sequences = [], [], []
    nested = {"timeline", "batch_ends", "solutions"}

    for payload in load(args.out, "budget"):
        cutoff = payload.get("seconds")
        arm = payload.get("meta", {}).get("args", {}).get("tag") or "main"
        replicates = payload.get("replicates") or [{
            "target": payload.get("target"),
            "structure": payload.get("structure"),
            "seed": payload.get("meta", {}).get("args", {}).get("seed"),
            "train_seconds": payload.get("train_seconds"),
            "break_even": payload.get("break_even"),
            "results": payload.get("results", []),
        }]

        for replicate in replicates:
            target = replicate.get("target")
            seed = replicate.get("seed")
            break_even = replicate.get("break_even") or {}

            for result in replicate.get("results", []):
                method = result.get("method")
                budget.append({
                    "arm": arm, "device": replicate.get("device"),
                    "target": target, "seed": seed,
                    "budget_seconds": cutoff,
                    "train_seconds": replicate.get("train_seconds"),
                    "break_even_reachable": break_even.get("reachable"),
                    "break_even_solutions": break_even.get("solutions"),
                    "distinct_at_cutoff": (R.solutions_at(result, cutoff)
                                           if cutoff else None),
                    **{k: v for k, v in result.items() if k not in nested}})

                for point in result.get("timeline", []):
                    elapsed, found = (point if isinstance(point, (list, tuple))
                                      else (point.get("elapsed"),
                                            point.get("solutions")))
                    timeline.append({"arm": arm, "target": target,
                                     "seed": seed, "method": method,
                                     "elapsed": elapsed, "solutions": found})

                for rank, sequence in enumerate(result.get("solutions", [])):
                    sequences.append({"arm": arm, "target": target,
                                      "seed": seed, "method": method,
                                      "rank": rank, "sequence": sequence})

    dump("budget", budget)
    dump("budget_timeline", timeline)
    dump("budget_solutions", sequences)

    # --- crossover sweep --------------------------------------------------
    sweep, curves, sequences = [], [], []

    # Carried over from the hit-rate table so a figure can style a point by
    # target provenance without joining two files to do it.
    about = {r["target"]: r for r in hit_rate_rows(args.out)}

    for record in sweep_records(args.out, "all"):
        target = about.get(record["target"], {})
        kept = record.get("solutions", [])

        sweep.append({
            **{k: v for k, v in record.items()
               if k not in ("history", "solutions", "structure")},
            "source": target.get("source"),
            "pairs": target.get("pairs"),
            "structure": record.get("structure"),
            # `gflownet_distinct` counts every distinct solution the run
            # found; only this many were stored, because the record caps it.
            "n_solutions_kept": len(kept)})

        for step, point in enumerate(record.get("history", [])):
            curves.append({"target": record["target"],
                           "seed": record.get("seed"),
                           "attention_window": record["attention_window"],
                           "policy": record["policy"],
                           "step": step, **point})

        # The sequences themselves, so sequence-level figures -- logos,
        # Hamming heatmaps, mutation maps, GC distributions -- can be drawn
        # from a CSV instead of reaching back into the JSON. A capped sample
        # of each run's solutions, not all of them.
        for rank, sequence in enumerate(kept):
            sequences.append({"target": record["target"],
                              "seed": record.get("seed"),
                              "policy": record["policy"],
                              "rank": rank, "sequence": sequence})

    dump("sweep", sweep)
    dump("sweep_history", curves)
    dump("sweep_solutions", sequences)

    # --- amortisation -----------------------------------------------------
    amortized = []

    for payload in load(args.out, "amortized"):
        for row in payload.get("rows", []):
            amortized.append({
                "family": payload.get("family"),
                "train_seconds": payload.get("train_seconds"),
                "batch_size": (payload.get("meta", {}).get("args", {})
                               .get("batch_size")),
                **row})

    dump("amortized", amortized)

    # --- Eterna100 --------------------------------------------------------
    eterna = []

    for payload in load(args.out, "eterna"):
        for row in payload.get("rows", []):
            eterna.append({"budget_seconds": payload.get("seconds"), **row})

    dump("eterna", eterna)

    print(f"\n{len(written)} tables -> {args.csv}/")


def budget_runs(out_dir: str, arm: str | None = None) -> list[dict]:
    """Every (target, seed, method, arm) row across every budget file.

    The ARM matters as much as the method. The campaign runs the same methods
    several times over -- on GPU, on CPU for hardware parity, and with the
    window-1 policy -- and those rows carry identical method labels. Pooling
    them averages a GPU run with a CPU run under one name, which is the same
    mistake as pooling the Markov ablation into the full-history sweep, in a
    third place. So the arm is a first-class column here and every caller
    either filters by it or reports it.

    An arm is named by the run's --tag; untagged runs are the "main" arm.

    Reads the `replicates` block when present and falls back to the old flat
    `results` block, so files written before replication became the default
    still load -- they just contribute one seed each.
    """
    rows = []
    for payload in load(out_dir, "budget"):
        cutoff = payload.get("seconds")
        payload_arm = (payload.get("meta", {}).get("args", {}).get("tag")
                       or "main")
        if arm is not None and payload_arm != arm:
            continue
        replicates = payload.get("replicates") or [{
            "target": payload.get("target"),
            "structure": payload.get("structure"),
            "seed": payload.get("meta", {}).get("args", {}).get("seed"),
            "train_seconds": payload.get("train_seconds"),
            "results": payload.get("results", []),
        }]

        for replicate in replicates:
            for result in replicate.get("results", []):
                # A method that CRASHED is not a method that found nothing.
                # Both counts stay None so every downstream filter drops the
                # row instead of averaging a zero into the comparison.
                failed = result.get("failed")
                rows.append({
                    "target": replicate.get("target"),
                    "length": len(replicate.get("structure") or ""),
                    "seed": replicate.get("seed"),
                    "arm": payload_arm,
                    "device": replicate.get("device"),
                    "budget_seconds": cutoff,
                    "method": result.get("method"),
                    "failed": failed,
                    "distinct": result.get("distinct_solutions"),
                    "distinct_at_cutoff": (None if failed else
                                           (R.solutions_at(result, cutoff)
                                            if cutoff else None)),
                    "umfe": result.get("umfe_solutions"),
                    "umfe_rate": result.get("umfe_rate"),
                    "umfe_exact": result.get("umfe_exact"),
                    "elapsed": result.get("elapsed"),
                    "overshoot": result.get("overshoot"),
                    "first_batch_seconds": result.get("first_batch_seconds"),
                    "slowest_batch_seconds": result.get("slowest_batch_seconds"),
                    "solutions": result.get("solutions", []),
                })
    return rows


def cmd_compare(args) -> None:
    """Paired, like-for-like comparison across methods, from budget results.

    Three things the raw per-run counts cannot show on their own:

    * what each method had FINISHED by the cutoff, not what it printed when
      its last overrunning batch came back;
    * paired per-target differences and per-target medians across seeds,
      rather than one ratio from one run on one target;
    * diversity at a FIXED number of solutions per method, with an explicit
      count of how often a method could not supply that many.

    Reads results/budget_*.json. No folding, so it runs anywhere.
    """
    rows = budget_runs(args.out)
    if not rows:
        raise SystemExit("no budget results in " + args.out)

    arms = sorted({r["arm"] for r in rows})
    rows = [r for r in rows if r["arm"] == args.arm]
    if not rows:
        raise SystemExit(f"no rows in arm {args.arm!r}; arms present: {arms}")
    if len(arms) > 1:
        print(f"arm: {args.arm}   (not shown: "
              f"{', '.join(a for a in arms if a != args.arm)}; "
              f"compare them with --arm)")

    broken = [r for r in rows if r.get("failed")]
    if broken:
        print(f"{len(broken)} run(s) FAILED and are excluded from every "
              f"statistic below (they are not zeros):")
        for row in broken[:10]:
            print(f"  {row['target']:<22} {str(row['method'])[:34]:<36} "
                  f"seed {row['seed']}  {row['failed']}")
        print()

    targets = sorted({r["target"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    column = "distinct_at_cutoff" if not args.raw_counts else "distinct"

    print(f"{len(rows)} runs; {len(targets)} targets; {len(methods)} methods")
    print(f"counting: {column}"
          + ("" if args.raw_counts else
             "  (solutions completed by the budget cutoff)") + "\n")

    per_target = []
    for target in targets:
        entry = {"target": target, "methods": {}}
        for method in methods:
            values = [r[column] for r in rows
                      if r["target"] == target and r["method"] == method
                      and r[column] is not None]
            umfe = [r["umfe"] for r in rows
                    if r["target"] == target and r["method"] == method
                    and r["umfe"] is not None]
            if values:
                entry["methods"][method] = {
                    "runs": len(values), "values": values,
                    "median": float(np.median(values)),
                    "min": int(min(values)), "max": int(max(values)),
                    "zero_runs": int(sum(v == 0 for v in values)),
                    "umfe_median": float(np.median(umfe)) if umfe else None,
                }
        per_target.append(entry)

        print(target)
        for method, stats in entry["methods"].items():
            spread = (f"{stats['min']:,}-{stats['max']:,}"
                      if stats["min"] != stats["max"] else f"{stats['min']:,}")
            umfe = ("" if stats["umfe_median"] is None
                    else f"   uMFE median {stats['umfe_median']:,.0f}")
            print(f"  {method:<34} median {stats['median']:>9,.0f}  "
                  f"[{spread}]  n={stats['runs']}"
                  + (f"  zeros={stats['zero_runs']}" if stats["zero_runs"]
                     else "") + umfe)
        print()

    # Paired differences: the same targets, method against method, with the
    # target as the unit of analysis. A ratio of pooled totals across
    # different target sets is not a comparison, and an unpaired test across
    # 12-193 nt targets measures the spread between targets, not between
    # methods.
    pairs = []
    if args.reference:
        if args.reference not in methods:
            print(f"NOTE: reference {args.reference!r} is not among the "
                  f"methods in these results; no paired statistics.\n")
        for method in [m for m in methods if m != args.reference]:
            left = {e["target"]: e["methods"][method]["median"]
                    for e in per_target if method in e["methods"]}
            right = {e["target"]: e["methods"][args.reference]["median"]
                     for e in per_target if args.reference in e["methods"]}

            stats = R.paired_comparison(left, right, seed=args.seed)
            if not stats["usable"]:
                continue
            stats.update({"method": method, "reference": args.reference})
            pairs.append(stats)

            interval = stats["difference_ci"]
            print(f"{method}  vs  {args.reference}")
            print(f"  ahead on {stats['wins']}/{stats['targets']} targets "
                  f"(lost {stats['losses']}, tied {stats['ties']});  "
                  f"sign test p = {stats['sign_test_p']:.3f}")
            if stats.get("wilcoxon"):
                print(f"  Wilcoxon signed-rank p = "
                      f"{stats['wilcoxon']['p']:.3f}")
            print(f"  median paired difference {stats['median_difference']:+,.0f} "
                  f"solutions  [95% CI {interval['low']:+,.0f}, "
                  f"{interval['high']:+,.0f}]")
            if "ratio_median" in stats:
                print(f"  per-target ratio: median {stats['ratio_median']:.2f}x, "
                      f"range {stats['ratio_min']:.2f}-{stats['ratio_max']:.2f}x "
                      f"over {stats['ratio_targets']} targets")
            if stats["reference_zero_targets"]:
                print(f"  ratio undefined on {stats['reference_zero_targets']} "
                      f"target(s) where {args.reference} found nothing -- "
                      f"excluded from the ratio, kept in the test")
            print()

        if len(targets) < 5:
            print(f"WARNING: {len(targets)} targets. The paired tests above "
                  f"have almost no power at this n; the Wilcoxon test is "
                  f"suppressed below 5. Treat them as descriptive.\n")

    # Diversity at a fixed sample size, which is the only way to compare it.
    diversity = []
    print(f"diversity at n={args.diversity_n} distinct solutions "
          f"(mean % of positions differing)")
    for entry in per_target:
        line = {"target": entry["target"], "methods": {}}
        for method in methods:
            pooled: list[str] = []
            for r in rows:
                if r["target"] == entry["target"] and r["method"] == method:
                    pooled.extend(r["solutions"])
            score = R.diversity_at_n(sorted(set(pooled)), args.diversity_n,
                                     repeats=args.diversity_repeats)
            line["methods"][method] = score
        diversity.append(line)

        print(f"  {entry['target']}")
        for method, score in line["methods"].items():
            if score["enough"]:
                print(f"    {method:<34} {score['mean_percent_differing']:5.1f}%"
                      f" +/- {score['std']:.1f}  (pool {score['available']:,})")
            else:
                print(f"    {method:<34} too few: {score['available']:,} < "
                      f"{args.diversity_n}")
    print()

    shortfalls = sum(1 for line in diversity for score in line["methods"].values()
                     if not score["enough"])
    if shortfalls:
        print(f"{shortfalls} (target, method) cells could not supply "
              f"{args.diversity_n} solutions, and are reported as a shortfall "
              f"rather than compared at a smaller n.")

    save({"experiment": "compare", "meta": metadata(args), "column": column,
          "targets": targets, "methods": methods, "per_target": per_target,
          "pairs": pairs, "diversity": diversity,
          "diversity_n": args.diversity_n},
         args, "compare", args.tag)


def cmd_crossover(args) -> None:
    """Test the difficulty crossover instead of restating it.

    The claim is that the learned sampler wins on hard targets and loses on
    easy ones, with a threshold in the classical hit rate. As originally
    derived it cannot be tested by the data it came from: the same baseline
    rates both defined "hard" and entered the comparison, so a target where
    the baseline had an unlucky run is labelled hard AND hands the comparison
    its advantage. The correlation follows by construction.

    This command keeps the two apart:

    * difficulty comes from `hitrate`, a separate experiment with its own
      seeds, never from the runs being compared;
    * the threshold is fitted on one set of targets and tested on another it
      has never seen;
    * the test set's accuracy is reported against the majority-class rate,
      because a rule that says "the method always wins" scores well whenever
      the method usually wins and has predicted nothing.
    """
    difficulty = {row["target"]: row.get("best_baseline")
                  for row in hit_rate_rows(args.difficulty_out or args.out)
                  if row.get("best_baseline") is not None}
    if not difficulty:
        raise SystemExit("no hitrate results: difficulty must be estimated "
                         "from a separate experiment, not from the comparison")

    rows = budget_runs(args.out, arm=args.arm)
    if not rows:
        raise SystemExit(f"no budget results for arm {args.arm!r} in {args.out}")

    observations = []
    for target in sorted({r["target"] for r in rows}):
        if target not in difficulty:
            continue

        def median_for(method: str):
            values = [r["distinct_at_cutoff"] for r in rows
                      if r["target"] == target and r["method"] == method
                      and r["distinct_at_cutoff"] is not None]
            return float(np.median(values)) if values else None

        method_value = median_for(args.method)
        reference_value = median_for(args.reference)
        if method_value is None or reference_value is None:
            continue

        observations.append({"target": target,
                             "difficulty": difficulty[target],
                             "method": method_value,
                             "reference": reference_value,
                             "won": method_value > reference_value})

    if len(observations) < 4:
        raise SystemExit(f"only {len(observations)} targets have both a "
                         f"difficulty estimate and both methods; "
                         f"nothing to fit")

    held_out = set(args.holdout or [])
    if not held_out:
        # Deterministic split on the target name, so the same targets are
        # held out every time this is run: a split redrawn per run until the
        # result looks good is not a held-out test.
        ordered = sorted(o["target"] for o in observations)
        held_out = set(ordered[1::3])

    fit = [o for o in observations if o["target"] not in held_out]
    test = [o for o in observations if o["target"] in held_out]
    print(f"{len(observations)} targets: {len(fit)} to fit, {len(test)} held out")
    print(f"claim: {args.method} beats {args.reference} when the classical "
          f"hit rate is BELOW the threshold\n")

    if not fit or not test:
        raise SystemExit("the split left one side empty; pass --holdout")

    # The threshold that best separates wins from losses on the fit set.
    # A single cut point, because that is exactly what the claim asserts and
    # anything richer would not be testable at this sample size.
    candidates = sorted({o["difficulty"] for o in fit})
    best_threshold, best_score = None, -1.0
    for threshold in candidates:
        correct = sum((o["difficulty"] <= threshold) == o["won"] for o in fit)
        if correct > best_score:
            best_threshold, best_score = threshold, correct

    fit_accuracy = best_score / len(fit)
    print(f"fitted threshold: baseline hit rate {best_threshold:.4%}")
    print(f"  fit-set accuracy {fit_accuracy:.0%} ({int(best_score)}/{len(fit)})")

    correct = sum((o["difficulty"] <= best_threshold) == o["won"] for o in test)
    accuracy = correct / len(test)
    majority = max(sum(o["won"] for o in test),
                   len(test) - sum(o["won"] for o in test)) / len(test)

    print(f"\nHELD-OUT: {correct}/{len(test)} correct ({accuracy:.0%})")
    print(f"  always predicting the majority outcome scores {majority:.0%}")
    print(f"  binomial p (vs chance) = "
          f"{R.sign_test(correct, len(test) - correct):.3f}")

    verdict = ("the threshold predicts held-out targets better than the "
               "majority rule does" if accuracy > majority else
               "the threshold does NOT beat the majority rule on held-out "
               "targets -- it describes the data it was fitted to")
    print(f"\n  {verdict}.")
    if len(test) < 5:
        print("  At this many held-out targets the comparison is "
              "descriptive; do not report a p-value as evidence.")

    print()
    for observation in sorted(observations, key=lambda o: o["difficulty"]):
        side = "held out" if observation["target"] in held_out else "fit"
        print(f"  {observation['target']:<22} baseline "
              f"{observation['difficulty']:7.4%}  "
              f"{observation['method']:>8,.0f} vs {observation['reference']:>8,.0f}"
              f"  {'win ' if observation['won'] else 'loss'}  [{side}]")

    save({"experiment": "crossover", "meta": metadata(args),
          "method": args.method, "reference": args.reference,
          "threshold": best_threshold, "fit_accuracy": fit_accuracy,
          "holdout": sorted(held_out), "holdout_accuracy": accuracy,
          "holdout_majority": majority, "observations": observations},
         args, "crossover", args.tag)


DIGIT_WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
               "5": "Five", "6": "Six", "7": "Seven", "8": "Eight",
               "9": "Nine"}


def macro_key(label: str, taken: set, qualify: bool = False) -> str:
    """A LaTeX-legal, collision-free control-sequence name for a method.

    Control sequences cannot contain digits, so digits become words rather
    than being dropped: dropping them maps "window-1" and "window-2" to the
    same name, and two \\newcommand definitions of one name is a hard LaTeX
    error -- discovered at `make paper`, which is the worst moment for it.
    """
    def camel(text: str) -> str:
        letters = "".join(DIGIT_WORDS.get(c, c) for c in text
                          if c.isalnum() or c == " ")
        return "".join(word.capitalize() for word in letters.split())

    head, _, tail = label.partition(" (")
    key = camel(head) or "Method"

    # When several methods share a head -- "GFlowNet (training included)" and
    # "GFlowNet (inference only)" -- BOTH are qualified, not just whichever
    # one is seen second. Qualifying only the loser leaves the bare name on an
    # arbitrary variant, so `\\Gflownet` would silently mean "inference only"
    # because it sorted first, which is worse than a long name.
    if (qualify or key in taken) and tail:
        key += camel(tail.rstrip(")"))

    candidate, index = key, 1
    while candidate in taken:
        index += 1
        candidate = (key + DIGIT_WORDS[str(index)] if index < 10
                     else f"{key}X{index}")
    taken.add(candidate)
    return candidate


def tex_escape(text: str) -> str:
    """Method labels carry parentheses and underscores; targets carry both."""
    return (str(text).replace("\\", r"\textbackslash{}")
            .replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
            .replace("#", r"\#").replace("$", r"\$"))


def cmd_tables(args) -> None:
    """Write the paper's result tables, and its prose numbers, from the data.

    The review's hardest-to-fix finding was an inconsistent headline: the
    manuscript's 1.7-15.2x and the poster's 1.3-33.1x were different
    comparisons, both called the result. That happens whenever a number is
    typed into prose by hand -- it is correct on the day and drifts from the
    table at the next re-run.

    So every number the paper states about the comparison is emitted here as a
    LaTeX macro, from the same JSON the tables come from. `\\input` the macro
    file, write `\\HeadlineRatioRange` instead of `1.7--15.2`, and the abstract
    cannot disagree with the table, because there is only one source.
    """
    rows = budget_runs(args.out, arm=args.arm)
    if not rows:
        available = sorted({r["arm"] for r in budget_runs(args.out)})
        raise SystemExit(f"no budget results for arm {args.arm!r} in "
                         f"{args.out}; arms present: {available}")

    os.makedirs(args.tex, exist_ok=True)
    column = "distinct_at_cutoff" if not args.raw_counts else "distinct"
    targets = sorted({r["target"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    seeds = sorted({r["seed"] for r in rows if r["seed"] is not None})

    def values(target: str, method: str) -> list:
        return [r[column] for r in rows if r["target"] == target
                and r["method"] == method and r[column] is not None]

    medians = {(t, m): (float(np.median(v)) if (v := values(t, m)) else None)
               for t in targets for m in methods}

    written = []

    def write(name: str, body: str) -> None:
        path = os.path.join(args.tex, name)
        with open(path, "w") as handle:
            handle.write("% Generated by `python run.py tables`. Do not edit.\n"
                         "% Regenerate after every re-run; never hand-correct.\n")
            handle.write(body)
        written.append(path)
        print(f"wrote {path}")

    # --- the main results table ------------------------------------------
    lengths = {r["target"]: r["length"] for r in rows}
    head = " & ".join(["Target", "nt"] + [tex_escape(m.split(" (")[0])
                                          for m in methods])
    lines = [r"\begin{tabular}{@{}lr" + "r" * len(methods) + r"@{}}",
             r"\toprule", head + r" \\", r"\midrule"]

    for target in targets:
        best = max((medians[(target, m)] or -1) for m in methods)
        cells = []
        for method in methods:
            value = medians[(target, method)]
            if value is None:
                cells.append("--")
            elif value == best:
                cells.append(r"\textbf{" + f"{value:,.0f}" + "}")
            else:
                cells.append(f"{value:,.0f}")
        lines.append(f"\\texttt{{{tex_escape(target)}}} & {lengths[target]} & "
                     + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_budget.tex", "\n".join(lines) + "\n")

    # --- paired statistics ------------------------------------------------
    pairs = []
    if args.reference in methods:
        for method in [m for m in methods if m != args.reference]:
            left = {t: medians[(t, method)] for t in targets
                    if medians[(t, method)] is not None}
            right = {t: medians[(t, args.reference)] for t in targets
                     if medians[(t, args.reference)] is not None}
            stats = R.paired_comparison(left, right, seed=args.seed)
            if stats["usable"]:
                stats["method"] = method
                pairs.append(stats)

        lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
                 r"Method & Targets ahead & Median diff. & 95\% CI & $p$ \\",
                 r"\midrule"]
        for stats in pairs:
            interval = stats["difference_ci"]
            lines.append(
                f"{tex_escape(stats['method'].split(' (')[0])} & "
                f"{stats['wins']}/{stats['targets']} & "
                f"{stats['median_difference']:+,.0f} & "
                f"[{interval['low']:+,.0f}, {interval['high']:+,.0f}] & "
                f"{stats['sign_test_p']:.3f}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        write("table_paired.tex", "\n".join(lines) + "\n")

    # --- every number the prose is allowed to state -----------------------
    macros = [
        (r"\NTargets", f"{len(targets)}"),
        (r"\NSeeds", f"{len(seeds)}"),
        (r"\NMethods", f"{len(methods)}"),
        (r"\BudgetSeconds", f"{rows[0]['budget_seconds']:.0f}"),
        (r"\TargetLengthRange",
         f"{min(lengths.values())}--{max(lengths.values())}"),
        (r"\OutcomeName",
         "distinct verified designs completed within the budget"
         if not args.raw_counts else "distinct verified designs reported"),
    ]

    taken: set = set()
    heads = [stats["method"].partition(" (")[0] for stats in pairs]
    for stats in pairs:
        head = stats["method"].partition(" (")[0]
        key = macro_key(stats["method"], taken, qualify=heads.count(head) > 1)
        macros.append((rf"\{key}Wins", f"{stats['wins']}/{stats['targets']}"))
        macros.append((rf"\{key}SignP", f"{stats['sign_test_p']:.3f}"))
        if "ratio_median" in stats:
            macros.append((rf"\{key}RatioRange",
                           f"{stats['ratio_min']:.1f}--{stats['ratio_max']:.1f}"))
            macros.append((rf"\{key}RatioMedian",
                           f"{stats['ratio_median']:.1f}"))
        if stats["reference_zero_targets"]:
            macros.append((rf"\{key}ReferenceZeroTargets",
                           f"{stats['reference_zero_targets']}"))

    duplicates = [n for n, _ in macros if [m for m, _ in macros].count(n) > 1]
    if duplicates:
        raise SystemExit(f"refusing to write duplicate macros, which would "
                         f"break the LaTeX build: {sorted(set(duplicates))}")

    body = [f"% Reference method for every paired macro: "
            f"{args.reference}\n"]
    for name, value in macros:
        body.append(rf"\newcommand{{{name}}}{{{value}}}")
    write("macros.tex", "\n".join(body) + "\n")

    print(f"\n{len(written)} files -> {args.tex}/")
    print("In the manuscript: \\input{generated/macros.tex} in the preamble, "
          "then write \\NTargets and \\BoltzmannRatioRange rather than "
          "typing the numbers.")


def cmd_verify(args) -> None:
    """Independently re-verify every stored solution sequence.

    Takes nothing from the search on trust: re-folds each saved sequence from
    scratch with a fresh oracle and reports, per (file, target, method), how
    many pass the MFE-tie rule and how many pass the strict unique-MFE rule.
    A mismatch against the recorded count is a bug in the harness, and this is
    the command that would find it.
    """
    files = sorted(f for f in os.listdir(args.out)
                   if f.startswith(args.prefix) and f.endswith(".json"))
    if not files:
        raise SystemExit(f"nothing matching {args.prefix}* in {args.out}")

    rows, failures = [], 0

    for filename in files:
        with open(os.path.join(args.out, filename)) as handle:
            payload = json.load(handle)

        for target, structure, method, sequences, claimed in iter_solutions(payload):
            if not sequences:
                continue
            sequences = sequences[:args.limit] if args.limit else sequences
            oracle = R.FoldingOracle(structure, workers=args.workers)
            arrays = np.array([R.sequence_to_array(s) for s in sequences])

            tie = int(oracle.hits(arrays).sum())
            unique = int(oracle.unique_mfe(arrays).sum())
            ok = tie == len(sequences)
            failures += 0 if ok else 1

            rows.append({"file": filename, "target": target, "method": method,
                         "checked": len(sequences), "mfe_tie": tie,
                         "unique_mfe": unique, "claimed_distinct": claimed,
                         "all_pass": ok})
            print(f"{filename:<34} {str(target):<20} {str(method)[:28]:<30} "
                  f"{tie:>5}/{len(sequences):<5} tie   {unique:>5} uMFE"
                  + ("" if ok else "   <- FAILED RE-VERIFICATION"))

    R.FoldingOracle.shutdown_pools()
    print(f"\n{len(rows)} groups checked, {failures} failed")
    if failures:
        raise SystemExit("re-verification failed: do not publish these numbers")

    save({"experiment": "verify", "meta": metadata(args), "rows": rows},
         args, "verify", args.tag)


def iter_solutions(payload: dict):
    """(target, structure, method, sequences, claimed_count) from any result file."""
    experiment = payload.get("experiment")

    if experiment == "budget":
        replicates = payload.get("replicates") or [payload]
        for replicate in replicates:
            structure = replicate.get("structure") or payload.get("structure")
            for result in replicate.get("results", []):
                yield (replicate.get("target") or payload.get("target"),
                       structure, result.get("method"),
                       result.get("solutions", []),
                       result.get("distinct_solutions"))

    elif experiment == "sweep":
        for record in payload.get("records", []):
            yield (record["target"], record["structure"],
                   f"GFlowNet (window {record.get('attention_window')})",
                   record.get("solutions", []),
                   record.get("gflownet_distinct"))

    elif experiment == "designability":
        for row in payload.get("rows", []):
            yield (row["target"], row["structure"], "adaptive walk",
                   row.get("examples", []), row.get("n_distinct"))

    elif experiment == "eterna":
        frame = None
        for row in payload.get("rows", []):
            if not row.get("examples"):
                continue
            if frame is None:
                frame = R.eterna100().set_index("puzzle")
            yield (f"eterna_{row['puzzle']}",
                   frame.loc[row["puzzle"], "structure"],
                   row.get("method"), row.get("examples"),
                   row.get("n_distinct"))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add(name, function, help_text):
        sub = subparsers.add_parser(name, help=help_text,
                                    description=function.__doc__)
        sub.set_defaults(func=function)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--out", default="results")
        sub.add_argument("--figures", default="figures")
        sub.add_argument("--tag", default="")
        sub.add_argument("--workers", type=int, default=None,
                         help="folding processes; defaults to $SLURM_CPUS_PER_TASK")
        sub.add_argument("--max-length", type=int, default=90)
        sub.add_argument("--no-taneda", action="store_true")
        sub.add_argument("--eval-samples", type=int, default=2000)
        sub.add_argument("--no-umfe", action="store_true",
                         help="skip the strict unique-MFE re-verification; "
                              "the remaining counts are MFE ties only, and "
                              "are not comparable with published Eterna or "
                              "SAMFEO totals")
        sub.add_argument("--umfe-seconds", type=float, default=60.0,
                         help="cap the unique-MFE verification at this many "
                              "seconds per method; 0 checks the whole "
                              "retained sample. Verification runs on a "
                              "uniform subsample, so the RATE is unbiased "
                              "either way and a count derived from it is "
                              "flagged as an estimate")
        sub.add_argument("--keep-solutions", type=int, default=2000,
                         help="how many solution sequences to store per "
                              "method, for diversity and re-verification")
        return sub

    sub = add("smoke", cmd_smoke, "end-to-end check; run this first")

    sub = add("hitrate", cmd_hitrate, "how often a compatible sequence is a solution")
    sub.add_argument("--n-samples", type=int, default=2000)
    sub.add_argument("--gate-samples", type=int, default=200)
    sub.add_argument("--chunk", type=int, default=2000)
    sub.add_argument("--shard", type=int, default=0)
    sub.add_argument("--n-shards", type=int, default=1)

    sub = add("designability", cmd_designability, "are the zero-hit targets solvable")
    sub.add_argument("--n-walkers", type=int, default=256)
    sub.add_argument("--n-steps", type=int, default=400)
    sub.add_argument("--n-targets", type=int, default=4)
    sub.add_argument("--targets", nargs="*", default=None)

    sub = add("budget", cmd_budget, "compute-matched comparison (decisive)")
    sub.add_argument("--seconds", type=float, default=180.0)
    sub.add_argument("--target", default=None)
    sub.add_argument("--seeds", type=int, nargs="*", default=None,
                     help="independent replicates of the whole comparison; "
                          "defaults to the single --seed, which cannot "
                          "separate a method difference from run-to-run noise")
    sub.add_argument("--targets-file", default=None,
                     help=f"one target name per line; defaults to "
                          f"{os.path.relpath(TARGET_LIST)} when it exists")
    sub.add_argument("--task-id", type=int, default=None,
                     help="run one (target, seed) cell of the grid; for a "
                          "Slurm array, size it from --list")
    sub.add_argument("--list", action="store_true",
                     help="print the (target, seed) grid and exit")
    # choices=, because a misspelt method is otherwise skipped in silence:
    # `--methods ... adaptive` (the key is adaptive_walk) would drop that
    # method from every cell of a hundred-job array, and the loss would only
    # surface in the analysis, after the compute was spent.
    # The external comparators are in GENERATOR_LABELS but not in
    # CANDIDATE_GENERATORS, because they are subprocesses rather than
    # in-process samplers -- they still have to be offerable here.
    all_methods = (list(R.CANDIDATE_GENERATORS) + list(R.EXTERNAL_METHODS)
                   + ["gflownet_training", "gflownet_inference"])
    # LEARNA needs a legacy TF 1.4 environment that is not part of this
    # project's, so it is selectable but off by default rather than failing
    # every run that does not ask for it.
    sub.add_argument("--methods", nargs="*", choices=all_methods,
                     metavar="METHOD",
                     default=[m for m in all_methods
                              if m not in ("learna", "meta-learna")],
                     help="methods to run; choices: " + ", ".join(all_methods))
    R.add_gflownet_args(sub)

    sub = add("sweep", cmd_sweep, "many targets x many seeds (Slurm array)")
    sub.add_argument("--n-targets", type=int, default=6)
    sub.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    sub.add_argument("--sweep-max-length", type=int, default=60)
    sub.add_argument("--targets", nargs="*", default=None,
                     help="run these exact targets instead of a spread; "
                          "for ablations against an earlier sweep")
    sub.add_argument("--task-id", type=int, default=None)
    sub.add_argument("--list", action="store_true")
    R.add_gflownet_args(sub)

    sub = add("amortized", cmd_amortized, "one policy, zero-shot on held-out")
    sub.add_argument("--family", default="junction")
    sub.add_argument("--holdout", type=int, default=2)
    sub.add_argument("--checkpoint", default=None)
    R.add_gflownet_args(sub)

    sub = add("eterna", cmd_eterna, "Eterna100 + negative control")
    sub.add_argument("--seconds", type=float, default=30.0)
    sub.add_argument("--method", default="adaptive_walk",
                     choices=list(R.CANDIDATE_GENERATORS)
                     + list(R.EXTERNAL_METHODS) + ["gflownet_training"],
                     help="which method is being evaluated; it is written "
                          "into every row, because an Eterna result belongs "
                          "to the search that produced it")
    sub.add_argument("--max-puzzle-length", type=int, default=100)
    sub.add_argument("--shard", type=int, default=0)
    sub.add_argument("--n-shards", type=int, default=1)
    R.add_gflownet_args(sub)

    sub = add("compare", cmd_compare, "paired cross-method comparison")
    sub.add_argument("--reference", default="adaptive walk (local search)",
                     help="method to pair every other one against, by label")
    sub.add_argument("--arm", default="main",
                     help="which campaign arm to analyse: main, cpuparity, "
                          "markov, ... (a run's --tag names its arm). Arms "
                          "share method labels and must never be pooled")
    sub.add_argument("--diversity-n", type=int, default=50,
                     help="sample size at which diversity is compared; a "
                          "method that never found this many is reported as "
                          "a shortfall, not compared at a smaller n")
    sub.add_argument("--diversity-repeats", type=int, default=20)
    sub.add_argument("--raw-counts", action="store_true",
                     help="count every solution a run reported, including "
                          "any found by a batch that finished after the "
                          "cutoff; the default counts only what was ready")

    sub = add("crossover", cmd_crossover, "test the difficulty crossover on held-out targets")
    sub.add_argument("--method", default="GFlowNet (training included)",
                     help="the method the crossover claim is about")
    sub.add_argument("--reference", default="Boltzmann (RNARedPrint)",
                     help="the method it is claimed to cross over against")
    sub.add_argument("--arm", default="main",
                     help="which campaign arm to analyse: main, cpuparity, "
                          "markov, ... (a run's --tag names its arm). Arms "
                          "share method labels and must never be pooled")
    sub.add_argument("--holdout", nargs="*", default=None,
                     help="targets to hold out; default is a fixed "
                          "deterministic split, never redrawn per run")
    sub.add_argument("--difficulty-out", default=None,
                     help="directory holding the INDEPENDENT hitrate runs "
                          "that difficulty is estimated from; defaults to "
                          "--out")

    sub = add("tables", cmd_tables, "write the paper's tables and prose numbers")
    sub.add_argument("--tex", default="paper/generated",
                     help="directory for the generated .tex files")
    sub.add_argument("--arm", default="main",
                     help="which campaign arm to analyse: main, cpuparity, "
                          "markov, ... (a run's --tag names its arm). Arms "
                          "share method labels and must never be pooled")
    sub.add_argument("--reference", default="SAMFEO (Zhou et al. 2023)",
                     help="method every paired statistic is measured against")
    sub.add_argument("--raw-counts", action="store_true")

    sub = add("verify", cmd_verify, "re-fold every stored solution from scratch")
    sub.add_argument("--prefix", default="budget",
                     help="which result files to check: budget, sweep, "
                          "eterna, designability")
    sub.add_argument("--limit", type=int, default=0,
                     help="check at most this many sequences per group; "
                          "0 checks all of them")

    add("figures", cmd_figures, "rebuild all figures from results/")
    add("summary", cmd_summary, "print headline numbers")

    sub = add("export", cmd_export, "flatten results/*.json into tidy CSVs")
    sub.add_argument("--csv", default="csv",
                     help="output directory for the CSV tables")

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

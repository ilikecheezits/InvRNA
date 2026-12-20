#!/bin/bash
#SBATCH --job-name=rnagfn-gpu
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:v100-32:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# GPU experiments: budget, sweep, amortized.
#
#   sbatch -J rnagfn-budget gpu.sbatch budget --seconds 600
#   sbatch -J rnagfn-sweep --array=0-17 gpu.sbatch sweep --iterations 3000
#   sbatch -J rnagfn-amort --time=12:00:00 gpu.sbatch amortized --iterations 20000
#
# In an array job --task-id is appended automatically (size it from
# `python run.py sweep --list`). Submit from a shell with the env active.
#
# cpus-per-task is 5 rather than 32 because GPU-shared caps it at 5 per GPU, and the GPU does the work here, but the
# folding pool still uses every core it is given -- raise it if the reward
# turns out to be the bottleneck for your target lengths.

set -euo pipefail
umask 027
cd "${RNAGFN_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p logs results figures

# Use the rnagfn env's interpreter directly so jobs do not depend on which
# conda env (if any) the submitting shell had active.
ENVPY="${RNAGFN_ENV:-$HOME/.conda/envs/rnagfn}/bin/python"
if [[ -n "${RNAGFN_PY:-}" ]]; then PY="$RNAGFN_PY"
elif [[ -x "$ENVPY" ]]; then PY="$ENVPY"
else PY=python; fi

# Fail fast rather than quietly burning a GPU allocation on the CPU path.
$PY - <<'PYCHK'
import sys
try:
    import torch
except ImportError:
    sys.exit("[!!] torch not installed in this environment")
if not torch.cuda.is_available():
    sys.exit("[!!] CUDA unavailable on this node -- refusing to run on CPU")
print(f"[*] CUDA ok: {torch.cuda.get_device_name(0)}")
PYCHK

# budget and sweep take one cell of a (target, seed) grid; anything else run
# here shards a list. Matching cpu.sbatch so a job line can move between the
# two partitions unchanged.
ARGS=("$@")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  case "${1:-}" in
    budget|sweep)
      ARGS+=(--task-id "$SLURM_ARRAY_TASK_ID") ;;
    *)
      ARGS+=(--shard "$SLURM_ARRAY_TASK_ID"
             --n-shards "${RNAGFN_NSHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}") ;;
  esac
fi

echo "[*] $(hostname)  cpus=${SLURM_CPUS_PER_TASK:-?}  run.py ${ARGS[*]}"
$PY run.py "${ARGS[@]}"

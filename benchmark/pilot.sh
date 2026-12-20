#!/usr/bin/env bash
# The pilot: does the campaign RUN correctly, end to end, at small scale?
#
#   bash benchmark/pilot.sh [seconds] [outdir]
#
# Four targets, two seeds, a short budget (default 60s per method). It is not a scientific result and
# must not be reported as one -- it exists to catch the things that waste a
# whole allocation: a comparator that is not installed, an output file that
# two array cells overwrite, a method that overruns its budget, a solution
# that does not re-verify.
#
# Everything here is CPU-only except the GFlowNet rows, which are skipped if
# torch is missing, so the pilot runs on a login node or a laptop.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"

seconds="${1:-60}"
out="${2:-results/pilot}"
# python3, not python: many systems ship no bare `python`, and the failure
# is an unhelpful "command not found" after the pilot has already started.
PY="${RNAGFN_PY:-python3}"

targets=(junction_d4_s3 junction_d5_s5 taneda_8 taneda_26)
methods=(uniform boltzmann rnainverse adaptive_walk samfeo)

if $PY -c "import torch" 2>/dev/null; then
  methods+=(gflownet_training gflownet_inference)
else
  echo "[!] torch missing: running the pilot without the GFlowNet rows"
fi

if ! $PY -c "import samfeo, sys; ok, why = samfeo.available(); print(why); sys.exit(0 if ok else 1)"; then
  echo
  echo "[!] SAMFEO is the comparator this benchmark exists to run against."
  echo "    The pilot will continue without it, but the campaign should not:"
  echo "    run tools/fetch_samfeo.sh first."
  echo
fi

mkdir -p "$out"
echo "[*] pilot: ${#targets[@]} targets x ${seconds}s x ${#methods[@]} methods -> $out"
echo

$PY run.py smoke

for target in "${targets[@]}"; do
  echo
  echo "=== $target ==="
  $PY run.py budget --target "$target" --seconds "$seconds" --seeds 0 1 \
      --methods "${methods[@]}" --max-length 200 --out "$out" \
      --umfe-seconds 30
done

echo
echo "=== re-verification (must pass) ==="
$PY run.py verify --out "$out" --limit 200

echo
echo "=== comparison ==="
$PY run.py compare --out "$out" --reference 'adaptive walk (local search)'

cat <<'NOTE'

Pilot checklist -- read the output above before launching the campaign:

  [ ] every method ran on every target, SAMFEO included (no SKIPPED lines)
  [ ] re-verification passed with 0 failures
  [ ] no run overran its budget by more than a few percent
  [ ] each (target, seed) wrote its own result file; none overwrote another
  [ ] the diversity comparison had enough solutions, or said where it did not
  [ ] wall-clock per target x method is small enough that 600s x 20 targets
      x 5 seeds x N methods fits the allocation

The numbers themselves are not results. The budget is short and the target
set is four structures chosen for speed.
NOTE

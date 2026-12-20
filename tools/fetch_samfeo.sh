#!/usr/bin/env bash
# Fetch SAMFEO (Zhou et al. 2023), the head-to-head comparator.
#
#   tools/fetch_samfeo.sh [commit-ish]
#
# Clones into $RNAGFN_DATA/SAMFEO (default: data/SAMFEO next to the repo) and
# pins the checkout, because the paper has to name the exact version it was
# compared against. Pass a commit to reproduce an earlier comparison.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${RNAGFN_DATA:-$here/data}/SAMFEO"
pin="${1:-}"

mkdir -p "$(dirname "$root")"

if [ -d "$root/.git" ]; then
  echo "already present: $root"
else
  git clone https://github.com/shanry/SAMFEO.git "$root"
fi

if [ -n "$pin" ]; then
  git -C "$root" fetch --all --tags
  git -C "$root" checkout "$pin"
fi

commit="$(git -C "$root" rev-parse HEAD)"
echo "SAMFEO at $root"
echo "commit $commit"
echo
echo "Record this commit in the paper's methods section."
echo "Dependencies (numpy, pandas, ViennaRNA) are already in environment.yml;"
echo "SAMFEO needs no GPU."
echo
echo "Check the adapter end to end with:"
echo "  python samfeo.py '(((.(((....))).)))'"

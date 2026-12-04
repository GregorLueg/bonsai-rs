#!/usr/bin/env bash
#
# The README benchmark from the data release: simulated Baron counts ->
# Rust Sanity (f32) -> `bonsai_prepared::<f32>` at the defaults -> scoring
# against the generating tree. Approximate and exact search, every size.
#
#   ./run_release.sh                      every size in SIZES, both searches
#   ./run_release.sh 5000                 one size
#   SEARCHES=approx ./run_release.sh      one search
#
# Each simulation is read from work_release/sim/n<size>/, as `prep.py simulate`
# or the release's n<size>.tar unpacked there leaves it. Each run writes to
# work_release/n<size>_<search>/. results_release.tsv collects them.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS="$HERE/target/release/harness"
PY=(uv run --with click,numpy,polars,beartype "$HERE/prep.py")
SIZES=(512 5000 10000 25000)
read -r -a SEARCHES <<< "${SEARCHES:-approx exact}"
[[ $# -eq 1 ]] && SIZES=("$1")

(cd "$HERE" && cargo build --release)
echo "bonsai-rs $(cd "$HERE/../.." && git rev-parse --short HEAD), $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"

for n in "${SIZES[@]}"; do
  sim="$HERE/work_release/sim/n$n"
  for search in "${SEARCHES[@]}"; do
    dir="$HERE/work_release/n${n}_$search"
    mkdir -p "$dir"
    echo
    echo "=== n$n $search, load $(uptime | sed 's/.*load averages*: //') ==="
    if [[ "$search" == exact ]]; then
      SEARCH=exact "$HARNESS" pipeline "$sim" "$dir"
    else
      "$HARNESS" pipeline "$sim" "$dir"
    fi
    "${PY[@]}" truth --sim "$sim" --out "$dir"
    "$HARNESS" score "$dir" | grep -v '^score: wrote'
  done
done

out="$HERE/results_release.tsv"
printf 'n_cells\tn_features\tsearch\tsanity_seconds\ttree_seconds\tloglik\trobinson_foulds\tdistance_recovery\n' > "$out"
for dir in "$HERE"/work_release/n*_*/; do
  [[ -f "$dir/metrics.tsv" ]] || continue
  name="$(basename "$dir")"; n="${name%_*}"; n="${n#n}"; search="${name##*_}"
  awk -F'\t' -v n="$n" -v s="$search" -v tree="$(cat "$dir/ours_seconds.txt")" '
    FNR == NR { kv[$1] = $2; next }
    $1 == "bonsai-rs" { print n "\t" kv["n_features_ours"] "\t" s "\t" kv["sanity_seconds"] "\t" tree "\t" $5 "\t" $3 "\t" $2 }
  ' "$dir/prep.tsv" "$dir/metrics.tsv" >> "$out"
done
sort -t$'\t' -k1,1n -k3,3 -o "$out" "$out"
column -t -s$'\t' "$out"

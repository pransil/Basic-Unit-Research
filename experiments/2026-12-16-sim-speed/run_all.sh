#!/bin/bash
# Run every tier on every simulator and backend this machine has, one batch size per process so a failure
# (e.g. Genesis refusing a large build) is recorded as a {"fail": ...} line.
# usage: OUT=~/devel/basic-units/runs/sim-bench-2026-12-16 PY=python bash run_all.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"; R="$OUT/results.jsonl"
run() {
  line=$(timeout 1500 "$PY" "$HERE/bench.py" "$@" 2>>"$OUT/stderr.log" | grep '^{')
  if [ -n "$line" ]; then echo "$line" >> "$R"; else echo "{\"fail\": \"$*\"}" >> "$R"; fi
}
for T in T1 T2 T3; do
  for B in 1 64 256 1024 4096; do run mujoco cpu $T $B; run genesis gpu $T $B; done
  for B in 1 64 256; do run genesis cpu $T $B; done
done

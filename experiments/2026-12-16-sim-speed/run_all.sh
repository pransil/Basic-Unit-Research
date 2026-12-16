#!/bin/bash
# Run every tier on every simulator and backend this machine has. Results: $OUT/results.jsonl
# usage: OUT=~/devel/basic-units/runs/sim-bench-2026-12-16 PY=python bash run_all.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"; R="$OUT/results.jsonl"
run() { timeout 1500 "$PY" "$HERE/bench.py" "$@" 2>>"$OUT/stderr.log" | grep '^{' >> "$R" || echo "{\"fail\": \"$*\"}" >> "$R"; }
for T in T1 T2 T3; do
  run mujoco cpu $T 1,64,256,1024,4096
  run genesis gpu $T 1,64,256,1024,4096
  run genesis cpu $T 1,64,256
done

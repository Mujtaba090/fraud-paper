#!/bin/bash
# Runs every experiment, two at a time, one CPU thread each.
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p results/runs models
{ for s in 42 7 2026; do for c in baseline improved; do echo "$c $s"; done; done
  echo "protocol_a 42"
  for s in 42 7 2026; do for c in no_iqr ratio10; do echo "$c $s"; done; done; } |
xargs -P 2 -L 1 sh -c 'python3 src/train.py $0 $1 > results/runs/$0_s$1.log 2>&1'

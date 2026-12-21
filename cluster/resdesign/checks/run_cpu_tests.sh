#!/bin/bash
# Run CPU tests on a vis node (nice 19, 2 torch threads each), in parallel; one .out per test. Args: test names (default all).
cd "$(dirname "$0")/.." || exit 1
PY=/scratch/gpfs/KARTHIKN/wc9403/project/slowrun-venv/bin/python
T="${@:-test1_sandwich test2_preln test3_layerscale test5_optstep jax_xcheck}"
for t in $T; do ( OMP_NUM_THREADS=2 nice -n 19 $PY -B checks/$t.py > checks/$t.out 2>&1; echo "rc=$?" >> checks/$t.out ) & done
wait
for t in $T; do echo "=== $t"; grep -v Warning checks/$t.out | grep -v "^  " | tail -n 14; done

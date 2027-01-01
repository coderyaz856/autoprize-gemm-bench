#!/bin/bash
T=$(mktemp -d); cc -O2 -mavx2 -mfma harness/judge.c -o $T/judge -ldl -lm
for f in lead/entries/1024/lead_01_*.c; do python3 probes/leafprof.py $f $T/p.c && cc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -w -DRATIO=1.317 -shared -fPIC $T/p.c -o $T/p.so && for i in 1 2; do taskset -c 1 $T/judge $T/p.so 1024 9 2>&1 | sed 's/^\([0-9]\)/RES \1/'; done; done

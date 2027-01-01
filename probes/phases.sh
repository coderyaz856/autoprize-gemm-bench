#!/bin/bash
# Per-phase cycles of the 1024 leader and of our packing change, on Zen 3.
set -e; T=$(mktemp -d); cc -O2 -mavx2 -mfma harness/judge.c -o $T/judge -ldl -lm
b(){ cc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -w -shared -fPIC $1 -o $2; }
python3 probes/mkprof.py lead/entries/1024/lead_01_34635_saatvik-viniak.c $T/a.c; b $T/a.c $T/a.so
python3 probes/mkprof.py entries/1024/ours_split_pack.c $T/s.c; b $T/s.c $T/s.so
cat /sys/kernel/mm/transparent_hugepage/enabled; grep MHz /proc/cpuinfo | head -2
for i in 1 2 3 4 5; do for k in a s; do echo "$k: $(taskset -c 1 $T/judge $T/$k.so 1024 15 2>&1 | tr '\n' ' ')"; done; done

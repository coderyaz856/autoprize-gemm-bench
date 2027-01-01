#!/bin/bash
# 16: search on from the leader's own order, order and instruction lengths, one seed per physical core.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/16/lead_01_*.c) -o $T/lead.so; cp probes/graphs/c16*.txt $T/; cd $T
for c in 1 3; do taskset -c $c ./ssa 16 @c16_full.txt - 0 ${SECS:-400} $RANDOM ./lead.so 2>&1 | sed 's/^/RES /' > o$c & done; wait; cat o1 o3

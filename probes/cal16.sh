#!/bin/bash
# Calibration: the 16 leader's own order through the search tool beside the entry itself.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/16/lead_01_*.c) -o $T/lead.so; cp probes/graphs/c16*.txt $T/; cd $T
for i in 1 2 3; do taskset -c 1 ./ssa 16 @c16_full.txt - 0 0 $i ./lead.so 2>&1 | sed 's/^/RES /'; done; taskset -c 1 ./ssa 16 @c16_full.txt - 0 40 7 ./lead.so 2>&1 | grep best: | sed 's/^/RES /'

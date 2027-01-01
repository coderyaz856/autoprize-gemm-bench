#!/bin/bash
# Kernels for 13 and 15 cut from larger ones: time every start (B in place, copied, half copied), then search on from the best three of each size.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/0/lead_01_*.c) -o $T/lead.so; cp probes/graphs/*.txt $T/; cd $T; S=${SECS:-100}
one(){ N=$1; c=$2; for f in c${N}_*.txt; do echo "$(taskset -c $c ./ssa $N @$f - 0 0 1 ./lead.so 2>&1 | grep -o 'start: [0-9.]*\|leader: [0-9.]*\|slow path.*\|does not.*' | tr '\n' ' ') $f"; done > st$N; sed 's/^/RES /' st$N
for f in $(grep ^start st$N | sort -k2 -n | awk '{print $NF}' | head -${TOP:-3}); do taskset -c $c ./ssa $N @$f - 0 $S $RANDOM ./lead.so 2>&1 | sed "s/^/RES $f | /"; done; }
if [ -n "$ONLY" ]; then one $ONLY 1 > o1 & wait; else one 13 1 > o1 & one 15 3 > o2 & wait; fi; cat o1 o2

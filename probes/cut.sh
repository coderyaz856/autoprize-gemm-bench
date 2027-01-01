#!/bin/bash
# Kernels cut from a larger one: time every start, then search on from the best four.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/0/lead_01_*.c) -o $T/lead.so; cp probes/graphs/*.txt $T/; cd $T; S=${SECS:-120}; N=${SIZE:-15}
for f in c${N}_*.txt; do echo "$(taskset -c 1 ./ssa $N @$f - 0 0 1 ./lead.so 2>&1 | grep -o 'start: [0-9.]*\|leader: [0-9.]*\|slow path.*\|does not.*' | tr '\n' ' ') $f"; done | tee st.txt | sed 's/^/RES /'
b=($(grep ^start st.txt | sort -k2 -n | awk '{print $NF}' | head -4))
(for f in ${b[0]} ${b[2]}; do taskset -c 1 ./ssa $N @$f - 0 $S $RANDOM ./lead.so 2>&1 | sed "s/^/RES $f | /"; done) > o1 & (for f in ${b[1]} ${b[3]}; do taskset -c 3 ./ssa $N @$f - 0 $S $RANDOM ./lead.so 2>&1 | sed "s/^/RES $f | /"; done) > o2 & wait; cat o1 o2

#!/bin/bash
# What unaligned reads and writes cost in the cut kernels (timing only).
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; cp probes/graphs/d*.txt $T/; for n in 0 16; do gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/$n/lead_01_*.c) -o $T/lead$n.so; done; cd $T
for i in 1 2 3 4 5; do for f in d*.txt; do N=${f:1:2}; echo "$f $(taskset -c 1 ./ssa $N @$f - 0 0 $i ./lead0.so 2>&1 | grep -o 'start: [0-9.]*\|leader: [0-9.]*' | tr '\n' ' ')"; done; done | sort | awk '{a[$1]=a[$1]" "$3; l[$1]=l[$1]" "$5} END{for(k in a) print "RES",k,a[k]," leader",l[k]}' | sort

#!/bin/bash
# Does it pay to give every 64 byte block a fixed number of instructions? PER 0: as short as possible.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; cp probes/graphs/*.txt $T/; for n in 0 16; do gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/$n/lead_01_*.c) -o $T/lead$n.so; done; cd $T
run(){ c=$1; shift; for z in 1 2 3 4 5; do for q in "$@"; do set -- $q; for p in 0 8 9 10; do echo "$2 PER$p $(REFCHK=$4 PER=$p taskset -c $c ./ssa $1 @$2 - 0 0 $z ./lead$3.so 2>&1 | grep -o 'start: [0-9.]*\|leader: [0-9.]*' | tr '\n' ' ')"; done; done; done; }
run 1 "16 c16_full.txt 16" "15 c15_3_14_p.txt 0" "15 c15_3_8_p.txt 0" > a1 & run 3 "23 c23_loop.txt 0" "13 $(ls c13*.txt | head -1) 0" "13 $(ls c13*.txt | tail -1) 0" > a3 & wait
cat a1 a3 | awk '{k=$1" "$2; a[k]=a[k]" "$4; l[k]=l[k]" "$6} END{for(k in a) print "RES",k,a[k]," leader",l[k]}' | sort

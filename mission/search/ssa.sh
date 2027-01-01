#!/bin/bash
# Schedule search on the chip for the 13 and 15 kernels, two at a time on separate physical cores.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/0/lead_01_*.c) -o $T/lead.so; cd $T; S=${SECS:-90}
one(){ local c=$1; shift; for a in "$@"; do taskset -c $c ./ssa $a $S $RANDOM ./lead.so 2>&1 | sed "s/^/RES $a | /"; done; }
one 1 "13 4,4,4,1 4,4,4,0 0" "13 4,4,4,1 5,5,5,0 0" "13 5,4,4 0,4,4 0" "15 4,4,4,3 5,5,5,0 0" "15 4,4,4,3 5,5,5,5 0" > o1 & one 3 "13 4,4,4,1 4,4,4,0 1" "13 4,3,3,3 4,4,4,4 0" "13 4,3,3,3 4,4,4,4 1" "15 4,4,4,3 5,5,5,0 1" "15 4,4,4,3 5,5,5,5 1" > o2 & wait; cat o1 o2

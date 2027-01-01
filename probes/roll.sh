#!/bin/bash
# Rolling-row kernels for 13 and 15: patterns, offsets, B in place or packed; two at a time on separate physical cores.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/0/lead_01_*.c) -o $T/lead.so; cd $T; S=${SECS:-45}
one(){ local c=$1; shift; for a in "$@"; do set -- $a; INPL=$6 MEMY=$5 taskset -c $c ./ssa $1 $2 $3 $4 $S $RANDOM ./lead.so 2>&1 | sed "s/^/RES $a | /"; done; }
one 1 "13 0,2,5,7 PkPkPkPkk 0 0 1" "13 0,3,5,8 PkkPkkPkkk 0 0 1" "13 0,3,6,9 PkkkkPkkkkk 0 0 1" "13 0,3,6,9 Pkkkkkkkkkkk 0 0 1" "15 0,3,6,8 PkPkkPkPkkk 0 0 1" > o1 &
one 3 "13 0,2,5,7 PkPkPkPkk 0 0 0" "13 0,3,5,8 PkkPkkPkkk 0 0 0" "15 0,3,6,9 PkkPkkPkkkkk 0 0 1" "15 0,3,6,9 PkkkkkPkkkkkk 0 0 1" "15 0,3,6,9 PkkPkkPkkkkk 0 0 0" > o2 & wait; cat o1 o2

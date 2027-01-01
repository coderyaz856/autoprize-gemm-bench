#!/bin/bash
# Our entries (ours/N/*.c) against the three leaders of the same board, timed in turns inside whole products on one core. The first column of each group is the board leader.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/inp/tm.c -o $T/tm -ldl -lm
for n in ${SIZES:-256 512 1024 2048}; do ls ours/$n/*.c > /dev/null 2>&1 || continue; mkdir $T/$n; for f in lead/entries/$n/lead_*.c ours/$n/*.c; do /usr/bin/cc $FL $f -o $T/$n/$(basename ${f%.c}).so & done; wait; done
cd $T; for z in 1 2 3; do for n in ${SIZES:-256 512 1024 2048}; do [ -d $n ] || continue; a=$(ls $n/lead_01_*.so); b=$(ls $n/*.so | grep -v lead_01_ | shuf); case $n in 2048) R=21;; 1024) R=101;; *) R=81;; esac; taskset -c 1 ./tm $n $R ./$a $(printf './%s ' $b) | sed "s/^RES/RES $n round $z/"; done; done

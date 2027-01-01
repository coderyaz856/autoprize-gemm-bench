#!/bin/bash
# Timing only (results are wrong on purpose): the 1024 leader with some broadcasts removed, to see what fewer loads would buy in place.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; for l in 0 1 2 3; do gcc $FL -DLESS=$l probes/inp/less.c -o $T/l$l.so; done; gcc -O2 probes/inp/tm.c -o $T/tm -ldl -lm; cd $T; for r in 1 2; do taskset -c 1 ./tm 1024 41 ./l0.so ./l1.so ./l2.so ./l3.so; done

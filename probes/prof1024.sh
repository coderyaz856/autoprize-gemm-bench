#!/bin/bash
# Where the time goes in the base #35386 and in our version of it.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w -DRATIO=1.317"; B=$(ls lead/entries/1024/*_35386_*.c); P=$PWD/probes
cp $B $T/a.c; python3 probes/defer.py $B $T/b.c del; cd $T; for v in a b; do python3 $P/prof1024.py $v.c p$v.c; gcc $FL p$v.c -o p$v.so; done; gcc -O2 $P/inp/tm.c -o tm -ldl -lm
for v in a b; do echo "RES == $v (a base, b deferred)"; taskset -c 1 ./tm 1024 60 ./p$v.so 2>&1; done

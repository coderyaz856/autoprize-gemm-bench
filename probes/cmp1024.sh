#!/bin/bash
# The 1024 entry with deferred corrections against its base and the board leader, in turns, on two cores.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; B=$(ls lead/entries/1024/*_35386_*.c); L=$(ls lead/entries/1024/*_34635_*.c)
cp $B $T/base.c; cp $L $T/l34635.c; for m in del nop; do python3 probes/defer.py $B $T/defer_$m.c $m; done
cd $T; for f in *.c; do gcc $FL $f -o ${f%.c}.so & done; wait; gcc -O2 $OLDPWD/probes/inp/tm.c -o tm -ldl -lm
for r in 1 2 3; do taskset -c 1 ./tm 1024 151 ./base.so ./defer_del.so ./defer_nop.so ./l34635.so; done

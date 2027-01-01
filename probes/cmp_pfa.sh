#!/bin/bash
# Does fetching A rows ahead by hand help the 1024 tiles in place?
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; B=$(ls lead/entries/1024/*_35386_*.c); P=$PWD/probes; cp $B $T/base.c
for d in 256 512 1024 2048; do python3 $P/pfa.py $B $T/pf$d.c $d; done; cd $T; for f in *.c; do gcc $FL $f -o ${f%.c}.so & done; wait; gcc -O2 $P/inp/tm.c -o tm -ldl -lm
for r in 1 2 3; do taskset -c 1 ./tm 1024 121 ./base.so ./pf256.so ./pf512.so ./pf1024.so ./pf2048.so; done

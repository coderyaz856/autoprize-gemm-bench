#!/bin/bash
# cycles of one 256 product inside the 1024 leaders and the 2048 entries
T=$(mktemp -d); cp probes/leafcmp.c $T/; cp lead/entries/1024/lead_*_40974_*.c $T/n40974.c; cp lead/entries/1024/lead_*_34635_*.c $T/n34635.c; cp lead/entries/1024/lead_*_31375_*.c $T/n31375.c; cp lead/entries/2048/lead_*_33939_*.c $T/w33939.c; cp ours/2048/ours_2048_hint.c $T/wours.c; cd $T; grep -m1 "model name" /proc/cpuinfo | sed 's/^/RES /'
for f in n*.c w*.c; do d=; case $f in w*) d=-DL4;; esac; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -w $d -I. -DENTRY="\"$f\"" leafcmp.c -o $f.bin 2>&1 | head -3 | sed 's/^/RES /'; done
for i in $(seq 25); do for b in $(ls *.bin | shuf); do taskset -c 2 ./$b; done; done

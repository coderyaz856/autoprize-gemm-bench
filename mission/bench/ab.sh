#!/bin/bash
# alternative basis at 2048: what one sum fewer saves in the entry's level-2 operand pass (ours/ab/sumpass.c), against the time of our whole 2048 call, on one core
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops"; grep -m1 "model name" /proc/cpuinfo
gcc $FL -DNT ours/ab/sumpass.c -o $T/spnt; gcc $FL ours/ab/sumpass.c -o $T/sp; gcc -O2 probes/one.c -o $T/one -ldl
/usr/bin/cc $FL -shared -fPIC -w ours/2048/ours_2048_v6.c -o $T/n2048.so
for r in 1 2 3; do taskset -c 1 $T/spnt c 25 | sed "s/^/NT$r /"; taskset -c 1 $T/sp c 25 | sed "s/^/ST$r /"; echo "CALL2048 $r $(taskset -c 1 $T/one $T/n2048.so 2048 2048 2048)"; done

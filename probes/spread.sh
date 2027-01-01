#!/bin/bash
# Why do processes of the same entry differ? 256, 512, 1024, 2048, judge-like buffers, a fresh process each time
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/spread.c -o $T/spread -ldl; for x in 256:256_v2 512:512_v3 1024:1024_v5 2048:2048_v4; do gcc $FL ours/${x%:*}/ours_${x#*:}.c -o $T/${x%:*}.so; done; cd $T; grep -m1 "model name" /proc/cpuinfo | sed 's/^/RES /'; sed 's/^/RES THP /' /sys/kernel/mm/transparent_hugepage/enabled; sed 's/^/RES DEFRAG /' /sys/kernel/mm/transparent_hugepage/defrag; uname -r | sed 's/^/RES /'; nproc | sed 's/^/RES /'
E=$((SECONDS + 240)); while [ $SECONDS -lt $E ]; do for n in 256 512 1024 2048 256 512 1024; do taskset -c 1 ./spread ./$n.so $n; done; done

#!/bin/bash
# calibration for the cost model: block additions at every block size and stride, and the whole products at 256..2048; raw lines kept
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 -march=native probes/addbench.c -o $T/addbench; gcc -O2 probes/one.c -o $T/one -ldl; gcc -O2 probes/spread.c -o $T/spread -ldl
for n in 256 512 1024 2048; do f=$(ls ours/$n/ours_${n}_v*.c | sort -V | tail -1); done
cp ours/256/ours_256_v2.c ours/512/ours_512_v3.c ours/1024/ours_1024_v6.c ours/2048/ours_2048_v4.c $T/; cd $T; ls *.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"
for r in 1 2 3; do taskset -c 1 ./addbench | sed 's/^/RAW /'; for n in 256 512 1024; do echo "RAW TIME $n $(taskset -c 1 ./one ./ours_${n}_*.c.so $n $n $n)"; done; echo "RAW SPREAD 2048 $(taskset -c 1 ./spread ./ours_2048_v4.c.so 2048)"; done

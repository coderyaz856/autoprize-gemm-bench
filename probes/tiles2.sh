#!/bin/bash
# Seams: tile passes that fit the chip's store of decoded instructions. t64 two passes (limit 384 cycles), t32 four (384), u64 and u32 one pass per call (192, 96).
export REFCHK=1; T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; cp probes/graphs/[tu]*.txt $T/; cd $T
for z in 1 2 3 4; do for q in "64 t64" "32 t32" "64 u64" "32 u32"; do set -- $q; echo "RES $2 $(taskset -c 1 ./ssa $1 @$2.txt - 0 0 $z - 2>&1 | grep -o 'start: [0-9.]*')"; done; done
for q in "1 64 t64" "3 32 t32"; do set -- $q; (b=9999; B=; for i in 1 2 3 4; do taskset -c $1 ./ssa $2 @$3.txt - 0 ${TURN:-50} $RANDOM - $B > o$1 2>&1; grep "start:\|best:" o$1 | cut -c1-140 | sed "s/^/RES $2 /"; v=$(grep -o 'best: [0-9.]*' o$1 | cut -d' ' -f2); if awk "BEGIN{exit !(${v:-9999} < $b)}"; then b=$v; grep '^ORDER' o$1 | cut -d' ' -f2- > best$1; B=best$1; fi; done; echo "RES ORD t$2 $b $(cat best$1)") > r$1 & done; wait; cat r1 r3

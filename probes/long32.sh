#!/bin/bash
# 32 cubed: first five tiles of the leader unrolled, all tiles changed alike; one seed per physical core, turns from the best so far.
export REFCHK=1; T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; cp probes/graphs/c32_five.txt $T/; cd $T; E=$((SECONDS + ${SECS:-420}))
for c in 1 3; do (b=9999; B=; while [ $SECONDS -lt $E ]; do taskset -c $c ./ssa 32 @c32_five.txt - 0 ${TURN:-70} $RANDOM - $B > o$c 2>&1; grep "start:\|best:" o$c | cut -c1-140 | sed "s/^/RES $c /"; v=$(grep -o 'best: [0-9.]*' o$c | cut -d' ' -f2); if awk "BEGIN{exit !(${v:-9999} < $b)}"; then b=$v; grep '^ORDER' o$c | cut -d' ' -f2- > best$c; B=best$c; fi; done; echo "RES ORD 32 $b $(cat best$c)") > r$c & done; wait; cat r1 r3

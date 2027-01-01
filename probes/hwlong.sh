#!/bin/bash
# Longer search on the real chip from saved bodies (probes/try): real timings decide every step.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; cd probes; export EXT=2 FRESH=1; SECS=${SECS:-260}
val(){ for i in 1 2 3; do CALM=1 CAL=6 taskset -c $1 $T/search @$2 1 1 2>/dev/null | grep ^CAL | awk '{print $(NF-1)}'; done | sort -n | head -1; }
one(){ for r in 1 2 3; do f=$(shuf -n1 -e $STARTS); t=$(shuf -n1 -e 0.1 0.25 0.5); T0=$t taskset -c $1 $T/search @try/$f.s $SECS $RANDOM $T/$1.s 2>/dev/null | tail -1 | sed "s/^pad.*start/RES $f T0 $t start/"; v=$(val $1 $T/$1.s); echo "RES $f again $v"; echo "RES BODY $f $v $(gzip -9c $T/$1.s | base64 -w0)"; done; }
STARTS=${STARTS:-c_add_nine4 c_add_nine4 c_store_nine4 c_store_nine u4}; one 1 & one 3 & wait

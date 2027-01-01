#!/bin/bash
# Search on the real chip from block layouts; prints the best body of each run.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; cd probes; export EXT=2 WODD=1; SECS=${SECS:-35}
one(){ while read n s; do for t in 0.35 0.1; do [ $((RANDOM%2)) = 0 ] && continue; T0=$t timeout 100 taskset -c $1 $T/search "$s" $SECS $RANDOM $T/$1.s 2>/dev/null | tail -1 | sed "s/^pad.*start/RES $n T0 $t start/"; v=$(EXT=2 CALM=1 CAL=6 taskset -c $1 $T/search @$T/$1.s 1 1 2>/dev/null | grep ^CAL | awk '{print $(NF-1)}' | sort -n | head -1); echo "RES $n again $v"; if awk "BEGIN{exit !($v<49.2)}"; then echo "RES BODY $n $v $(gzip -9c $T/$1.s | base64 -w0)"; fi; done; done < <(shuf hw_specs.txt); }
one 1 & one 3 & wait

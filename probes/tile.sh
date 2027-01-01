#!/bin/bash
# Times loop bodies found with the chip model on the real chip: 10 seeded disturbances of each, three passes, minimum.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; cd probes; export EXT=2
one(){ for p in 1 2 3; do for f in lead_store lead_add $(ls sol/[kmno]?.s | sed 's/\.s$//'); do CAL=30 taskset -c $1 $T/search @$f.s 1 1 2>/dev/null | grep '^CAL'; done; done; }
one 1 > $T/1 & one 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$2; for(i=3;i<=NF-2;i++) k=k" "$i; if(!(k in m)||$(NF-1)<m[k]) m[k]=$(NF-1); if($(NF)>x[k]) x[k]=$NF} END {for(k in m) print "RES CAL "k" "m[k]" "x[k]}'

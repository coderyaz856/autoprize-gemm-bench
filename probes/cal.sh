#!/bin/bash
# Times the same seeded set of disturbed loop orders on every machine, in five passes spread over time, to fit the chip model.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; cd probes
one(){ CAL=60 taskset -c $1 $T/search "$2" 1 1 | grep '^CAL'; }
all(){ for p in 1 2 3 4 5; do for f in lead_store lead_add sol/c1 sol/c2 sol/c3 sol/d1 sol/d2 sol/d3 sol/d4 sol/a3; do one $1 @$f.s; done; one $1 "Sp Sp Sp Sp"; one $1 "Pp Pp Pp Pp"; done; }
all 1 > $T/1 & all 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$2; for(i=3;i<=NF-2;i++) k=k" "$i; if(!(k in m)||$(NF-1)<m[k]) m[k]=$(NF-1); if($(NF)>x[k]) x[k]=$NF; n[k]++} END {for(k in m) print "RES CAL "k" "m[k]" "x[k]}'

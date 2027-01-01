#!/bin/bash
# Real cycles of saved bodies, best of several passes on two cores.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; cd probes; export EXT=2 CALM=1 FRESH=1
one(){ for p in 1 2 3 4 5 6; do for f in try/*.s; do CAL=8 taskset -c $1 $T/search @$f 1 1 2>/dev/null | grep '^CAL' | awk -v k="$(basename $f .s)" '{print k" "$(NF-1)}'; done; done; }
one 1 > $T/1 & one 3 > $T/3 & wait; cat $T/1 $T/3 | awk '{if(!($1 in m)||$2<m[$1]) m[$1]=$2} END{for(k in m) print "RES "k" "m[k]}' | sort

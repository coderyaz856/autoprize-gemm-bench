#!/bin/bash
# Long search: SIZE; GLOB of graphs. Every start 1 s, the best six 25 s each, then the best three in turns of 60 s, always from the best order so far, until SECS are over. One size per physical core.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; cp probes/graphs/*.txt $T/; for n in 0 16; do gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/$n/lead_01_*.c) -o $T/lead$n.so; done; cd $T; E=$((SECONDS + ${SECS:-1500}))
one(){ N=$1; c=$2; L=./lead0.so; [ $N = 16 ] && L=./lead16.so; for f in c${N}_*.txt; do echo "$(taskset -c $c ./ssa $N @$f - 0 0 1 $L 2>&1 | grep -o 'start: [0-9.]*\|leader: [0-9.]*\|does not.*' | tr '\n' ' ') $f"; done > st$N; sort -k2 -n st$N | grep ^start | head -30 | sed 's/^/RES /'
go(){ f=$1; s=$2; [ -f $f.best ] && B=$f.best || B=; taskset -c $c ./ssa $N @$f - 0 $s $RANDOM $L $B > $f.log 2>&1; v=$(grep -o 'best: [0-9.]*' $f.log | tail -1 | cut -d' ' -f2); [ -z "$v" ] && return; o=$(cat $f.v 2>/dev/null || echo 9999); if awk "BEGIN{exit !($v < $o)}"; then echo $v > $f.v; grep '^ORDER' $f.log | cut -d' ' -f2- > $f.best; fi; echo "RES $N $f $s s: $v (leader $(grep -o 'leader [0-9.]*' $f.log | tail -1 | cut -d' ' -f2)) best $(cat $f.v)"; }
for f in $(grep ^start st$N | sort -k2 -n | awk '{print $NF}' | head -6); do go $f 25; done
while [ $SECONDS -lt $E ]; do for f in $(for v in c${N}_*.v; do echo "$(cat $v) ${v%.v}"; done | sort -n | head -3 | awk '{print $2}'); do go $f 60; done; done
f=$(for v in c${N}_*.v; do echo "$(cat $v) ${v%.v}"; done | sort -n | head -1 | awk '{print $2}'); echo "RES BEST $N $f $(cat $f.v)"; echo "RES ORD $N $f $(cat $f.best)"; }
one ${A:-13} 1 > o1 & one ${B:-15} 3 > o2 & wait; cat o1 o2

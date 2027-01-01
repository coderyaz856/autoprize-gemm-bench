#!/bin/bash
# Search on with a fixed number of instructions per 64 byte block, from the best orders so far.
T=$(mktemp -d); g++ -O2 -march=znver3 -w probes/ssa.cpp -o $T/ssa -ldl; cp probes/graphs/*.txt probes/starts/*.best $T/; for n in 0 16; do gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/$n/lead_0[12]_*_SohaibAli9.c) -o $T/lead$n.so; done; cd $T; E=$((SECONDS + ${SECS:-900}))
one(){ N=$1; c=$2; L=./lead0.so; [ $N = 16 ] && L=./lead16.so
go(){ f=$1; p=$2; s=$3; k=$f.$p; B=$f.best; [ -f $k.best ] && B=$k.best; PER=$p taskset -c $c ./ssa $N @$f - 0 $s $RANDOM $L $B > $k.log 2>&1; v=$(grep -o 'best: [0-9.]*' $k.log | tail -1 | cut -d' ' -f2); [ -z "$v" ] && { echo "RES $N $k failed $(tail -1 $k.log | cut -c1-100)"; return; }; o=$(cat $k.v 2>/dev/null || echo 9999); if awk "BEGIN{exit !($v < $o)}"; then echo $v > $k.v; grep '^ORDER' $k.log | cut -d' ' -f2- > $k.best; fi; echo "RES $N $k $s s: $v from $(grep -o 'start: [0-9.]*' $k.log | cut -d' ' -f2) (leader $(grep -o 'leader [0-9.]*' $k.log | tail -1 | cut -d' ' -f2)) best $(cat $k.v)"; }
for f in c${N}_*.best; do f=${f%.best}; for p in 0 8 9 10; do go $f $p 25; done; done
while [ $SECONDS -lt $E ]; do for k in $(for v in c${N}_*.v; do echo "$(cat $v) ${v%.v}"; done | sort -n | head -2 | awk '{print $2}'); do go ${k%.*} ${k##*.} 60; done; done
k=$(for v in c${N}_*.v; do echo "$(cat $v) ${v%.v}"; done | sort -n | head -1 | awk '{print $2}'); echo "RES BEST $N $k $(cat $k.v)"; echo "RES ORD $N $k $(cat $k.best)"; }
one 15 1 > o1 & one 16 3 > o2 & wait; cat o1 o2

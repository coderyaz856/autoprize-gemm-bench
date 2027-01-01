#!/bin/bash
# Reorder the tiles of the 1024 entry on the real chip, timed as the 256 leaf calls them. a: base #35386, b: ours without corrections in the tiles.
T=$(mktemp -d); P=$PWD/probes; B=$(ls lead/entries/1024/*_35386_*.c); SECS=${SECS:-100}; mkdir $T/a $T/b; cp $B $T/a.c; python3 $P/defer.py $B $T/b.c del; FN="p128_store p128_store_q p128_addU p128_u3U"
for v in a b; do python3 $P/insitu.py $T/$v.c $T/$v $FN; done; g++ -O2 -march=native -w $P/insitu.cpp -o $T/insitu -ldl; cd $T
J=$(for v in a b; do for f in $FN; do echo $v:$f; done; done | shuf); set -- $J
one(){ c=$1; shift; for j; do v=${j%%:*}; f=${j#*:}; t=$(shuf -n1 -e 0.3 1 2); echo "RES $v $(taskset -c $c ./insitu $v $f $SECS $RANDOM $t - o$c$v$f)"; tr '\n' ';' < o$c$v$f | sed "s/^/RES ORD $v $f /"; echo; done; }
one 1 $1 $2 $3 $4 & one 3 $5 $6 $7 $8 & wait

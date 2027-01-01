#!/bin/bash
# Reorder search inside real products for the 512 and 256 leaders, one core each.
export SHARE=1; T=$(mktemp -d); P=$PWD/probes; SECS=${SECS:-1260}; g++ -O2 -march=native -w $P/whole.cpp -o $T/whole -ldl
for n in 512 256; do mkdir $T/$n; f=$(ls lead/entries/$n/lead_01_*.c); echo "RES $n from $f"; python3 $P/whole.py $f $T/$n > /dev/null; done
one(){ t=$(shuf -n1 -e 0.0005 0.001 0.002); s=-; [ -d $P/orders_$2 ] && s=$P/orders_$2; (echo "T0 $t start $s"; taskset -c $1 $T/whole $T/$2 $SECS $RANDOM $t $s) > $T/$2.txt; }
one 1 512 & one 3 256 & wait; for n in 512 256; do sed "s/^/RES $n /" $T/$n.txt; done

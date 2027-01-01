#!/bin/bash
# Reorder search inside real products for the 2048 entry #37940 (one process per machine).
T=$(mktemp -d); P=$PWD/probes; SECS=${SECS:-1380}; g++ -O2 -march=native -w $P/whole.cpp -o $T/whole -ldl; f=$(ls lead/entries/2048/*_37940_*.c); python3 $P/whole.py $f $T > /dev/null
t=$(shuf -n1 -e 0.0005 0.001 0.002); s=-; [ -d $P/orders_2048 ] && s=$P/orders_2048; echo "RES 2048 T0 $t start $s"; taskset -c 1 $T/whole $T $SECS $RANDOM $t $s | sed 's/^/RES 2048 /'

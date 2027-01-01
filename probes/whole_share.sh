#!/bin/bash
# Reorder search over all tiles of our 1024 version inside real products (one process per machine).
export SHARE=1; T=$(mktemp -d); P=$PWD/probes; B=$(ls lead/entries/1024/*_35386_*.c); SECS=${SECS:-1260}; mkdir $T/b; python3 $P/defer.py $B $T/b.c del
python3 $P/whole.py $T/b.c $T/b > /dev/null; g++ -O2 -march=native -w $P/whole.cpp -o $T/whole -ldl; cd $T
t=$(shuf -n1 -e 0.0005 0.001 0.002); s=-; [ -d $P/orders_whole ] && s=$P/orders_whole; echo "RES T0 $t start $s"; taskset -c 1 ./whole b $SECS $RANDOM $t $s | sed 's/^/RES /'

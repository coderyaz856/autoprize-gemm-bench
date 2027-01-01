#!/bin/bash
# One broadcast of the known-good layout also needs a shuffle pipe: cycles by its place, for several loop-closing op counts.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; export CALM=1
S="#P0a S1u P0b S1v P2a S3u P2b S3v P4a S5u P4b S5v P6a S7u P6b S7v"
go(){ for p in 1 2 3 4; do for e in 2 3 4 5 6 8; do for w in $(seq 0 31); do ONEW=$w EXT=$e CAL=4 taskset -c $1 $T/search "$S" 1 1 2>/dev/null | grep '^CAL' | awk -v k="$e $w" '{print k" "$(NF-1)}'; done; done; done; }
go 1 > $T/1 & go 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$1" "$2; if(!(k in m)||$3<m[k]) m[k]=$3} END{split("0 1 2 3 20 21 50 51",P," "); for(e=2;e<9;e++) if((e" 0") in m) for(b=0;b<4;b++){s="RES ext "e" block "b; for(w=1;w<9;w++)s=s"  "(b*64+P[w])" "m[e" "(b*8+w-1)]; print s}}'

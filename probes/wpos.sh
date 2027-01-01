#!/bin/bash
# One swap at a chosen place of the known-good layout: cycles by place.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; export EXT=2 CALM=1
go(){ for p in 1 2 3 4; do for b in 0 2 4 6; do for w in 1 2 3 4 5 6; do s="#"; for q in 0 2 4 6; do k=P; [ $q = $b ] && k=R; d=$((q+1)); s="$s${k}${q}a S${d}u ${k}${q}b S${d}v "; done; WPOS=$w CAL=5 taskset -c $1 $T/search "${s% }" 1 1 2>/dev/null | grep '^CAL' | awk -v k="$b $w" '{print k" "$(NF-1)}'; done; done; done; }
go 1 > $T/1 & go 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$1" "$2; if(!(k in m)||$3<m[k]) m[k]=$3} END{for(b=0;b<8;b+=2){s="RES block "b/2" (starts at "b*32"):"; for(w=1;w<7;w++)s=s" p"(b*32+w)%6"/"w" "m[b" "w]; print s}}'

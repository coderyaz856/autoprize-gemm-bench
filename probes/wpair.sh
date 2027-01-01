#!/bin/bash
# Two swaps at chosen places of one block of the known-good layout.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; export EXT=2 CALM=1
go(){ for p in 1 2 3; do for b in 0 2 4 6; do s="#"; for q in 0 2 4 6; do k=P; [ $q = $b ] && k=R; d=$((q+1)); s="$s${k}${q}a S${d}u ${k}${q}b S${d}v "; done; for w in 1 2 3 4 5 6 7; do for v in $(seq $((w+1)) 9); do [ $v -lt 3 ] && continue; WPOS=$w WPOS2=$v CAL=4 taskset -c $1 $T/search "${s% }" 1 1 2>/dev/null | grep '^CAL' | awk -v k="$b $w $v" '{print k" "$(NF-1)}'; done; done; done; done; }
go 1 > $T/1 & go 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$1" "$2" "$3; if(!(k in m)||$4<m[k]) m[k]=$4} END{for(b=0;b<8;b+=2)for(w=1;w<8;w++){s="RES pair "b/2" "w":"; for(v=w+1;v<10;v++) if((b" "w" "v) in m) s=s" "v"/"m[b" "w" "v]; print s}}'

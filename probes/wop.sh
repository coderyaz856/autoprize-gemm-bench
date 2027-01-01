#!/bin/bash
# The all-mixed layout with other instructions in place of the swap, to see what makes it slow.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; export EXT=2
Q="#Q0a S1u Q0b S1v Q2a S3u Q2b S3v Q4a S5u Q4b S5v Q6a S7u Q6b S7v"; O="#Q0a S1u Q0b S1v P2a S3u P2b S3v P4a S5u P4b S5v P6a S7u P6b S7v"
go(){ for p in 1 2 3; do for w in 0 1 2 3 4 5 6 7 9; do for l in 0 1; do for n in pad raw; do if [ $n = raw ]; then export NOPAD=1; else unset NOPAD; fi; for q in allQ oneQ; do [ $q = allQ ] && s="$Q" || s="$O"; WOP=$w LOP=$l CAL=14 taskset -c $1 $T/search "$s" 1 1 2>/dev/null | grep '^CAL' | awk -v k="$q wop$w lop$l $n" '{print k" "$(NF-3)" "$(NF-1)}'; done; done; done; done; done; }
go 1 > $T/1 & go 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$1" "$2" "$3" "$4" "$5; if(!(k in m)||$6<m[k]) m[k]=$6} END{for(q=0;q<2;q++)for(w=0;w<10;w++)for(l=0;l<2;l++)for(n=0;n<2;n++){k=(q?"oneQ":"allQ")" wop"w" lop"l" "(n?"raw":"pad"); if((k" 1") in m){s="RES "k; for(c=1;c<14;c++)s=s" "m[k" "c]; print s}}}'

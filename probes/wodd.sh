#!/bin/bash
# Swaps at even, odd or free places of the body.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; export EXT=2
Q="#Q0a S1u Q0b S1v Q2a S3u Q2b S3v Q4a S5u Q4b S5v Q6a S7u Q6b S7v"; O="#Q0a S1u Q0b S1v P2a S3u P2b S3v P4a S5u P4b S5v P6a S7u P6b S7v"
N="#Q0a Q0b S1u Q2a S1v Q2b S3u Q4a S3v Q4b Q5a S6u Q5b S6v Q7a S8u Q7b S8v Q9a Q9b S10u Q11a S10v Q11b S12u Q13a Q13b S12v Q14a S15u Q14b S15v"
R="#Q0a Q0b T1u Q2A T1v Q2b T3u Q4A T3v Q4b Q5a T6u Q5B T6v Q7a T8u Q7B T8v Q9a Q9b T10u Q11A T10v Q11b T12u Q13A T12v Q13b Q14a T15u Q14B T15v"
go(){ for p in 1 2 3; do for w in 0 1 2; do for q in allQ oneQ nineQ r1; do case $q in allQ) s="$Q";; oneQ) s="$O";; nineQ) s="$N";; *) s="$R";; esac; WODD=$w CAL=24 taskset -c $1 $T/search "$s" 1 1 2>/dev/null | grep '^CAL' | awk -v k="$q odd$w" '{print k" "$(NF-3)" "$(NF-1)}'; done; done; done; }
go 1 > $T/1 & go 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$1" "$2" "$3; if(!(k in m)||$4<m[k]) m[k]=$4} END{split("allQ oneQ nineQ r1",Z," "); for(q=1;q<5;q++)for(w=0;w<3;w++){k=Z[q]" odd"w; s="RES "k; for(c=1;c<24;c++)s=s" "m[k" "c]; print s}}'

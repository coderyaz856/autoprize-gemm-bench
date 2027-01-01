#!/bin/bash
# Block layouts with one feature each, in both starting parities: which pipe takes a swap, and what a folded load costs.
T=$(mktemp -d); g++ -O2 -march=native -w probes/search.cpp -o $T/search; cd probes; export EXT=2
cat > $T/specs <<'X'
std 0 #P0a S1u P0b S1v P2a S3u P2b S3v P4a S5u P4b S5v P6a S7u P6b S7v
oneQ 0 #Q0a S1u Q0b S1v P2a S3u P2b S3v P4a S5u P4b S5v P6a S7u P6b S7v
allQ 0 #Q0a S1u Q0b S1v Q2a S3u Q2b S3v Q4a S5u Q4b S5v Q6a S7u Q6b S7v
fold4 4 #P0a S1u P0b S1v P2a S3u P2b S3v P4a S5u P4b S5v P6a S7u P6b S7v
Qfold4 4 #Q0a S1u Q0b S1v Q2a S3u Q2b S3v Q4a S5u Q4b S5v Q6a S7u Q6b S7v
Qfold8 8 #Q0a S1u Q0b S1v Q2a S3u Q2b S3v Q4a S5u Q4b S5v Q6a S7u Q6b S7v
nineP 0 #P0a P0b S1u P2a S1v P2b S3u P4a S3v P4b P5a S6u P5b S6v P7a S8u P7b S8v P9a P9b S10u P11a S10v P11b S12u P13a P13b S12v P14a S15u P14b S15v
X
one(){ for p in 1 2 3; do while read n f s; do for h in 0 1; do FOLD=$f PH=$h CAL=30 taskset -c $1 $T/search "$s" 1 1 2>/dev/null | grep '^CAL' | sed "s/^CAL.* \([0-9]* [0-9]* [0-9.]* [0-9.]*\)$/$n-$h \1/"; done; done < $T/specs; done; }
one 1 > $T/1 & one 3 > $T/3 & wait
cat $T/1 $T/3 | awk '{k=$1" "$2" "$3; if(!(k in m)||$4<m[k]) m[k]=$4} END {for(k in m) print "RES CAL "k" "m[k]" 0"}'

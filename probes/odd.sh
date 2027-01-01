#!/bin/bash
# The new 13 and 15 kernels with different numbers of paired steps against the leader of the General board.
T=$(mktemp -d); P=$PWD/probes; gcc -O2 $P/one.c -o $T/one -ldl; gcc -O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w $(ls lead/entries/0/lead_01_*.c) -o $T/lead.so
for a in "13 5 3" "13 5 4" "13 5 5" "13 5 6" "15 3 3" "15 3 4" "15 3 5" "15 3 6" "15 3 7"; do set -- $a; python3 $P/genodd.py $1 $2 $3 $T/o$1_$3.c > /dev/null; gcc -O2 -march=native -shared -fPIC -w $T/o$1_$3.c -o $T/o$1_$3.so; done; cd $T
for z in $(seq 60); do for n in 13 15; do for f in $(ls o${n}_*.so lead.so | shuf); do echo "$n $f $(taskset -c 1 ./one ./$f $n $n $n)"; done; done; done > log
python3 -c "
import statistics as s
d={}
for l in open('log'):
    n,f,t=l.split(); d.setdefault((n,f),[]).append(float(t))
for k in sorted(d): m=s.median(d[k]); print('RES %s %-12s %.2f ns  %.1f cycles  speed against the leader %.4f'%(k[0],k[1],m,m*3.24,s.median(d[k[0],'lead.so'])/m))"

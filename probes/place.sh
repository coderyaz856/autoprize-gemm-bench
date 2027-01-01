#!/bin/bash
# Small boards: where in its page should the hot code sit? 64 places for each of the three fastest public entries; every timing in a new process; winners are timed again beside the originals.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl; P=$PWD/probes
prep(){ n=$1; shift; mkdir -p $T/$n; for id in "$@"; do f=$(ls lead/entries/$n/lead_*_${id}_*.c); cp $f $T/$n/${id}_orig.c; W=0; [ $n = 128 ] && W="0 1"; for w in $W 0; do for z in $(seq 0 64 4032); do python3 $P/place.py $f $T/$n/${id}_${w}_$z.c $z $w; done; done; done; }
prep 8 38830 29674 35554; prep 16 36539 34156 35764; prep 32 35929 38606 35976; prep 64 38144 34848 38359; prep 128 33931 37777 35344
ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so 2>/dev/null; rm {}"; cd $T
scan(){ c=$1; n=$2; r(){ taskset -c $c ./one ./$1 $n $n $n; }; E=$((SECONDS + ${S1:-100})); z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls $n/*.so | shuf); do echo "$z $f $(r $f)"; done; done > $n.1
python3 - $n <<'Q' > $n.pick
import sys, statistics as st
d = {}
for l in open(sys.argv[1] + '.1'):
    p = l.split()
    if len(p) == 3: d.setdefault(p[1], []).append(float(p[2]))
m = sorted((st.median(v), k) for k, v in d.items()); o = [k for k in d if 'orig' in k]; print(' '.join(dict.fromkeys([k for _, k in m[:10]] + o)))
print('RES', sys.argv[1], 'rounds', max(map(len, d.values())), 'fastest', ' '.join(f"{k.split('/')[1][:-5]}:{v:.4g}" for v, k in m[:12]), '| slowest', ' '.join(f"{k.split('/')[1][:-5]}:{v:.4g}" for v, k in m[-3:]), '| originals', ' '.join(f"{k.split('/')[1][:-5]}:{v:.4g}" for v, k in m if 'orig' in k), file=sys.stderr)
Q
E=$((SECONDS + ${S2:-70})); z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(head -1 $n.pick | tr ' ' '\n' | shuf); do echo "$z $f $(r $f)"; done; done > $n.2
python3 - $n <<'Q'
import sys, math, statistics as st
d = {}
for l in open(sys.argv[1] + '.2'):
    p = l.split()
    if len(p) == 3: d.setdefault(p[1], {})[int(p[0])] = math.log(float(p[2]))
b = min((k for k in d if 'orig' in k), key=lambda k: st.median(d[k].values()))
for k in sorted(d, key=lambda k: st.median(d[k].values())): v = [d[b][z] - d[k][z] for z in d[k] if z in d[b]]; print(f"RES again {sys.argv[1]} {k.split('/')[1][:-5]:18s} {100 * st.median(v):+.3f}% se {125 * st.pstdev(v) / math.sqrt(len(v)):.3f} n {len(v)} {math.exp(st.median(d[k].values())):.5g} ns (against the fastest original)")
Q
}
(for n in 8 32 128; do scan 1 $n; done) > a1 2>&1 & (for n in 16 64; do scan 3 $n; done) > a3 2>&1 & wait; cat a1 a3

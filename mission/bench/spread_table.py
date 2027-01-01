import sys, statistics as st, collections, math
for f in sys.argv[1:]:
    R = collections.defaultdict(list)
    for l in open(f):
        p = l.split()
        if p[:2] == ['RES', 'S']: R[int(p[2])].append([float(x) for x in p[3:]])
        elif p[0] == 'RES' and len(p) > 1 and p[1] in ('THP', 'DEFRAG'): print(f, l.strip()[:90])
    for n, v in sorted(R.items()):
        g = [r[0] for r in v]; m = st.median(g); q = sorted(g); print(f"N={n} runs {len(v)} median {m:.1f} p5 {100*q[len(q)//20]/m-100:+.1f}% p25 {100*q[len(q)//4]/m-100:+.1f}% p75 {100*q[3*len(q)//4]/m-100:+.1f}% p95 {100*q[-len(q)//20]/m-100:+.1f}% | own blocks best/median {st.median(r[1]/r[0] for r in v):.4f} median/worst {st.median(r[0]/r[2] for r in v):.4f}")
        def eta(key):   # share of the variance explained by a grouping
            G = collections.defaultdict(list); [G[key(r)].append(r[0]) for r in v]; mu = st.mean(g); tot = sum((x - mu) ** 2 for x in g); k = len(G); b = sum(len(x) * (st.mean(x) - mu) ** 2 for x in G.values())
            return max(0, (b / tot - (k - 1) / (len(v) - 1)) / (1 - (k - 1) / (len(v) - 1))) if len(v) > k + 5 else float('nan'), {a: (round(100 * st.median(x) / m - 100, 2), len(x)) for a, x in sorted(G.items())}
        for name, key in {'huge pages in A,B,C (MB)': lambda r: int(r[7] // 2048 * 2), 'huge pages in all (MB)': lambda r: int(r[8] // 2048 * 2), 'A mod 32': lambda r: int(r[4]) & 1, 'C line in page /8': lambda r: (int(r[6]) & 63) // 8, 'B-C lines in page /8': lambda r: ((int(r[5]) - int(r[6])) & 63) // 8, 'A-C /8': lambda r: ((int(r[4]) - int(r[6])) & 63) // 8, 'A page colour /8': lambda r: (int(r[4]) >> 6 & 511) // 64, 'time (tenths)': lambda r, ix={id(r): i for i, r in enumerate(v)}: 10 * ix[id(r)] // len(v)}.items():
            e, d = eta(key); print(f"   {name:26s} explains {100*e:4.0f}%  {d if len(d) <= 10 else ''}")

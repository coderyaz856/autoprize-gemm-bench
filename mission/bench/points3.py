import os; W = os.environ.get('WORK', '.')  # folder with the timing output and the fetched boards
import os, sys, glob, json, random, re, statistics as st, math
RUNS = sys.argv[1:]; b = json.load(open(os.environ.get('BOARD', W + '/lead7/board.json'))); random.seed(5); D = {}
for r in RUNS:
    for f in glob.glob(f'{W}/lrm/out_{r}-*.txt'):
        for l in open(f):
            p = l.split()
            if p[:2] == ['RES', 'PAIR'] and len(p) == 8: D.setdefault((p[2], p[3]), {}).setdefault(p[4], []).append(float(p[5]))
pick = {'0': 'ours_0_v3', '8': 'ours_8_v3', '16': 'ours_16_v2', '32': 'ours_32_v2a', '64': 'ours_64_v5', '128': 'ours_128_v3', '256': 'ours_256_v2', '512': 'ours_512_v4', '1024': 'ours_1024_v6', '2048': 'ours_2048_v6'}
pick.update(dict(x.split(':') for x in os.environ.get('PICK', '').split(',') if x))
B = list(pick); H = {}
for u in ['Lexovian', 'SohaibAli9', 'Violet_Turner']:
    a, c = [re.findall(r"<circle[^>]*><title>([^<]*)</title>", open(f'{W}/{d}/{u}.html').read()) for d in ('hist', 'hist2')]
    for t, L, w in ((c[len(a):], None, 1), (c, 50, 0)):
        by = {}
        for s in t: m = re.match(r'N=(\d+):', s); by.setdefault(m[1] if m else '0', []).append(float(re.search(r'([\d.]+)×', s)[1]))
        for n in by: H.setdefault((n, w), []).extend(by[n][-L:] if L else by[n])
gain = {'1024': 1.010, '2048': 1.006, '128': 1.004, '64': 1.0045}; tot = {}
print(f"{'board':>6} {'code':16s} no-luck place (mean, pts) | points with 1, 10, 40, 150 tries")
for n in B:
    d = D[(n, pick[n])]; N = 4000; pl = []
    fill = D.get((n, {'32': 'ours_32_placed', '1024': 'ours_1024_defer'}.get(n, pick[n])), {}); E = {k: (st.mean(v), max(0.07, st.pstdev(v) / math.sqrt(len(v)))) for k, v in d.items() if k.startswith('lead')}
    if len(E) < 12 and n in ('32', '1024'):
        k0 = {'32': 'ours_32_placed', '1024': 'ours_1024_defer'}[n]; sh = st.mean(d[k0])
        for k, v in fill.items():
            if k.startswith('lead') and k not in E: E[k] = (st.mean(v) + sh, 0.1)
    for _ in range(N): pl.append(1 + sum(random.gauss(m, s) < 0 for m, s in E.values()))
    p0 = st.mean(max(0, 11 - x) for x in pl); tot['none'] = tot.get('none', 0) + p0; out = []
    v = H.get((n, 1), []); v = v if len(v) >= 12 else v + H[(n, 0)]; q = sorted(v); s = 0.3 * st.pstdev(q[len(q)//4:]); L = [e['ratio'] for e in b[n]][:10]
    for k in (1, 10, 40, 150):
        T = [max(random.choice(v) * gain.get(n, 1) + random.gauss(0, s) for _ in range(k)) for _ in range(300)]
        x = st.mean(max(0, 10 - sum(y < l for l in L)) for y in T); tot[k] = tot.get(k, 0) + x; out.append(x)
    print(f"{n:>6} {pick[n]:16s} rivals {len(E):2d} place {st.mean(pl):4.1f} pts {p0:4.1f} | " + ' '.join(f'{x:4.1f}' for x in out))
print({k: round(v, 1) for k, v in tot.items()})

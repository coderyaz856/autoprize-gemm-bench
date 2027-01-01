#!/usr/bin/env python3
"""Time every entries/SIZE/*.c against OpenBLAS and each other on this machine.
usage: run_all.py [--sizes 8,16] [--rounds 9] [--arch native] [--out results.json]
Each entry runs in a fresh process, in a new random order every round, so slow drift hits all entries alike.
The printed ratio is GFLOPS over the OpenBLAS median, the same definition as the AutoPrize board."""
import argparse, glob, json, os, random, re, statistics as st, subprocess, sys, tempfile
p = argparse.ArgumentParser()
p.add_argument('--sizes'); p.add_argument('--rounds', type=int, default=9); p.add_argument('--arch', default='native')
p.add_argument('--out', default='results.json'); p.add_argument('--cpu', default='1'); p.add_argument('--match', default=''); a = p.parse_args()
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tmp = tempfile.mkdtemp()
subprocess.check_call(['cc', '-O2', '-mavx2', '-mfma', root + '/harness/judge.c', '-o', tmp + '/judge', '-ldl', '-lm'])
sizes = [int(s) for s in a.sizes.split(',')] if a.sizes else sorted(int(os.path.basename(d)) for d in glob.glob(root + '/entries/*'))
env = dict(os.environ, OPENBLAS_NUM_THREADS='1'); res = {}
def run(lib, n, blocks):
    r = subprocess.run(['taskset', '-c', a.cpu, tmp + '/judge', lib, str(n), str(blocks)], env=env, capture_output=True, text=True)
    m = re.match(r'([\d.]+) GF jitter ([\d.]+)% maxerr (\S+)', r.stdout.strip().split('\n')[-1])
    return (float(m[1]), float(m[3])) if m else (None, r.stdout.strip() or 'crashed with code %d' % r.returncode)
for n in sizes:
    libs = {}
    for f in sorted(glob.glob(f'{root}/entries/{n}/*.c')):
        if not re.search(a.match, os.path.basename(f)): continue
        so = f'{tmp}/{n}_{os.path.basename(f)[:-2]}.so'
        c = subprocess.run(['cc', '-O3', '-march=' + a.arch, '-ffast-math', '-fno-math-errno', '-funroll-loops', '-w', '-shared', '-fPIC', f, '-o', so], capture_output=True, text=True)
        if c.returncode: print(f'{n} {os.path.basename(f)}: does not compile\n{c.stderr[:400]}')
        else: libs[os.path.basename(f)[:-2]] = so
    if not libs: continue
    libs['openblas'] = 'openblas'; g = {k: [] for k in libs}; err = {}; bad = {}; blocks = 7 if n >= 1024 else 15
    for _ in range(a.rounds):
        order = list(libs); random.shuffle(order)
        for k in order:
            if k in bad: continue
            x, e = run(libs[k], n, blocks)
            if x is None: bad[k] = e
            else: g[k].append(x); err[k] = max(err.get(k, 0), e)
    base = st.median(g['openblas']); print(f'\nN={n}   OpenBLAS {base:.2f} GF')
    for k in sorted((k for k in g if g[k] and k != 'openblas'), key=lambda k: -st.median(g[k])):
        v = sorted(g[k]); print(f'  {st.median(v)/base:7.4f}x  {st.median(v):8.3f} GF  [{v[0]:.2f} .. {v[-1]:.2f}]  maxerr {err[k]:.2g}  {k}')
    for k, e in bad.items(): print(f'  FAILED {k}: {e}')
    res[n] = dict(base=base, runs=g, maxerr=err, failed=bad); sys.stdout.flush()
json.dump(res, open(a.out, 'w'))

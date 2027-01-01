# tune.py ENTRY.c N SECONDS [START.json] : changes settings that leave the arithmetic alone (prefetches: distance, level, on or off; gaps before buffers; places of code; unrolling; streamed or plain stores) one to three at a time,
# keeps a change when whole products get faster, and prints the settings found as one line "SET {...}". One core times, the other physical core compiles.
import concurrent.futures as cf, json, math, os, random, re, subprocess, sys, tempfile, time
src, N, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); S = open(src).read(); T = tempfile.mkdtemp(); P = os.path.dirname(os.path.abspath(sys.argv[0])); R = random.Random(time.time_ns() ^ os.getpid())
FL = '-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w'.split()
nc = re.sub(r'/\*.*?\*/', lambda m: re.sub(r'[^\n]', ' ', m.group(0)), S, flags=re.S)
def bal(i):  # end of the bracket that opens at i
    d = 0
    for k in range(i, len(nc)):
        d += (nc[k] == '(') - (nc[k] == ')')
        if not d: return k
sites = []  # (start, end, kind, data)
for m in re.finditer(r'(?<!define )\b_mm_prefetch\(', nc):
    if re.match(r'#\s*define PF\w*\(\w\) *_mm', nc[nc.rfind('\n', 0, m.start()) + 1:]): continue
    e = bal(m.end() - 1); b = S[m.end():e]; q = re.match(r'(.*),\s*(_MM_HINT_\w+|\d)\s*$', b, re.S)
    if q: sites.append((m.start(), e + 1, 'pfc', (q.group(1).strip(), q.group(2))))
for m in re.finditer(r'\bPF(\d)\(', nc):
    if nc[max(0, m.start() - 8):m.start()].endswith('#define '): continue
    e = bal(m.end() - 1); sites.append((m.start(), e + 1, 'pfm', (m.group(1), S[m.end():e])))
for m in re.finditer(r'prefetch(t0|t1|t2|nta|w) (-?\d*)\((%[^)]*)\)', nc): sites.append((m.start(), m.end(), 'asm', m.groups()))
for m in re.finditer(r'\bF\((t0|t1|t2|nta|w),(-?\d*)(\(%%[^)]*\))\)', nc): sites.append((m.start(), m.end(), 'asF', m.groups()))
for m in re.finditer(r'GCC unroll (\d+)', nc): sites.append((m.start(1), m.end(1), 'unr', int(m.group(1))))
for m in re.finditer(r'\.skip (\d+)(?=,)', nc): sites.append((m.start(1), m.end(1), 'skp', int(m.group(1))))
for m in re.finditer(r'\b(VST|_mm256_stream_ps)\(', nc):
    if nc[max(0, m.start() - 8):m.start()].endswith('#define '): continue
    sites.append((m.start(1), m.end(1), 'str', m.group(1)))
for m in re.finditer(r'optimize\("(O\d)"\)', nc): sites.append((m.start(1), m.end(1), 'opt', m.group(1)))
for b in re.finditer(r'(?:struct|union)[^{};]*\{', nc):  # members of the big work areas
    d = 1; k = b.end()
    while d and k < len(nc): d += (nc[k] == '{') - (nc[k] == '}'); k += 1
    if '__m256' in nc[b.end():k] or k - b.end() > 4000 or 'union' in b.group(0): continue
    for m in re.finditer(r'(?<=[;{\n])\s*float \w+\[', nc[b.end():k]): a = b.end() + m.start() + len(m.group(0)) - len(m.group(0).lstrip()); sites.append((a, a, 'gap', None))
sites.sort(key=lambda x: x[0]); sites = [s for i, s in enumerate(sites) if not i or s[0] >= sites[i - 1][1]]
def value(k, old):  # a new value for site k
    kind, d = sites[k][2], sites[k][3]; off = lambda o: R.choice([o + 64 * R.choice([-1, 1]) * (1 << R.randrange(0, 7)), 64 * R.randrange(-8, 33), 0])
    if kind in ('pfc', 'pfm', 'asm', 'asF'):
        o = dict(old) if isinstance(old, dict) else {}; z = R.random()
        if z < .2: return None if o.get('x') else {'x': 1}
        if z < .4: o['h'] = R.choice([0, 1, 2] if kind[0] == 'p' else ['t0', 't1', 'nta', 'w'])
        else: o['o'] = off(o.get('o', 0))
        o.pop('x', 0); return o
    if kind == 'unr': return R.choice([1, 2, 3, 4, 6, 8, 16])
    if kind == 'skp': return R.choice([R.randrange(64) * 64 + d % 64, (d + 64 * R.choice([-2, -1, 1, 2])) % 4096])
    if kind == 'gap': return R.choice([0, R.randrange(1, 64)])
    if kind == 'str': return R.choice([None, 1])
    if kind == 'opt': return R.choice(['O2', 'O3', 'Os', 'O1'])
def text(k, v):
    a, e, kind, d = sites[k]
    if v is None: return S[a:e]
    if kind == 'pfc': h = v.get('h'); return '((void)0)' if v.get('x') else f'_mm_prefetch((const char *)({d[0]}) + ({v.get("o", 0)}), {d[1] if h is None else "_MM_HINT_T%d" % h})'
    if kind == 'pfm': h = v.get('h'); return '((void)0)' if v.get('x') else f'_mm_prefetch((const char *)({d[1]}) + ({v.get("o", 0)}), _MM_HINT_T{d[0] if h is None else h})'
    if kind == 'asm': return '' if v.get('x') else f'prefetch{v.get("h", d[0])} {int(d[1] or 0) + v.get("o", 0)}({d[2]})'
    if kind == 'asF': return '""' if v.get('x') else f'F({v.get("h", d[0])},{int(d[1] or 0) + v.get("o", 0)}{d[2]})'
    if kind == 'str': return {'VST': 'VS', '_mm256_stream_ps': '_mm256_store_ps'}[d]
    if kind == 'gap': return f'char gap_{k}[{64 * v}] __attribute__((aligned(64))); ' if v else ''
    return str(v)
def build(g, name):
    s = S
    for k in sorted(g, key=int, reverse=True): a, e = sites[int(k)][:2]; s = s[:a] + text(int(k), g[k]) + s[e:]
    open(f'{T}/{name}.c', 'w').write(s); ok = subprocess.run(['taskset', '-c', os.environ.get('CC_CPUS', '2,3'), 'gcc', *FL, f'{T}/{name}.c', '-o', f'{T}/{name}.so'], stderr=subprocess.DEVNULL).returncode == 0; os.remove(f'{T}/{name}.c'); return ok
if __name__ == '__main__':
    subprocess.check_call(['gcc', '-O2', '-w', P + '/race.c', '-o', T + '/race', '-ldl', '-lm']); rounds = int(os.environ.get("ROUNDS", {2048: 24, 1024: 60, 512: 80, 256: 100}.get(N, 100))); rc = subprocess.Popen(['taskset', '-c', os.environ.get('CPU', '1'), T + '/race', str(N), str(rounds)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def race(m, a, b): rc.stdin.write(f'{m} {T}/{a}.so {T}/{b}.so\n'); return rc.stdout.readline().split()
    best = {k: v for k, v in (json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}).items()}; assert build({}, 'base'); assert build(best, 'inc0'); inc = 'inc0'; kinds = {}; hot = {}; t0 = time.time(); n = acc = bad = same = 0; print('sites', {k: sum(s[2] == k for s in sites) for k in sorted({s[2] for s in sites})}, flush=True); say = t0
    def propose():
        g = dict(best); ks = [R.randrange(len(sites)) for _ in range(R.choice([1, 1, 1, 2, 3]))]
        if hot and R.random() < .3: ks[0] = R.choice(list(hot))
        if R.random() < .15:  # every prefetch of one group of neighbours together
            i = R.randrange(len(sites)); w = [j for j in range(max(0, i - 8), min(len(sites), i + 9)) if sites[j][2] == sites[i][2] and sites[i][2][0] in 'pa']; v = value(i, best.get(str(i))) if w else None
            if w: ks = []; [g.__setitem__(str(j), v) for j in w]
        for k in ks: g[str(k)] = value(k, g.get(str(k)))
        g = {k: v for k, v in g.items() if v not in (None, {}, 0) or sites[int(k)][2] in ('skp',) and v is not None}; return g
    with cf.ThreadPoolExecutor(2) as ex:
        Q = []; c = 0
        while time.time() - t0 < secs:
            while len(Q) < 4: g = propose(); c += 1; Q.append((g, f'c{c}', dict(best), ex.submit(build, g, f'c{c}')))
            g, name, was, fu = Q.pop(0)
            if not fu.result(): bad += 1; continue
            if was != best: os.remove(f'{T}/{name}.so'); continue
            n += 1; a = race('s', name, inc)
            if a[0] == 'bad': bad += 1
            elif int(a[2]) >= rounds and float(a[0]) > 1.5 * float(a[1]):
                L = [race('f', name, inc) for _ in range(3)]; m = [float(x[0]) for x in L if x[0] != 'bad'] + [float(a[0])]; mean = sum(m[:3]) / 3; se = math.sqrt(sum(float(x[1]) ** 2 for x in L if x[0] != 'bad')) / 3
                if len(m) == 4 and mean > 2 * se and mean > 3e-4 and min(m) > -5e-4:
                    ch = [k for k in set(g) | set(best) if g.get(k) != best.get(k)]; acc += 1; print(f'{time.time() - t0:6.0f} s  +{100 * mean:.3f}% (se {100 * se:.3f})', [(sites[int(k)][2], int(k), g.get(k)) for k in ch], flush=True)
                    for k in ch: hot[int(k)] = 1
                    best = g; inc = name; continue
            os.remove(f'{T}/{name}.so')
            if time.time() - say > 600: say = time.time(); print(f'{say - t0:6.0f} s  tried {n} kept {acc} refused {bad}', flush=True)
    F_ = [race('f', inc, 'base') for _ in range(8)]; m = [float(x[0]) for x in F_ if x[0] != 'bad']; print(f'tried {n} kept {acc} refused {bad}; found against the start: {100 * sum(m) / max(1, len(m)):+.3f}% from', ' '.join(f'{100 * x:+.2f}' for x in m)); print('SET', json.dumps(best)); os._exit(0)

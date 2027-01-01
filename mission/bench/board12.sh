#!/bin/bash
# today's boards: the top 12 of every size from the site's public leaderboard (ids, authors, ratios, GFLOPS, times); no code is downloaded
python3 - <<'P'
import json, time, urllib.request
def get(p):
    for t in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request('https://autoprize.org' + p, headers={'User-Agent': 'gemm-bench/1.0'}), timeout=60))
        except Exception as e: time.sleep(5 * (t + 1))
def walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values(): yield from walk(v)
    elif isinstance(x, list):
        for v in x: yield from walk(v)
for n in (0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
    d = get(f'/api/leaderboard?size={n}'); rows = [x for x in walk(d) if 'id' in x and 'ratio' in x and str(x.get('size')) == str(n)]
    best = {}
    for r in sorted(rows, key=lambda r: -float(r['ratio'])):
        k = r.get('author') or r['id']
        if k not in best: best[k] = r
    for i, r in enumerate(list(best.values())[:12], 1): print('RAW BOARD', n, i, r['id'], r.get('author'), r['ratio'], r.get('gflops'), r.get('created_at'))
P

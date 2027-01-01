#!/usr/bin/env python3
"""Download the best public entries of every AutoPrize board into entries/SIZE/lead_RANK_ID_AUTHOR.c (accepted source is MIT).
usage: fetch_leaders.py [--top 10] [--sizes 0,8,...] [--root DIR]"""
import argparse, json, os, re, time, urllib.request
p = argparse.ArgumentParser(); p.add_argument('--top', type=int, default=10); p.add_argument('--root', default='.')
p.add_argument('--sizes', default='0,8,16,32,64,128,256,512,1024,2048'); a = p.parse_args()
def get(path):
    for t in range(4):
        try:
            r = urllib.request.Request('https://autoprize.org' + path, headers={'User-Agent': 'gemm-bench/1.0'})
            return json.load(urllib.request.urlopen(r, timeout=60))
        except Exception as e:
            print('retry', path, e); time.sleep(5 * (t + 1))
def walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values(): yield from walk(v)
    elif isinstance(x, list):
        for v in x: yield from walk(v)
def board(data, n):
    best = {}
    for d in walk(data):
        if 'id' in d and 'ratio' in d and str(d.get('size')) == str(n):
            k = d.get('author') or d['id']
            if k not in best or d['ratio'] > best[k]['ratio']: best[k] = d
    return sorted(best.values(), key=lambda d: -d['ratio'])
if __name__ == '__main__':
    table = {}; known = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'known.txt')).read().split())
    for n in a.sizes.split(','):
        rows = board(get(f'/api/leaderboard?size={n}'), n)[:a.top]; os.makedirs(f'{a.root}/entries/{n}', exist_ok=True); got = 0
        for r, d in enumerate(rows, 1):
            if str(d['id']) in known: continue
            code = next((x['code'] for x in walk(get(f"/api/submission?id={d['id']}")) if isinstance(x.get('code'), str)), None)
            if code:
                who = re.sub(r'\W+', '-', str(d.get('author')))
                open(f"{a.root}/entries/{n}/lead_{r:02d}_{d['id']}_{who}.c", 'w').write(code); got += 1
            time.sleep(1)
        table[n] = [{k: d.get(k) for k in ('id', 'author', 'name', 'ratio', 'gflops', 'baseline', 'created_at')} for d in rows]
        print(f'size {n}: {got} of {len(rows)} sources', flush=True)
    json.dump(table, open(f'{a.root}/board.json', 'w'), indent=1)

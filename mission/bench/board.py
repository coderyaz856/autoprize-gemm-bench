import os; W = os.environ.get('WORK', '.')  # folder with the timing output and the fetched boards
import glob, json, re, subprocess, sys, statistics as st
RUNS = sys.argv[1:]; b = json.load(open(W + '/lead7/board.json')); D, T, M = {}, {}, set()
pick = {'0': 'ours_0_v3', '8': 'ours_8_v3', '16': 'ours_16_v2', '32': 'ours_32_v2a', '64': 'ours_64_v5', '128': 'ours_128_v3', '256': 'ours_256_v2', '512': 'ours_512_v4', '1024': 'ours_1024_v6', '2048': 'ours_2048_v6'}
for r in RUNS:
    for f in glob.glob(f'{W}/lrm/out_{r}-*.txt'):
        for l in open(f):
            p = l.split()
            if p[:2] == ['RES', 'PAIR'] and len(p) == 8: D.setdefault((p[2], p[3]), {}).setdefault(p[4], []).append(float(p[5])); M.add(f)
            if p[:2] == ['RES', 'TOP'] and len(p) == 9: T.setdefault(p[2], {}).setdefault(p[3], []).append(float(p[5]))
o = subprocess.run([sys.executable, W + '/w/points2.py', *RUNS], capture_output=True, text=True).stdout; P = {l.split()[0]: l for l in o.split('\n') if 'pts' in l and 'rivals' in l}; tot = eval(o.strip().split('\n')[-1])
print(f'''# Our ten files beside today's boards

Boards read on December 29, 2026, 00:20 UTC: six new entries in the top 12s since 19:25, no new first place; four of the six fail our accuracy suite. Our files are the overflow-guarded ones. Speeds: {len(M)} AMD Zen 3 machines, every public top 12 entry and ours, one process per timing in random order. **These are our own measurements. No score here is official, and nothing has been entered.**

| Board | 1st place on the site | 10th | Lexovian | Ours against 1st, typical run | Ours against 1st, best 5% of runs | Ours against Lexovian, typical run | Fastest other public entry, typical run | Points on speed alone |
|---|---|---|---|---|---|---|---|---|''')
for n, k in pick.items():
    d = D[(n, k)]; f = lambda s: next(x for x in d if s in x); L = next((i, e['ratio']) for i, e in enumerate(b[n], 1) if e['author'] == 'Lexovian'); t = {x: st.mean(v) for x, v in T[n].items()}; w = min((x for x in d if x.startswith('lead')), key=lambda x: st.mean(d[x])); m = re.match(r'lead_\d+_(\d+)_(.*)', w)
    print(f"| {'General' if n == '0' else n} | {b[n][0]['ratio']} {b[n][0]['author']} | {b[n][9]['ratio']} | {L[1]} (place {L[0]}) | {st.mean(d[f('lead_01_')]):+.2f}% | {t[k] - t[f('lead_01_')]:+.2f}% | {st.mean(d[f('_Lexovian')]):+.2f}% | #{m[1]} {m[2]}, ours {st.mean(d[w]):+.2f}% | {float(re.search(r'pts +([0-9.]+)', P[n])[1]):.1f} |")
# boards where our typical run is more than 5% behind first place cannot reach a top 10 place by luck: no points there with any number of tries
far = [n for n, k in pick.items() if st.mean(D[(n, k)][next(x for x in D[(n, k)] if 'lead_01_' in x)]) < -5]
for n in far:
    q = [float(x) for x in P[n].split('|')[1].split()]
    for t, v in zip((1, 10, 40, 150), q): tot[t] -= v
if far: print(f"\nOn {', '.join('General' if n == '0' else n for n in far)} our files are more than 5% behind first place because of the overflow checks (docs/overflow.md), so no number of tries brings points there; the figures with noise below count them as 0.")
print(f"\nPoints if the judge had no timing noise: **about {tot['none']:.0f} of 100**. With noise, and if nobody else moves: about {tot[1]:.0f} with one try per board, {tot[10]:.0f} with 10, {tot[40]:.0f} with 40 and {tot[150]:.0f} with 150 (from the public score histories of three leading rivals). Standings on December 29, 00:20 UTC: SohaibAli9 73, Lexovian 69, Violet_Turner 66, CedarloopDataAI 66, coroutinely 56. Without the overflow checks at 8 and General (the files in entries_before/, which give NaN or infinity on the overflow tests, as the public leaders of those boards do), our files would get about 73 on speed alone: 9.0 at 8 and 7.4 on General.")

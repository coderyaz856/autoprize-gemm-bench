# finish.py: final report files and zip from the runs given
import os; W = os.environ.get('WORK', '.')  # folder with the timing output and the fetched boards
import csv, glob, hashlib, json, os, re, subprocess, sys
M = os.environ.get('MISSION', '..'); RUNS = sys.argv[1:]; subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'pool_runs.py'), *RUNS])
o = subprocess.run([sys.executable, W + '/w/board.py', *RUNS], capture_output=True, text=True); assert o.returncode == 0, o.stderr
t = subprocess.run([sys.executable, W + '/w/top.py', *RUNS], capture_output=True, text=True).stdout
open(M + '/docs/leaderboard.md', 'w').write(o.stdout + '''
## How to read this
- Anything within 0.2% is level: machines differ by about that much.
- Percentages are 100 times the natural log of the speed ratio, the same as plain percentages for small values; -38.8% means 1.47 times slower.
- **Best 5% of runs** matters most, because only the best try counts on the site.
- At 8 and on General the files now carry exact overflow checks, which cost 39% and 11% there (docs/overflow.md). Without them (the files of 17:56, in entries_before/), 8 was 2% ahead of first place in typical runs and level in the best runs, and General was level.
- The site's own order inside a top 10 says little about the code: the same file moves by 2 to 6% from try to try there, while on a quiet machine of ours it stays within 1%.
- Places on speed alone are simulated from the measured differences and their spread. The figures with noise assume that our entries see the same luck as the public tries of Lexovian, SohaibAli9 and Violet_Turner.

## Best 2, 5, 10 and 50% of runs, ours = 100 at the middle
```
''' + t + '```\n')
S = json.load(open(W + '/lr/state.json'))['runs']; H = {}
for r in (os.environ.get('REPO', '.') + '/ours', os.environ.get('REPO', '.') + '/ours_old'):
    for f in glob.glob(r + '/**/*.c', recursive=True):
        h = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]; H.setdefault(os.path.basename(f)[:-2], h)
        if '/var/' in f: H['ours_v' + os.path.basename(f)[:-2]] = h
for d in ('lead', 'lead2', 'lead3', 'lead4', 'lead5'):
    for f in glob.glob(f'{W}/{d}/entries/*/*.c'): H.setdefault(re.sub(r'^lead_\d+_', '', os.path.basename(f)[:-2]), hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16])
key = lambda k: re.sub(r'^lead_\d+_', '', k); rows = []
for f in sorted(glob.glob(W + '/lr/out_*.txt')):
    m = re.match(r'out_(\d+)-(\d+)', os.path.basename(f))
    for l in open(f):
        p = l.split()
        if p[:2] == ['RES', 'PAIR'] and len(p) == 8: rows.append([m[1], m[2], S.get(m[1], '?'), p[2], key(p[3]), H.get(key(p[3]), ''), key(p[4]), H.get(key(p[4]), ''), p[5], p[6], p[7]])
with open(M + '/docs/experiments.csv', 'w', newline='') as o:
    w = csv.writer(o); w.writerow('run machine script board entry_a sha256_a entry_b sha256_b a_faster_percent standard_error rounds'.split()); w.writerows(rows)
print(len(rows), 'timings', sum(r[5] == '' or r[7] == '' for r in rows), 'without hash')

# upper quantiles: how fast the best 2, 5, 10, 50% of processes are, against our median, averaged over machines
import os; W = os.environ.get('WORK', '.')  # folder with the timing output and the fetched boards
import glob, sys, statistics as st
D = {}
for r in sys.argv[1:]:
    for f in glob.glob(f'{W}/lrm/out_{r}-*.txt'):
        for l in open(f):
            p = l.split()
            if p[:2] == ['RES', 'TOP'] and len(p) == 9: D.setdefault(p[2], {}).setdefault(p[3], []).append([float(x) for x in p[4:8]])
for n in ['0','8','16','32','64','128','256','512','1024','2048']:
    if n not in D: continue
    M = {k: [st.mean(c) for c in zip(*v)] for k, v in D[n].items()}; o = next(k for k in M if k.startswith('ours')); R = [sorted(M, key=lambda k: -M[k][i]).index(o) + 1 for i in range(4)]
    print(f"{n:>5} ours: " + ' '.join(f'{x:.2f}' for x in M[o]) + f"  rank of 13 at best 2,5,10,50%: {R} | best others at 5%: " + ', '.join(f"{k.replace('lead_','')[:22]} {M[k][1]:.2f}" for k in sorted(M, key=lambda k: -M[k][1])[:3]), len(next(iter(D[n].values()))))

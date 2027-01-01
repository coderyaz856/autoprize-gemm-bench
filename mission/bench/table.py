import os; W = os.environ.get('WORK', '.')  # folder with the timing output and the fetched boards
import glob, sys, statistics as st
P={}
for r in sys.argv[2:]:
    for f in glob.glob(f'{W}/lr/out_{r}-*.txt'):
        for l in open(f):
            p=l.split()
            if p[:2]==['RES','PAIR'] and len(p)==8: P.setdefault((p[2],p[3],p[4]),[]).append((float(p[5]),float(p[6]),int(p[7])))
for n in ['0','8','16','32','64','128','256','512','1024','2048']:
    for (m,o,k),v in sorted(P.items()):
        if m==n and (sys.argv[1]=='all' or sys.argv[1] in o): print(f"{n:>5} {o:18s} vs {k:32s} {st.mean(x[0] for x in v):+.2f}%  [{', '.join(f'{x[0]:+.2f}±{x[1]:.2f}' for x in v)}] n={v[0][2]}")

# merge.py: pool the two sets of machines. 1024 v5/v6 and 2048 v4/v5 differ only in page hints and time within 0.1% of each other side by side (quiet7.sh), so both count for the file we picked
import os; W = os.environ.get('WORK', '.')  # folder with the timing output and the fetched boards
import glob, os, shutil, sys
D = W + '/lrm'; shutil.rmtree(D, ignore_errors=True); os.makedirs(D); c = {}
for r in sys.argv[1:]:
    for f in glob.glob(f'{W}/lr/out_{r}-*.txt'):
        K = [l.replace('ours_1024_v5', 'ours_1024_v6').replace('ours_2048_v5', 'ours_2048_v4') for l in open(f)]
        open(D + '/' + os.path.basename(f), 'w').writelines(K)
        for n in {l.split()[2] for l in K if l.startswith('RES PAIR')}: c[n] = c.get(n, 0) + 1
print('machines per board', dict(sorted(c.items(), key=lambda x: int(x[0]))))

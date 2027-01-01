# pfa.py IN OUT DIST : 1024 entry #35386 with the two A lines of a coming loop turn fetched into L1 at the top of every turn of the tile loop (16 steps)
import sys
s = open(sys.argv[1]).read(); d = int(sys.argv[3]); a = '"2:\\n\\t" G(-512,0,0,8)'; assert s.count(a) == 1
s = s.replace(a, '"2:\\n\\tprefetcht0 %d(%%%%rdx)\\n\\tprefetcht0 %d(%%%%rdx)\\n\\t" G(-512,0,0,8)' % (d, d + 64)); open(sys.argv[2], 'w').write(s)

"""wplace.py IN OUT N X : the General entry's work area for shape N cubed starts X bytes past C's place in the page"""
import re, sys
s = open(sys.argv[1]).read(); n = sys.argv[3]; x = sys.argv[4]
P = {'23': (r'(\\nleal )2560(\(%rdx\),%eax\\nand \$4032,%eax)', 1), '31': (r'(g31_31_31\(GA\)\{float\*w=W\+\(\(\(L\)c\+)3520(&4032)', 1), '45': (r'(d51d45_45_45\(GA\)\{float\*P=\(RW\+\(\(\(L\)c\+)2880(&4032)', 1), '50': (r'(g50_50_50\(GA\)\{float\*P=\(RW\+\(\(\(L\)c\+)960(&4032)', 1)}
s, k = re.subn(P[n][0], lambda m: m.group(1) + x + m.group(2), s); assert k == 1; open(sys.argv[2], 'w').write(s)

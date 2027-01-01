"""place.py IN.c OUT.c OFFSET [WHICH] : puts the hot code OFFSET bytes into its page: after the WHICH-th ".p2align 12" of the entry, or in front of everything when it has none"""
import re, sys
s = open(sys.argv[1]).read(); off = int(sys.argv[3]); w = int(sys.argv[4]) if len(sys.argv) > 4 else 0
nc = re.sub(r'/\*.*?\*/', lambda m: re.sub(r'[^\n]', ' ', m.group(0)), s, flags=re.S); m = [x.end() for x in re.finditer(r'\.p2align 12', nc)]
if m: i = m[min(w, len(m) - 1)]; s = s[:i] + (f';.skip {off},0xcc' if off else '') + s[i:]
else:
    # behind the leading comments, in front of the first code
    i = re.search(r'^(?=#|__asm__|static|typedef|extern)', nc, re.M).start(); s = s[:i] + f'__asm__(".pushsection .text\\n.p2align 12\\n.skip {off},0xcc\\n.popsection\\n");\n' + s[i:]
open(sys.argv[2], 'w').write(s)

"""newclean.py IN.c OUT.c "HEADER": an entry with every comment removed and one short notice in front: our header, then
"SPDX-License-Identifier: MIT", every copyright line found in the original's comments, and a one-line header for any upstream
entry that asks derived kernels to keep one ("must keep"). Code is not touched; string and character literals are skipped."""
import re, sys
s = open(sys.argv[1]).read(); hdr = sys.argv[3]
def comments(s):
    i, n, res = 0, len(s), []
    while i < n:
        c = s[i]
        if c == '"' or c == "'":
            q = c; i += 1
            while i < n and s[i] != q: i += 2 if s[i] == '\\' else 1
            i += 1
        elif s.startswith('/*', i): j = s.index('*/', i + 2) + 2; res.append((i, j)); i = j
        elif s.startswith('//', i): j = s.find('\n', i); j = n if j < 0 else j; res.append((i, j)); i = j
        else: i += 1
    return res
cs = comments(s); cops, keep = [], []
for a, b in cs:
    c = s[a:b]
    for m in re.finditer(r'Copyright \(c\)[^\n]*', c):
        t = re.sub(r'\s*\*/\s*$', '', m.group(0)); t = re.sub(r'\s+', ' ', t).strip().rstrip('.;* ')
        if t not in cops: cops.append(t)
    for m in re.finditer(r'must keep\s+a header naming\s+(?:autoprize\s+)?(?:entry\s+)?(#\d+)\s+by\s+([\w-]+)', re.sub(r'\s*\n\s*\*?\s*', ' ', c)):
        t = f'Derived from autoprize entry {m.group(1)} by {m.group(2)}.'
        if t not in keep: keep.append(t)
o, last = [], 0
for a, b in cs:
    o.append(s[last:a])
    if b < len(s) and s[b] == '\n' and (a == 0 or s[a - 1] == '\n'): b += 1
    last = b
o.append(s[last:]); code = ''.join(o)
code = re.sub(r'[ \t]+(?=\n)', '', code)
note = hdr + '\n/* SPDX-License-Identifier: MIT\n' + ''.join(f' * {x}\n' for x in cops + keep) + ' */\n'
open(sys.argv[2], 'w').write(note + code.lstrip('\n'))
print(sys.argv[2], len(s), '->', len(note + code.lstrip('\n')), 'bytes'); print(note)

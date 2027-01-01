"""clean.py SRC_DIR OUT_DIR: the ten entries without the credit histories. Kept word for word: every comment with a copyright line, the MIT
permission text, an SPDX line, or an upstream condition to keep a header ("must keep"), because the MIT licence requires them. Our own
first comment is replaced by a header without names. Other comments are kept if they name nobody, else dropped (a leading "name: " is cut
first). Code is not touched."""
import re, sys, os, json
src, out = sys.argv[1], sys.argv[2]
NAMES = r"kamenlevi|Sohaib|tcb_dna|tcb|saatvik|viniak|Lexovian|isultanov|coroutinely|Cedarloop|Violet|Turner|apullin|Praveen|praveen|Alerdd|Fieldnote|tugay|zmtrx|CubeJerry|antoine|olivier|sgemm-claude|muatfan|rpinho|zianyan|work_g4_sree|faddat|Ragnar|karnati|Codex|Cinna|Akemi|OpenAI|Davis|champ_|Wave|w0\d\d|Pod |sa-milan|sa-n1024|upstream|Higham|Hutter|by [A-Z][a-z]+|#\d{3,6}|entry #|entries #"
NR = re.compile(NAMES)
KEEP = re.compile(r"Copyright|Permission is hereby granted|SPDX-License-Identifier|must keep")
H = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'headers.json')))
def comments(s):  # (start, end) of every comment, skipping string and character literals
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
for f in sorted(os.listdir(src)):
    if not f.endswith('.c'): continue
    s = open(os.path.join(src, f)).read(); cs = comments(s); o = []; last = 0; dropped = kept = lic = 0
    for k, (a, b) in enumerate(cs):
        c = s[a:b]
        if k == 0: new = H[f]
        elif KEEP.search(c): new = c; lic += 1
        else:
            body = re.sub(r'^(/\*\s*)([A-Za-z0-9_ -]{2,30}):\s', r'\1', c)
            if NR.search(body): new = None; dropped += 1
            else: new = body; kept += 1
        o.append(s[last:a])
        if new is None:  # drop the comment and the line break after it when it stood alone on its line
            if b < len(s) and s[b] == '\n' and (a == 0 or s[a - 1] == '\n'): b += 1
        else: o.append(new)
        last = b
    o.append(s[last:]); t = ''.join(o); open(os.path.join(out, f), 'w').write(t)
    print(f'{f}: {len(s)} -> {len(t)} bytes; licence comments kept {lic}, other comments kept {kept}, dropped {dropped}')

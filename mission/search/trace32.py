# trace.py FILE.s L : the 32 kernel as straight-line code (first tile, L loop bodies, last tile) for llvm-mca
import re, sys
L = open(sys.argv[1]).read().split('\n'); n = int(sys.argv[2])
i0 = next(i for i, l in enumerate(L) if l.strip() == 'challenge_gemm:')
jm = next(i for i in range(i0, len(L)) if re.match(r'\s*jmp\s', L[i]))
jl = next(i for i in range(jm, len(L)) if re.match(r'\s*jne\s+(1b|\.Ltmp2)', L[i]))
je = next(i for i in range(jl, len(L)) if re.match(r'\s*jmp\s+n32_recheck', L[i]))
def clean(seg):
    out = []
    for l in seg:
        s = l.strip()
        if not s or s.endswith(':') or s.startswith(('.', '#')) or re.match(r'(j[a-z]+|cmp[lq]?)\s', s): continue
        out.append(s)
    return out
pro = clean(L[i0 + 7:jm]); body = clean(L[jm + 1:jl]); epi = clean(L[jl + 1:je])
print('\n'.join(pro + body * n + epi))

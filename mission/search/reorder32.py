"""reorder.py BASE.c OUTDIR N MOVES SEED: makes N variants of the 32 kernel's loop body (between .Ltmp2: and its jne), each with MOVES random
moves of one instruction by 1 to 6 places, only across instructions it does not depend on. Results stay bit-identical: every value is
computed by the same instructions from the same inputs. Raw strings (pointer updates, prefetches, labels) are never moved or crossed;
stores and loads through C-side pointers (rcx, rdx, rsp, r8) keep their order among themselves. Prints the moves of each variant."""
import re, sys, random
src = open(sys.argv[1]).read(); out = sys.argv[2]; N = int(sys.argv[3]); MV = int(sys.argv[4]); random.seed(int(sys.argv[5]))
i = src.index('__asm__(\n'); j = src.index(');', i); head, body, tail = src[:i], src[i:j], src[j:]
TOK = re.compile(r'(x_[a-z0-9]+|Bd|La3|La|Ls3|Ls|F|U3|U)\(([^)]*)\)|"(?:[^"\\]|\\.)*"')
toks = [(m.start(), m.end(), m) for m in TOK.finditer(body)]
LOADS = {'x_uax': 'rax', 'x_usi': 'rsi', 'x_bdi': 'rdi', 'x_u9': 'r9', 'x_b8': 'r8', 'x_ucx': 'rcx', 'x_usp': 'rsp', 'Bd': 'rdi', 'La': 'rax', 'La3': 'rax', 'Ls': 'rsi', 'Ls3': 'rsi'}
STORES = {'x_wcx': 'rcx', 'x_wdx': 'rdx', 'x_wsp': 'rsp'}
CSIDE = {'rcx', 'rdx', 'rsp', 'r8'}
def info(m):
    name = m.group(1)
    if name is None: return None  # raw string: barrier
    a = [x.strip() for x in m.group(2).split(',')]
    if name in LOADS: return dict(r={'g' + LOADS[name]}, w={'y' + a[1]}, mem='l' if LOADS[name] in CSIDE else None)
    if name in STORES: return dict(r={'y' + a[0], 'g' + STORES[name]}, w=set(), mem='s')
    if name in ('x_m', 'x_s', 'x_a', 'U', 'U3'): return dict(r={'y' + a[0], 'y' + a[1]}, w={'y' + a[2]}, mem=None)
    if name in ('x_f', 'F'): return dict(r={'y' + a[0], 'y' + a[1], 'y' + a[2]}, w={'y' + a[2]}, mem=None)
    raise SystemExit('unknown ' + name)
I = [info(m) for _, _, m in toks]
txt = [m.group(0) for _, _, m in toks]
def raw(k): return txt[k].startswith('"')
lo = next(k for k in range(len(txt)) if raw(k) and '.Ltmp2:' in txt[k]) + 1
hi = next(k for k in range(lo, len(txt)) if raw(k) and 'jne .Ltmp2' in txt[k])
def indep(x, y):
    if x is None or y is None: return False
    if x['w'] & (y['r'] | y['w']) or y['w'] & x['r']: return False
    if x['mem'] and y['mem'] and 's' in (x['mem'], y['mem']): return False
    return True
def variant():
    order = list(range(lo, hi)); moves = []
    while len(moves) < MV:
        p = random.randrange(len(order)); d = random.choice([-1, 1]) * random.randint(1, 6); q = p + d
        if q < 0 or q >= len(order): continue
        step = 1 if d > 0 else -1; ok = all(indep(I[order[p]], I[order[t]]) for t in range(p + step, q + step, step))
        if not ok: continue
        k = order.pop(p); order.insert(q, k); moves.append((txt[k], d))
    return order, moves
pieces = [body[:toks[0][0]]]
def build(order):
    seq = list(range(0, lo)) + order + list(range(hi, len(txt)))
    b = []
    for n, k in enumerate(seq):
        b.append(txt[k]); nxt = toks[n + 1][0] if n + 1 < len(toks) else len(body)
        b.append(body[toks[n][1]:nxt])  # keep the original separators (newlines) in place
    return head + body[:toks[0][0]] + ''.join(b) + tail
assert build(list(range(lo, hi))) == src
for v in range(N):
    order, moves = variant()
    open(f'{out}/r{v:02d}.c', 'w').write(build(order).replace('/* Akemi, MIT, 2026.', '/* Instruction order of the repeated tile moved by a timed search (coderyaz856, Dec 30, 2026), on Akemi, MIT, 2026.', 1))
    print(f'r{v:02d}', ' '.join(f'{t}{d:+d}' for t, d in moves))
print('loop body', hi - lo, 'instructions', file=sys.stderr)

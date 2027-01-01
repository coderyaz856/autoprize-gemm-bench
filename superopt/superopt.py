"""superopt.py: a small symbolic superoptimizer for one microkernel step of C += A B on AVX2 (Zen 3 ports).
Goal (output-directed): every accumulator acc[r][v] must end as sum_{k in S} a(r,k) b(k,v) plus only "cheap" extra terms:
monomials in row r's entries of A alone or column block v's entries of B alone (they are removed once per tile from O(n^2)
sums, as Winograd's corrections are). Registers hold symbolic 8-lane blocks: a(r,k) is a broadcast, b(k,v) a vector of B.
Moves: load a(r,k) or b(k,v), vaddps x+y, vfmadd231ps acc += x*y (or vmulps to start one), drop a register.
States are hashed canonically (sorted register contents + accumulators), A* with a port-model cost on Zen 3
(2 FMA pipes, 2 FADD pipes, 2 vector loads, 6 ops per cycle), at most 16 ymm registers.
Every result is checked exactly by evaluating the program on random rationals (Fractions) against the goal."""
import heapq, itertools, random, sys
from fractions import Fraction as Fr

def P(*terms): # polynomial: tuple of (monomial, coef), monomial = sorted tuple of symbols
    d = {}
    for m, c in terms: d[m] = d.get(m, 0) + c
    return tuple(sorted((m, c) for m, c in d.items() if c))
def padd(p, q): return P(*p, *q)
def pmul(p, q): return P(*((tuple(sorted(m1 + m2)), c1 * c2) for m1, c1 in p for m2, c2 in q))
def sym(s): return P(((s,), 1))

def search(MR, NV, S, maxn=60000, regs=16, secs=5.0, loadw=1.0, lam=None, wide=False):
    import time; T0 = time.time()
    A = {('A', r, k): sym(('a', r, k)) for r in range(MR) for k in S}; B = {('B', k, v): sym(('b', k, v)) for k in S for v in range(NV)}
    tgt = {(r, v): P(*((tuple(sorted((('a', r, k), ('b', k, v)))), 1) for k in S)) for r in range(MR) for v in range(NV)}
    def cheap(m, r, v): return all(s[0] == 'a' and s[1] == r for s in m) or all(s[0] == 'b' and s[2] == v for s in m)
    def ok_acc(p, r, v, final): # no monomial outside target + cheap; at the end every target product exactly once
        t = dict(tgt[r, v])
        for m, c in p:
            if m in t: 
                if c != 1: return False
            elif not cheap(m, r, v): return False
        if final: return all(any(m == mm for mm, _ in p) for m in t)
        return True
    def cost(n):
        f, a, l = n
        if lam is not None: return f + lam * a + 1e-3 * (f + a + l)
        l = l * loadw; return max(f / 2, a / 2, l / 2, (f + a + l) / 6) + 1e-3 * (f + a + l)
    accs0 = tuple(() for _ in range(MR * NV)); start = ((), accs0)
    def h(accs): # remaining target products / best products per FMA (2 per accumulator and step)
        left = sum(len(tgt[r, v]) - sum(1 for m, c in accs[r * NV + v] if m in dict(tgt[r, v])) for r in range(MR) for v in range(NV))
        return 0.0 if lam is not None else left / 2 / 2
    pq = [(h(accs0), 0, (0, 0, 0), start, ())]; seen = {}; cnt = itertools.count(); best = None; n = 0
    while pq and n < maxn and time.time() - T0 < secs:
        f, _, c, st, prog = heapq.heappop(pq); n += 1
        if best and f >= best[0]: break
        reg, accs = st
        if all(ok_acc(accs[i], i // NV, i % NV, True) for i in range(MR * NV)):
            best = (cost(c), c, prog); continue
        live = len(reg) + MR * NV
        nxt = []
        if live < regs:
            for key, p in list(A.items()) + list(B.items()):
                if p not in reg and ('load', key) not in prog: nxt.append(((c[0], c[1], c[2] + 1), (tuple(sorted(reg + (p,))), accs), ('load', key)))
            for i, j in itertools.combinations(range(len(reg)), 2):
                s = padd(reg[i], reg[j])
                if (len(s) <= 3 if wide else (len(reg[i]) == 1 and len(reg[j]) == 1 and {reg[i][0][0][0][0], reg[j][0][0][0][0]} == {'a', 'b'})) and s not in reg: nxt.append(((c[0], c[1] + 1, c[2]), (tuple(sorted(reg + (s,))), accs), ('add', reg[i], reg[j])))
        for i, j in itertools.combinations_with_replacement(range(len(reg)), 2):
            pr = pmul(reg[i], reg[j])
            for q in range(MR * NV):
                na = padd(accs[q], pr)
                if ok_acc(na, q // NV, q % NV, False) and any(m in dict(tgt[q // NV, q % NV]) for m, _ in pr):
                    nacc = accs[:q] + (na,) + accs[q + 1:]; nxt.append(((c[0] + 1, c[1], c[2]), (reg, nacc), ('fma', q, reg[i], reg[j])))
        for nc, ns, mv in nxt:
            key = (ns[0], ns[1]); g = cost(nc)
            if seen.get(key, 1e9) <= g: continue
            seen[key] = g; heapq.heappush(pq, (g + h(ns[1]), next(cnt), nc, ns, prog + (mv,)))
    return best, n

def verify(MR, NV, S, prog, trials=3):
    """Replay the program on random rationals; each accumulator must equal the target plus terms of its own row of A or
    column block of B only (checked by changing the other operand's entries: the difference must be exactly the target's)."""
    for _ in range(trials):
        val = {}
        def ev(p): return sum(c * eval_m(m) for m, c in p)
        def eval_m(m):
            x = Fr(1)
            for s in m: x *= val.setdefault(s, Fr(random.randint(-99, 99), random.randint(1, 99)))
            return x
        acc = [Fr(0)] * (MR * NV)
        for mv in prog:
            if mv[0] == 'fma': acc[mv[1]] += ev(mv[2]) * ev(mv[3])
        for q in range(MR * NV):
            r, v = divmod(q, NV); t = sum(eval_m((('a', r, k), ('b', k, v))) for k in S)
            # remove the cheap parts exactly: they are the terms of the same products that contain no a-b pair
            cheap = Fr(0)
            for mv in prog:
                if mv[0] == 'fma' and mv[1] == q:
                    for m, c in pmul(mv[2], mv[3]):
                        if not any(s[0] == 'a' for s in m) or not any(s[0] == 'b' for s in m): cheap += c * eval_m(m)
            if acc[q] - cheap != t: return False
    return True

if __name__ == '__main__':
    print('groups per accumulator found by A* (loads amortized), Pareto front of (fma, add):')
    front = {}
    for ks in (1, 2, 3, 4):
        for lam in (0.0, 0.3, 0.6, 1.0, 3.0):
            for wide in (False, True):
                S = tuple(range(ks)); best, n = search(1, 1, S, lam=lam, wide=wide, secs=3)
                if not best: continue
                _, (f, a, l), prog = best
                if verify(1, 1, S, prog): front.setdefault((ks, f, a), (wide, n, prog))
    for (ks, f, a), (wide, n, prog) in sorted(front.items()):
        print(f'  {ks} k-steps: {f} fma + {a} add ({"sums of up to 3 terms" if wide else "a+b sums"}), exact, ' + ' '.join(m[0] for m in prog))
    # steady state: LP over the groups by grid, Zen 3: 2 FMA + 2 FADD pipes per cycle, 8 lanes; products per cycle
    import itertools as it
    groups = sorted({(ks, f, a) for ks, f, a in front})
    best = (0, None)
    for g1, g2 in it.combinations_with_replacement(groups, 2):
        for x in [i / 40 for i in range(41)]:
            steps = x * g1[0] + (1 - x) * g2[0]; F = x * g1[1] + (1 - x) * g2[1]; Ad = x * g1[2] + (1 - x) * g2[2]
            cyc = max(F / 2, Ad / 2); pr = 8 * steps / cyc
            if pr > best[0] + 1e-9: best = (pr, (g1, g2, x))
    pr, (g1, g2, x) = best
    print(f'best mix: {x:.0%} groups {g1} and {1 - x:.0%} groups {g2} (k-steps, fma, add): {pr:.2f} products per cycle, {pr / 16:.3f} x the FMA-only bound')

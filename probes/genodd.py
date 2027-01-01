# genodd.py N FIRST PAIRS [WIDE] : N x N x N product for odd N in 9..15 (two vectors per row, spare lanes in the second one).
# Rows 0..FIRST-1: plain steps that also pack B, zeros in the spare lanes, and form eta = sum b[k]*b[k'] over the pairs. Other rows in groups of 4: PAIRS paired steps (a[k']+b[k])*(a[k]+b[k']), the rest plain.
# In the spare lanes b is 0, so there the paired products add up xi = sum a[k]*a[k'] of the row by themselves: no separate row sums.
import sys
def gen(n, r1, p, name='odd', pairs=None, T=None):
    L = []; e = L.append; tail = n - 8; pairs = pairs or [(2 * j, 2 * j + 1) for j in range(p)]; ks = [k for k in range(n) if all(k not in q for q in pairs)]; partner = {b: a for a, b in pairs}
    assert all(a < b for a, b in pairs) and (n - r1) % 4 == 0
    A = lambda i, k: f'{4 * (n * i + k) - 128}(%rdi)'; B = lambda k, v: f'{4 * (n * k + 8 * v) - 128}(%rsi)'; C = lambda i, v: f'{4 * (n * i + 8 * v) - 128}(%rdx)'; P = lambda k, v: f'{64 * k + 32 * v}(%rsp)'
    ps = [f'sub $-128,%rdi', 'sub $-128,%rsi', 'sub $-128,%rdx', 'mov %rsp,%rax', f'sub ${64 * n + 96},%rsp', 'and $-64,%rsp']; L += ps
    # first rows: acc 0..2*r1-1, b0 b1 10 11, bc 12, eta 13 14, mask 15
    acc = lambda i, v: 2 * i + v; e('vmovups .Lmask%d(%%rip),%%ymm15' % n)
    for k in range(n):
        e(f'vmovups {B(k, 0)},%ymm10'); e(f'vmaskmovps {B(k, 1)},%ymm15,%ymm11'); e(f'vmovaps %ymm10,{P(k, 0)}'); e(f'vmovaps %ymm11,{P(k, 1)}')
        for i in range(r1):
            e(f'vbroadcastss {A(i, k)},%ymm12')
            for v in (0, 1): e(f'vmulps %ymm12,%ymm{10 + v},%ymm{acc(i, v)}' if k == 0 else f'vfmadd231ps %ymm12,%ymm{10 + v},%ymm{acc(i, v)}')
        if k in partner:
            f = partner[k] == pairs[0][0]
            for v in (0, 1): e(f'vmulps {P(partner[k], v)},%ymm{10 + v},%ymm{13 + v}' if f else f'vfmadd231ps {P(partner[k], v)},%ymm{10 + v},%ymm{13 + v}')
    for i in range(r1):
        for v in (0, 1): e(f'vmovups %ymm{acc(i, v)},{C(i, v)}')
    e(f'vmovaps %ymm13,{P(n, 0)}'); e(f'vmovaps %ymm14,{P(n, 1)}')
    # groups of four rows: acc 8..15, b 4..7, work 0..3
    for g in range(r1, n, 4):
        for j, (k1, k2) in enumerate(pairs):
            for v in (0, 1): e(f'vmovaps {P(k1, v)},%ymm{4 + v}'); e(f'vmovaps {P(k2, v)},%ymm{6 + v}')
            for r in range(4):
                e(f'vbroadcastss {A(g + r, k2)},%ymm0'); e(f'vbroadcastss {A(g + r, k1)},%ymm2'); a = 8 + 2 * r
                if j == 0:
                    e(f'vaddps %ymm0,%ymm4,%ymm{a}'); e(f'vaddps %ymm0,%ymm5,%ymm{a + 1}'); e('vaddps %ymm2,%ymm6,%ymm3'); e('vaddps %ymm2,%ymm7,%ymm2')
                    e(f'vfmsub213ps {P(n, 0)},%ymm3,%ymm{a}'); e(f'vfmsub213ps {P(n, 1)},%ymm2,%ymm{a + 1}')
                else:
                    e('vaddps %ymm0,%ymm4,%ymm1'); e('vaddps %ymm0,%ymm5,%ymm0'); e('vaddps %ymm2,%ymm6,%ymm3'); e('vaddps %ymm2,%ymm7,%ymm2')
                    e(f'vfmadd231ps %ymm1,%ymm3,%ymm{a}'); e(f'vfmadd231ps %ymm0,%ymm2,%ymm{a + 1}')
        for k in ks:
            for v in (0, 1): e(f'vmovaps {P(k, v)},%ymm{4 + v}')
            for r in range(4):
                e(f'vbroadcastss {A(g + r, k)},%ymm0'); a = 8 + 2 * r
                for v in (0, 1): e(f'vfmadd231ps %ymm0,%ymm{4 + v},%ymm{a + v}')
        for r in range(4):
            a = 8 + 2 * r; i = g + r; e(f'vperm2f128 $0x11,%ymm{a + 1},%ymm{a + 1},%ymm0'); e('vpermilps $0xff,%ymm0,%ymm0'); e(f'vsubps %ymm0,%ymm{a},%ymm{a}'); e(f'vsubps %ymm0,%ymm{a + 1},%ymm{a + 1}')
            if i == r1: e('vmulps %ymm0,%ymm0,%ymm7')
            elif r == 0: e(f'vmulps %ymm0,%ymm0,%ymm7'); e(f'vaddps {64 * n + 64}(%rsp),%ymm7,%ymm7')
            else: e('vfmadd231ps %ymm0,%ymm0,%ymm7')
            e(f'vmovups %ymm{a},{C(i, 0)}')
            if i < n - 1: e(f'vmovups %ymm{a + 1},{C(i, 1)}')
            elif n == 13: e(f'vmovups %xmm{a + 1},{C(i, 1)}'); e(f'vextractf128 $1,%ymm{a + 1},%xmm1'); e(f'vmovss %xmm1,{4 * (n * i + 12) - 128}(%rdx)')
            else: e(f'vmovups %xmm{a + 1},{C(i, 1)}'); e(f'vextractf128 $1,%ymm{a + 1},%xmm1'); e(f'vmovlps %xmm1,{4 * (n * i + 12) - 128}(%rdx)'); e(f'vextractps $2,%xmm1,{4 * (n * i + 14) - 128}(%rdx)')
        if g + 4 < n: e(f'vmovaps %ymm7,{64 * n + 64}(%rsp)')
    # guard: S = sum of xi^2 over the rows, E = sum of eta^2 of columns j and j+8. Good when no E is above S * 2^28, some E is above S / 2^28 and S is below 2^110: then A and B differ by less than about 2^7 in scale.
    e(f'vmovaps {P(n, 0)},%ymm5'); e(f'vmovaps {P(n, 1)},%ymm6'); e('vmulps %ymm5,%ymm5,%ymm5'); e('vfmadd231ps %ymm6,%ymm6,%ymm5'); e('vpsubd %ymm5,%ymm7,%ymm5'); e(f'vmovaps .Llim{n}(%rip),%ymm4'); e('vpcmpgtd %ymm4,%ymm5,%ymm3'); e(f'vpcmpgtd .Lbig{n}(%rip),%ymm7,%ymm7'); e(f'vmovaps .Lneg{n}(%rip),%ymm4'); e('vpcmpgtd %ymm5,%ymm4,%ymm5'); e('vpor %ymm7,%ymm5,%ymm5'); e('vmovmskps %ymm3,%r8d'); e('vmovmskps %ymm5,%ecx'); e('mov %rax,%rsp'); e('vzeroupper'); e('shl $8,%ecx'); e('add %r8d,%ecx'); e('cmp $255,%ecx'); e(f'jae {name}_slow_'); e('ret')
    sec = f'.section .rodata.odd{n},"a"\n.p2align 5\n.Lmask{n}: ' + '.long ' + ','.join(['-1'] * tail + ['0'] * (8 - tail)) + f'\n.Llim{n}: .long ' + ','.join([str(28 << 23)] * 8) + f'\n.Lbig{n}: .long ' + ','.join([str((127 + 110) << 23)] * 8) + f'\n.Lneg{n}: .long ' + ','.join([str(-(28 << 23))] * 8) + '\n.text\n'
    return L, sec
def cfile(n, L, sec, name='odd'):
    return ('#include <stddef.h>\n' + '__asm__(' + '\n'.join('"' + x.replace('"', '\\"') + '\\n"' for x in sec.rstrip('\n').split('\n')) + f'\n".p2align 6\\n.globl {name}{n}\\n.hidden {name}{n}\\n.type {name}{n},@function\\n{name}{n}:\\n"\n' + '\n'.join('"' + x + '\\n"' for x in L) + ');\n'
      + f'void {name}{n}(const float*,const float*,float*);\n__attribute__((used,noinline,cold)) void {name}_slow_(const float*A,const float*B,float*C){{ A-=32;B-=32;C-=32; for(int i=0;i<{n};i++)for(int j=0;j<{n};j++){{double s=0;for(int k=0;k<{n};k++)s+=(double)A[i*{n}+k]*B[k*{n}+j];C[i*{n}+j]=s;}} extern int slow_calls; slow_calls++; }}\nint slow_calls;\n'
      + f'void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){{ {name}{n}(A,B,C); }}\n')
if __name__ == '__main__':
    n, r1, p = map(int, sys.argv[1:4]); L, sec = gen(n, r1, p); open(sys.argv[4], 'w').write(cfile(n, L, sec)); print(n, 'instructions', len(L))

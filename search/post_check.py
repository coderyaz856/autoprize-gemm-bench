# post_check.py (coderyaz856): n8_post, the 8 entry with a check of its 64 results in place of a check of its 128 inputs.
# The 8 x 8 x 8 kernel only multiplies, fuses multiply-adds, adds and moves lanes. An infinity or NaN made anywhere inside it
# can never turn finite again on its way to C, so if all 64 results are finite no partial sum overflowed, the usual error bound
# holds, and the call is done. If any result is infinite or NaN, the FP64 path recomputes the whole call from A and B, which are
# untouched; it also gives the right infinity when the exact result itself overflows.
# The test adds the 8 result rows (3 still in registers, 5 read back) and checks x - x, which is 0 for every finite x and NaN
# for an infinity or NaN. A finite sum that overflows only sends the call to the FP64 path, never the other way round.
import sys
src = open(sys.argv[1]).read()
old = '    "vmovups %ymm2, 96(%rdx)\\n"\n    "ret\\n"\n'
assert src.count(old) == 1
new = ('    "vmovups %ymm2, 96(%rdx)\\n"\n'
       '    /* result check (coderyaz856): rows 160, 192 and 96 are still in ymm0, ymm1 and ymm2 */\n'
       '    "vaddps %ymm1, %ymm0, %ymm0\\n"\n'
       '    "vaddps 0(%rdx), %ymm2, %ymm2\\n"\n'
       '    "vmovups 32(%rdx), %ymm3\\n"\n'
       '    "vaddps 64(%rdx), %ymm3, %ymm3\\n"\n'
       '    "vmovups 128(%rdx), %ymm4\\n"\n'
       '    "vaddps 224(%rdx), %ymm4, %ymm4\\n"\n'
       '    "vaddps %ymm2, %ymm0, %ymm0\\n"\n'
       '    "vaddps %ymm4, %ymm3, %ymm3\\n"\n'
       '    "vaddps %ymm3, %ymm0, %ymm0\\n"\n'
       '    "vsubps %ymm0, %ymm0, %ymm0\\n"\n'
       '    "vcmpunordps %ymm0, %ymm0, %ymm0\\n"\n'
       '    "vtestps %ymm0, %ymm0\\n"\n'
       '    "jnz plain_gemm\\n"\n'
       '    "ret\\n"\n')
src = src.replace(old, new)
src = src.replace('    /* any other shape: plain sums in FP64, 64 columns at a time */',
                  '    /* any other shape, or a call whose results were not all finite: plain sums in FP64, 64 columns at a time */')
open(sys.argv[2], 'w').write(src)

# general_post (coderyaz856): the same result check for the 7, 13 and 15 cubed General tiles, in place of general_pc's input check.
# Their kernels (kl_gen's 7 path, g13_13_13, g15_15_15) only multiply, fuse multiply-adds, add, broadcast, blend and move lanes,
# so the argument above holds for them too. og_bad<n> adds the n*n results in four sums (the last block overlaps the one before
# it) and returns a nonzero mask if the total is infinite or NaN.
if len(sys.argv) > 4:
    def bad(n):
        t = n * n; offs = list(range(0, t - 7, 8))
        if offs[-1] != t - 8: offs.append(t - 8)
        L = ['.p2align 5', f'og_bad{n}:']
        for r in range(4): L.append(f'vmovups {offs[r]*4}(%rdi), %ymm{r}')
        for j, o in enumerate(offs[4:]): L.append(f'vaddps {o*4}(%rdi), %ymm{j%4}, %ymm{j%4}')
        L += ['vaddps %ymm1, %ymm0, %ymm0', 'vaddps %ymm3, %ymm2, %ymm2', 'vaddps %ymm2, %ymm0, %ymm0', 'vsubps %ymm0, %ymm0, %ymm0',
              'vcmpunordps %ymm0, %ymm0, %ymm0', 'vmovmskps %ymm0, %eax', 'vzeroupper', 'ret']
        return L
    g = open(sys.argv[3]).read()
    def rep(s, a, b): assert s.count(a) == 1, a; return s.replace(a, b)
    g = rep(g, '.globl challenge_gemm', '.globl kl_gen\\n.hidden kl_gen'); g = rep(g, '.type challenge_gemm,', '.type kl_gen,'); g = rep(g, 'challenge_gemm:', 'kl_gen:')
    A = ['.text'] + bad(7) + bad(13) + bad(15)
    g += ('\n/* result check for the 7, 13 and 15 cubed tiles (coderyaz856): see the note in challenge_gemm below */\n__asm__(\n'
          + ''.join(f'    "{l}\\n"\n' for l in A) + ');\n'
          '''unsigned og_bad7(const float *), og_bad13(const float *), og_bad15(const float *);
void kl_gen(const float*, const float*, float*, int, int, int);
/* The 7, 13 and 15 cubed tiles have no range test of their own (the other shapes test their pair sums in gk_). Their kernels
   only multiply, add and move lanes, so an overflow anywhere inside them always leaves an infinity or NaN in C: the result
   check catches every such call and the FP64 path redoes it, giving the right infinity where the exact result overflows.
   A function of its own, so that every other shape goes straight on to kl_gen with nothing saved on the stack. */
__attribute__((noinline)) static void og_small(const float *A, const float *B, float *C, int M)
{
    kl_gen(A, B, C, M, M, M);
    if (__builtin_expect((M == 7 ? og_bad7(C) : M == 13 ? og_bad13(C) : og_bad15(C)) != 0, 0)) fl(A, B, C, M, M, M);
}
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    if (__builtin_expect(M == N && N == K && (M == 7 || M == 13 || M == 15), 0)) { og_small(A, B, C, M); return; }
    kl_gen(A, B, C, M, N, K);
}
''')
    open(sys.argv[4], 'w').write(g)

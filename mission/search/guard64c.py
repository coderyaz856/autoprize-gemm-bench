# guard64.py IN OUT : entry #38144 (N = 64) with the A/B scale check of #30594 over all 64 row sums and 64 column sums, in place of the check on 8 numbers of the first and last rows
import re, sys
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:70], s.count(a)); s = s.replace(a, b)
a = s.index('.macro SETUP_qf'); b = s.index('.endm', a); q = s[a:b]; n0 = q.count('\n')
L = [l for l in q.split('\n')]
drop = re.compile(r'^\s*"(vpcmpeqd %ymm5,%ymm5,%ymm5|vpsrld \$1,%ymm5,%ymm5|vpand [^"]*%ymm5,%ymm[0-3]|vpmaxud [^"]*|vpunpck[lh]dq %ymm1,%ymm0,%ymm[23]|vextracti128 \$1,%ymm2,%xmm3|vpshufd \$78,%xmm2,%xmm3|vmovd %xmm2,%eax|vpextrd \$1,%xmm2,%r11d|sub %r11d,%eax|add \$0x01800000,%eax|cmp \$0x03000000,%eax|ja \.Lwide|sub \$0x20000000,%r11d|cmp \$0x3f000000,%r11d)\\n"$')
K = [l for l in L if not drop.match(l)]; assert len(L) - len(K) == 24, len(L) - len(K); s = s[:a] + '\n'.join(K) + s[b:]
chk = r'''  /* A/B scale check over all 64 row sums of A (rows of a_2k * a_2k+1 products) and all 64 column sums of B, as in #30594 by Praveen, after the panels: the paired products are accurate only if A and B are of similar size.
   * The pointers for the plain route wait in the free tail of the workspace. */
  ".macro CHECK_qf o\n"
  "vpcmpeqd %ymm15, %ymm15, %ymm15\n"
  "vpsrld $1, %ymm15, %ymm15\n"
  "vpand 256+\\o(%r8), %ymm15, %ymm8\n"
  "vpand \\o(%r8), %ymm15, %ymm9\n"
  ".irp z,32,64,96,128,160,192,224\n"
  "vpand 256+\\o+\\z(%r8), %ymm15, %ymm10\n"
  "vpand \\o+\\z(%r8), %ymm15, %ymm11\n"
  "vpmaxud %ymm10, %ymm8, %ymm8\n"
  "vpmaxud %ymm11, %ymm9, %ymm9\n"
  ".endr\n"
  "vpunpckldq %ymm9, %ymm8, %ymm10\n"
  "vpunpckhdq %ymm9, %ymm8, %ymm11\n"
  "vpmaxud %ymm11, %ymm10, %ymm10\n"
  "vextracti128 $1, %ymm10, %xmm11\n"
  "vpmaxud %xmm11, %xmm10, %xmm10\n"
  "vpshufd $0x4e, %xmm10, %xmm11\n"
  "vpmaxud %xmm11, %xmm10, %xmm10\n"
  "vmovd %xmm10, %eax\n"
  "vpextrd $1, %xmm10, %r11d\n"
  "subl %r11d, %eax\n"
  "addl $0x03000000, %eax\n"
  "cmpl $0x06000000, %eax\n"
  "ja .Llate\n"
  "subl $0x12800000, %r11d\n"
  "cmpl $0x5a000000, %r11d\n"
  "jae .Llate\n"
  ".endm\n"
'''
i = s.index('  ".pushsection .bss.wsdraw'); s = s[:i] + chk + s[i:]
KEEP = '"movq %%rdi, WS_qf+36832(%%rip)\\n"\n"movq %%rsi, WS_qf+36840(%%rip)\\n"\n"movq %%rdx, WS_qf+36848(%%rip)\\n"\n"%s"\n"movq %%r11, WS_qf+36856(%%rip)\\n"\n'
sub('  "leaq -17408(%rdi), %rdi\\n"\n  "leaq 512(%rcx), %rsi\\n"\n', '  "leaq -17408(%rdi), %rdi\\n"\n  "leaq 512(%rcx), %rsi\\n"\n' + KEEP % 'movq %r8, %r11\\n', 2)
sub('"leaq -17408(%rdi), %rdi\\n"\n"leaq 672(%rcx), %rsi\\n"\n', '"leaq -17408(%rdi), %rdi\\n"\n"leaq 512(%rcx), %rsi\\n"\n' + KEEP % 'leaq -128(%r8), %r11\\n' + '"addq $160, %rsi\\n"\n')
sub('  "9:\\n"\n"vzeroupper\\n"\n"ret\\n"\n', '  "9:\\n"\n"jmp .Lpost\\n"\n')
i = s.index('__asm__(\n  ".macro SETUP_qf'); i0 = s.index('  /* A/B scale check over all'); i1 = s.index('".endm\\n"\n', i0) + len('".endm\\n"\n'); c = s[i0:i1]; s = s[:i0] + s[i1:]
k = s.index('  ".macro PANEL_qf'); s = s[:k] + c + s[k:]
sub('".Lwide:\\n"\n', '".Lpost:\\n"\n"movq WS_qf+36856(%rip), %r8\\n"\n"CHECK_qf 0\\n"\n"vzeroupper\\n"\n"ret\\n"\n".Llate:\\n"\n"sfence\\n"\n"movq WS_qf+36832(%rip), %rdi\\n"\n"movq WS_qf+36840(%rip), %rsi\\n"\n"movq WS_qf+36848(%rip), %rdx\\n"\n')
open(sys.argv[2], 'w').write('/* AutoPrize N = 64 by coderyaz856 (MIT). This is entry #38144 by coroutinely with one change: the A/B scale check covers every row of A and every column of B (test from Praveen #30594), not 8 numbers of the first and last rows.\n * Products of very different size therefore always take the plain route. For all other inputs the arithmetic is unchanged and the results are bit-identical. Its notes and credits follow. */\n' + s)

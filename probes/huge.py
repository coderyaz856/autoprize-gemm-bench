# huge.py IN.c OUT.c N : adds saatvik-viniak's one-time huge page hint for the caller's A, B and C (#34635, in the form of #38717, both MIT) to an entry that only hints its own workspace
import re, sys
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); s = open(src).read(); assert 'huge_abc' not in s
F = '''#if defined(__linux__) && defined(MADV_HUGEPAGE)
/* saatvik-viniak (#34635, #38717, MIT): once per process, ask for huge pages on each 2 MB block that touches the caller's buffers (hints only, contents unchanged; the kernel refuses blocks that are not wholly mapped). */
static void huge_blk(uintptr_t lo, uintptr_t hi) { for (lo &= ~0x1fffffUL, hi = (hi + 0x1fffffUL) & ~0x1fffffUL; lo < hi; lo += 0x200000UL) { madvise((void *)lo, 0x200000UL, MADV_HUGEPAGE); madvise((void *)lo, 0x200000UL, 25 /* MADV_COLLAPSE */); } }
static __attribute__((noinline, cold)) void huge_abc(const void *A, const void *B, const void *C) {
const uintptr_t a = (uintptr_t)A, b = (uintptr_t)B, c = (uintptr_t)C, sz = %dUL; uintptr_t lo = a < b ? a : b, hi = a > b ? a : b; lo = lo < c ? lo : c; hi = (hi > c ? hi : c) + sz;
if (hi - lo <= 3 * sz + 65536) huge_blk(lo, hi); else { huge_blk(a, a + sz); huge_blk(b, b + sz); huge_blk(c, c + sz); } }
#endif
''' % (4 * n * n)
if n == 1024: i = s.index('static __attribute__((noinline, noclone)) int kl_outer('); s = s[:i] + F + s[i:]; a = ' madvise(&AR, sizeof AR, 25);\n'; assert s.count(a) == 1; s = s.replace(a, a + ' huge_abc(A, B, C);\n')
elif n == 256: m = re.search(r' *madvise\(&SCR256, sizeof\(SCR256\), 25\);\n', s); f = [x for x in re.finditer(r'^[^\n]*void challenge_gemm\(', s[:m.start()], re.M)][-1].start(); s = s[:m.end()] + ' huge_abc(A, B, C);\n' + s[m.end():]; s = s[:f] + F + s[f:]
open(out, 'w').write(s)

# robust256.py IN OUT LIMIT [probe]: our N = 256 entry (base #34749) with a check of all row and column sums of its seven paired products, like robust512.py
import sys
s = open(sys.argv[1]).read(); LIM = sys.argv[3]; probe = len(sys.argv) > 4
def sub(a, b, n=1):
    global s; assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
sub('Xl_ Xd_((always_inline))void v_add(float*d', ('float g_ratio;\n' if probe else '') + '''/* Large-sum check. The paired products (a+b)(c+d) are taken apart with the row sums of a_2k a_2k+1 and the column sums of b_2k b_2k+1, and their rounding error grows
 * with these sums. Entries that lean one way make the sums much larger than random signs do, and the result would miss the accuracy limit. KM keeps the largest magnitude of
 * all sums of the seven products (KX[0] rows, KX[1] columns); challenge_gemm then sends such inputs to the FP64 fallback. The idea guards kamenlevi's 1024 entry (#31375). */
static __m256i KX[2];
Xl_ Xd_((always_inline))void KM(int w,Qf_ x,int n){const __m256i m=_mm256_set1_epi32(0x7fffffff);__m256i t=KX[w];_Pragma("GCC unroll 4")for(int i=0;i<n;i +=8)t=_mm256_max_epu32(t,_mm256_and_si256(m,_mm256_load_si256((const __m256i*)(x + i))));KX[w]=t;}
static Xd_((noinline,cold))int big_sums(float ab){float u[16],a=0,b=0;_mm256_storeu_ps(u,_mm256_castsi256_ps(KX[0]));_mm256_storeu_ps(u + 8,_mm256_castsi256_ps(KX[1]));
for(int i=0;i<8;++i){a=u[i]>a?u[i]:a;b=u[8 + i]>b?u[8 + i]:b;}''' + (' g_ratio=(a + b)/ab;return 0;}\n' if probe else 'return !(a + b<=' + LIM + '.f*ab);}\n') + 'Xl_ Xd_((always_inline))void v_add(float*d')
sub('int w=((uintptr_t)C & 63)==32,nt=w||((uintptr_t)C & 63)==0;\n', 'int w=((uintptr_t)C & 63)==32,nt=w||((uintptr_t)C & 63)==0;\nKX[0]=KX[1]=_mm256_setzero_si256();\n')
sub('v_fix(t21 + CP(j/32),SCR256.s.n7[j/32],x7);\n', 'v_fix(t21 + CP(j/32),SCR256.s.n7[j/32],x7);\nKM(1,SCR256.s.n1[j/32],32);KM(1,SCR256.s.n5[j/32],32);KM(1,SCR256.s.n7[j/32],32);\n')
sub('prep_ap2(A + h + H,A);\n', 'prep_ap2(A + h + H,A);\nKM(0,xi,H);KM(0,x1,H);KM(0,x5,H);KM(0,x7,H);\n')
sub('#define SEED6 v_add(', '#define SEED6 KM(1,n,32);v_add(')
sub('pack_s4_a12(A + H);\n', 'pack_s4_a12(A + H);\nKM(0,xi,H);KM(0,x12,H);\n')
sub('v_sub(ne_buf,SCR256.s.n7[j/32],32);', 'KM(1,ne_buf,32);v_sub(ne_buf,SCR256.s.n7[j/32],32);')
sub('prep_a_copy(A + h + H);\n', 'prep_a_copy(A + h + H);\nKM(0,xi,H);\n')
sub('v_add(ne_buf,SCR256.s.n1[j/32],32);', 'KM(1,ne_buf,32);v_add(ne_buf,SCR256.s.n1[j/32],32);')
sub('prep_t4(Bp,y,n);\n', 'prep_t4(Bp,y,n);\nKM(1,n,32);\n')
sub('wino256(A,B,C);\n_mm_sfence();\nreturn;\n', 'wino256(A,B,C);\n_mm_sfence();\nif(__builtin_expect(big_sums(_mm_cvtss_f32(t)*_mm_cvtss_f32(_mm_shuffle_ps(t,t,1))),0))g4_fallback(A,B,C,M,N,K);\nreturn;\n')
open(sys.argv[2], 'w').write(s)

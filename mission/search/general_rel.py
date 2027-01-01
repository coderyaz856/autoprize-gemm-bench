# general_rel.py IN OUT LIMIT: adds a relative size check to the General entry's guard for the shapes with K >= 100
import sys
s = open(sys.argv[1]).read(); L = sys.argv[3]
def r(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
r('#define GD(x,h,M,N,K) if(__builtin_expect(!gk_(x,h),0))', '#define GD(x,h,M,N,K) if(__builtin_expect(!gk_(x,h,a,b,K),0))')
r('AI int gk_(__m256i x,__m256i e){', '''/* lower bound of the largest |entry|: the first 32 entries */
AI float tp_(Qf_ p){__m256i s=_mm256_set1_epi32(0x7fffffff),m=GZ;for(int i=0;i<32;i+=8)m=_mm256_max_epi32(m,_mm256_and_si256(s,_mm256_loadu_si256((const __m256i*)(p+i))));
__m128i v=_mm_max_epi32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));v=_mm_max_epi32(v,_mm_shuffle_epi32(v,78));v=_mm_max_epi32(v,_mm_shuffle_epi32(v,177));return _mm_cvtss_f32(_mm_castsi128_ps(v));}
/* the pair sums must be in range and near each other; with 50 or more pairs per sum they must also be at most ''' + L + ''' max|A| max|B|: inputs that lean one way have
   larger sums, and rounding then costs more than the accuracy limit allows. Random inputs of mean zero stay below 20. */
AI int gk_(__m256i x,__m256i e,Qf_ a,Qf_ b,int K){''')
r('return X-E+0x03000000u<=0x06000000u&&X-PSMIN<PSMAX-PSMIN;}', 'return X-E+0x03000000u<=0x06000000u&&X-PSMIN<PSMAX-PSMIN&&(K<100||_mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128((X>E?X:E)+PSBIAS)))<=' + L + '.f*tp_(a)*tp_(b));}')
open(sys.argv[2], 'w').write(s)

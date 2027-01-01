# robust2048.py IN OUT LIMIT_MEAN [probe]: the N = 2048 entry (base #33939) with a second guard: the mean size of all row sums and of all column sums
import sys
s = open(sys.argv[1]).read(); L = sys.argv[3]; probe = len(sys.argv) > 4
def r(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
r('AI void KM(int w,CF*x,int n){__m256i m=KX[w];for(int k=0;k<n;k+=8)m=MAX_(m,ABS_(VL(x+k)));KX[w]=m;}', '''/* KX: largest size of the row sums (0) and column sums (1) of the 2401 paired products; KS: their total size, KN: how many. Entries that lean one way make the typical sum large
   even where the largest one stays in the range of random inputs, and the accuracy limit is then missed. */
static V KS[2];static long KN[2];''' + ('float g_ratio[4];' if probe else '') + '''
AI void KM(int w,CF*x,int n){__m256i m=KX[w];V q=KS[w];for(int k=0;k<n;k+=8){const __m256i v=ABS_(VL(x+k));m=MAX_(m,v);q=VA(q,_mm256_castsi256_ps(v));}KX[w]=m;KS[w]=q;KN[w]+=n;}''')
r('static NI int g_after(CF*A,CF*B){', '''/* both kinds of sums must stay small: the largest pair at most 1500, the mean of either side at most ''' + L + ''' (in units of max|A| max|B|; random inputs: about 980 and 12) */
static int g_ok(float s){for(int w=0;w<2;++w){float u[8],t=0;_mm256_storeu_ps(u,KS[w]);for(int i=0;i<8;++i)t+=u[i];''' + ('g_ratio[1+w]=10*t/KN[w]/g_m;' if probe else 'if(!(t<=' + L + '.f*KN[w]*g_m))return 0;') + '}' + ('g_ratio[0]=s/g_m;return 1;}' if probe else 'return s<=1500*g_m;}') + '''
static NI int g_after(CF*A,CF*B){''')
r('if(s<=1500*g_m)return 1;if(g_x)return 0;g_scan(A,B);g_even(A,B);return s<=1500*g_m;}', 'if(g_ok(s))return 1;if(g_x)return 0;g_scan(A,B);g_even(A,B);return g_ok(s);}')
r('KX[0]=KX[1]=_mm256_setzero_si256();', 'KX[0]=KX[1]=_mm256_setzero_si256();KS[0]=KS[1]=Qd_;KN[0]=KN[1]=0;')
open(sys.argv[2], 'w').write(s)

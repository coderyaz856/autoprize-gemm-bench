# robust1024.py IN OUT LIMIT_MAX LIMIT_MEAN: our N = 1024 entry with a second guard for the stored corrections (their mean square) and a tighter limit on the largest sums
import sys
s = open(sys.argv[1]).read(); LM, LQ = sys.argv[3], sys.argv[4]
def r(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
r('static NI int g_after(CF*A,CF*B){', '''/* Products are stored without their corrections here, so rounding also grows with the corrections that wait in the records. Random signs keep these small; entries that lean one way
 * make all of them large at once. KS adds up the sizes of all records that c_end writes, row part (0) and column part (1).
 * Their mean is about 108 max|A| max|B| for random inputs and at least 215 where the accuracy limit was missed. g_ok tests it and the largest sum s. */
static V KS[2];
static int g_ok(float s){for(int w=0;w<2;++w){float u[8],t=0;_mm256_storeu_ps(u,KS[w]);for(int i=0;i<8;++i)t +=u[i];if(!(t<=''' + LQ + '''.f*(49*16*8*4)*g_m))return 0;}return s<=''' + LM + '''*g_m;}
static NI int g_after(CF*A,CF*B){''')
r('if(s<=1400*g_m)return 1;if(g_x)return 0;g_scan(A,B);g_even(A,B);return s<=1400*g_m;}', 'if(g_ok(s))return 1;if(g_x)return 0;g_scan(A,B);g_even(A,B);return g_ok(s);}')
r('V keep=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,-1,-1,-1,-1,-1));\nfor(int i=0;i<16;++i){const int k=8*i,p=i>>2', 'V keep=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,-1,-1,-1,-1,-1)),qs[2]={KS[0],KS[1]};\nfor(int i=0;i<16;++i){const int k=8*i,p=i>>2')
r("VS((l=='5'?dv:cv)+ 8*m,s);}}\nKX[0]=mx;", "VS((l=='5'?dv:cv)+ 8*m,s);if(m<8)qs[m>>2]=VA(qs[m>>2],_mm256_castsi256_ps(ABS_(s)));}}\nKS[0]=qs[0];KS[1]=qs[1];KX[0]=mx;")
r('KX[0]=KX[1]=_mm256_setzero_si256();\nleaves_a(', 'KX[0]=KX[1]=_mm256_setzero_si256();KS[0]=KS[1]=Qd_;\nleaves_a(')
open(sys.argv[2], 'w').write(s)

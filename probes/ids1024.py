# ids1024.py IN OUT: N = 1024 entry, the correction record of a buffer is found by its place instead of a search, and a buffer without a record is noticed instead of getting the last record
import sys
s = open(sys.argv[1]).read()
def r(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
r('static COR CO[NC + 1]BUF;static Qf_ CK[NC];', '''/* CO[i] belongs to the buffer that starts at CK[i]. No two buffers start less than PBUF floats apart, so (start - workspace)/PBUF is different for each: ID holds i at that place.
 * co() compares the start again; a pointer that is no buffer sets c_bad, and g_after then drops the whole result for the FP64 path. */
static COR CO[NC + 1]BUF;static Qf_ CK[NC];static unsigned char ID[NQ];''')
r('AI COR*co(Qf_ p){int i=0;while(i<NC - 1 && CK[i]!=p)++i;return CO + i;}', 'AI COR*co(Qf_ p){const size_t q=(size_t)(p - AR.s.b)/PBUF;const int i=q<NQ?ID[q]:0;if(__builtin_expect(CK[i]!=p,0))c_bad=1;return CO + i;}\nAI void c_id(int i,Qf_ p){CK[i]=p;ID[(size_t)(p - AR.s.b)/PBUF]=i;}')
r('enum{NC=18};', 'enum{NC=18,NQ=sizeof AR/(4*PBUF) + 1};')
r('for(int k=0;k<NW;++k)CK[k]=at(k);for(int k=0;k<4;++k){CK[NW + k]=X + k*PBUF;CK[NW + 4 + k]=U2 + k*PBUF;CK[NW + 8 + k]=at(11)+ k*PBUF;}', 'c_bad=0;for(int k=0;k<NW;++k)c_id(k,at(k));for(int k=0;k<4;++k){c_id(NW + k,X + k*PBUF);c_id(NW + 4 + k,U2 + k*PBUF);c_id(NW + 8 + k,at(11)+ k*PBUF);}')
r('static NI int g_after(CF*A,CF*B){', 'static int c_bad;\nstatic NI int g_after(CF*A,CF*B){if(c_bad)return 0;')
open(sys.argv[2], 'w').write(s)

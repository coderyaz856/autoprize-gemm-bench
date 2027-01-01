# mem2048.py IN OUT: the two 16 MB copies that only badly scaled inputs need are allocated in that path and freed again, instead of being reserved for good
import sys
s = open(sys.argv[1]).read()
def r(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
r('static float X[N*N]BUF,Y[N*N]BUF,f[N]', 'static float f[N]')
r('float q=0;int k=1;\n', 'float q=0;int k=1;float*const X=aligned_alloc(4096,2*sizeof(float)*N*N),*const Y=X+(size_t)N*N; /* 32 MB, only for badly scaled inputs */\nif(!X){kl_plain(A,B,C,N,N,N);return;}\n')
r('c[j]=(c[j]+s*y[j]+z*v[j])*(e*g[j]);}return;}}\nkl_plain(A,B,C,N,N,N);', 'c[j]=(c[j]+s*y[j]+z*v[j])*(e*g[j]);}free(X);return;}}\nfree(X);kl_plain(A,B,C,N,N,N);')
if '<stdlib.h>' not in s: r('#include <string.h>', '#include <stdlib.h>\n#include <string.h>')
open(sys.argv[2], 'w').write(s)

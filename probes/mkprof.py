# mkprof.py in.c out.c : add per-phase cycle counters around the outer driver of a 1024 entry
import re,sys
s=open(sys.argv[1]).read()
s=s.replace('static int hp_init;','''static int hp_init;
#include <stdio.h>
#include <x86intrin.h>
static unsigned long long TT[16]; static unsigned long NC;
#define TM(k,x) do{unsigned long long q_=__rdtsc(); x; q_=__rdtsc()-q_; TT[k]+=q_;}while(0)
__attribute__((destructor)) static void dump(void){ const char*n[]={"sums_a","sums_b","opa_raw","opb_raw","opa_in","opb_in","leaves","cmb_keep","cmb_u3","cmb_a","total"}; if(NC){ for(int i=0;i<11;i++) fprintf(stderr,"%s %.3f  ",n[i],TT[i]/1e6/NC); fprintf(stderr,"\\n");} }
''',1)
i=s.index('FN = 0; for (int k = NB - 1'); j=s.index('return 1;',i); b=s[i:j]
b=b.replace('const uint32_t big_a = sums_a_raw(A, S);','uint32_t big_a; TM(0,big_a = sums_a_raw(A, S));').replace('const uint32_t big_b = sums_b_raw(B, T);','uint32_t big_b; TM(1,big_b = sums_b_raw(B, T));')
for k,f in ((2,'opa_raw'),(3,'opb_raw'),(4,'opa_in'),(5,'opb_in'),(6,'leaves'),(7,'cmb_keep'),(8,'cmb_u3'),(9,r'cmb_a\d')): b=re.sub(r'\b(%s\([^;]*\));'%f,r'TM(%d,\1);'%k,b)
s=s[:i]+'unsigned long long q0=__rdtsc(); NC++; '+b+'TT[10]+=__rdtsc()-q0; '+s[j:]
open(sys.argv[2],'w').write(s)

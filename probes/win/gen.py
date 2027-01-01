# window tests: two independent cache-missing pointer chases with N filler ops after each; time doubles once N no longer fits in the window
F={'int':'mov %%ecx,%%r8d','add':'vaddps %%ymm1,%%ymm2,%%ymm{r}','fma':'vfmadd231ps %%ymm1,%%ymm2,%%ymm{r}','load':'vmovaps (%[b]),%%ymm{r}','bcast':'vbroadcastss (%[b]),%%ymm{r}','addmem':'vaddps (%[b]),%%ymm2,%%ymm{r}','xadd':'vaddps %%xmm1,%%xmm2,%%xmm{r}',
'waitfma':'vfmadd231ps %%ymm15,%%ymm15,%%ymm{r}','mix':None,'mixadd':None,'addstall':'vaddps %%ymm15,%%ymm2,%%ymm{r}'}
R=list(range(3,13))
print('#include <stdio.h>\n#include <stdlib.h>\n#include <x86intrin.h>\nstatic float b[64] __attribute__((aligned(64)));\n#define N 4000')
names=[]
for f in F:
    for n in list(range(20,260,8)):
        ls=[]
        for h,(p) in enumerate(['%[p]','%[q]']):
            ls.append(f'mov ({p}),{p}'); 
            if f in('waitfma','addstall'): ls.append(f'vmovq {p},%%xmm15')
            for i in range(n):
                g=f
                if f=='mix': g=['load','add','fma','load','fma','add'][i%6]
                if f=='mixadd': g=['load','addmem','fma','int'][i%4]
                if f in('waitfma',) : pass
                ls.append(F[g].format(r=R[i%10]))
        body='\\n'.join(ls); nm=f'{f}_{n}'; names.append((f,n,nm))
        print(f'__attribute__((noinline,aligned(64))) static void t_{nm}(void**p,void**q,long k){{__asm__ volatile("vxorps %%ymm1,%%ymm1,%%ymm1\\nvxorps %%ymm2,%%ymm2,%%ymm2\\n.p2align 6\\n1:\\n{body}\\ndec %[k]\\njnz 1b\\nvzeroupper":[p]"+r"(p),[q]"+r"(q),[k]"+r"(k):[b]"r"(b):"ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm15","r8","cc","memory");}}')
print('struct{const char*f;int n;void(*g)(void**,void**,long);}T[]={'+','.join(f'{{"{f}",{n},t_{nm}}}' for f,n,nm in names)+'};')
print('''int main(){ long n=1<<22; void**a=aligned_alloc(4096,n*64); unsigned*o=malloc(n*4); for(long i=0;i<n;i++)o[i]=i; srand(1); for(long i=n-1;i>0;i--){long j=((long)rand()<<15^rand())%(i+1);unsigned t=o[i];o[i]=o[j];o[j]=t;} for(long i=0;i<n;i++)a[(long)o[i]*8]=&a[(long)o[(i+1)%n]*8];
 int m=sizeof T/sizeof*T; const char*cur=""; for(int i=0;i<m;i++){ unsigned x; unsigned long long best=~0ull; for(int r=0;r<5;r++){ void**p=&a[(long)o[(rand()%n)]*8],**q=&a[(long)o[(rand()%n)]*8]; unsigned long long t=__rdtscp(&x); T[i].g(p,q,N); t=__rdtscp(&x)-t; if(t<best)best=t;} if(cur!=T[i].f&&__builtin_strcmp(cur,T[i].f)){printf("\\nRES %-9s",T[i].f);cur=T[i].f;} printf(" %d:%.0f",T[i].n,(double)best/N);} puts(""); }''')

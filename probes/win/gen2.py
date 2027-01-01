# which pipe does an instruction compete for? blocks of six products (or sums) plus one tested op X and one plain load Z, X at an even or an odd place
X={'none':'vmovaps (%[b]),%%ymm15','permilps':'vpermilps $0xB1,%%ymm0,%%ymm15','permilps2':'vpermilps $0xB1,%%ymm0,%%ymm0','shufps':'vshufps $0xB1,%%ymm0,%%ymm0,%%ymm15','pshufd':'vpshufd $0xB1,%%ymm0,%%ymm15','permilpd':'vpermilpd $5,%%ymm0,%%ymm15','movshdup':'vmovshdup %%ymm0,%%ymm15','psrlq':'vpsrlq $32,%%ymm0,%%ymm15','palignr':'vpalignr $4,%%ymm0,%%ymm0,%%ymm15','permpd':'vpermpd $0xB1,%%ymm0,%%ymm15','bcastsd':'vbroadcastsd (%[b]),%%ymm15','bcastss':'vbroadcastss (%[b]),%%ymm15','addps':'vaddps %%ymm0,%%ymm0,%%ymm15','blendps':'vblendps $0x55,%%ymm0,%%ymm1,%%ymm15','movaps':'vmovaps %%ymm0,%%ymm15','xorps':'vxorps %%ymm0,%%ymm1,%%ymm15','permilpsm':'vpermilps $0xB1,(%[b]),%%ymm15','movddup':'vmovddup %%ymm0,%%ymm15','unpck':'vunpcklps %%ymm0,%%ymm0,%%ymm15'}
Z='vmovaps 64(%[b]),%%ymm14'
print('#include <stdio.h>\n#include <x86intrin.h>\nstatic float b[64] __attribute__((aligned(64)));')
T=[]
for bg in 'FA':
    for n,x in X.items():
        for par in (0,1):
            for ph in (0,1):
                ls=[]; r=0
                for i in range(16):
                    for k in range(6):
                        a=2+r%12; r+=1; ls.append(f'vfmadd231ps %%ymm0,%%ymm1,%%ymm{a}' if bg=='F' else f'vaddps %%ymm0,%%ymm{a},%%ymm{a}')
                    ls+= [x,Z] if par==0 else [Z,x]
                nm=f'{bg}_{n}_{par}{ph}'; T.append((bg,n,par,ph,nm)); body='\\n'.join(ls); pre='nop\\n' if ph else '.byte 0x66,0x90\\n'
                # lengths differ by one op, not by alignment
                print(f'__attribute__((noinline,aligned(64))) static void t_{nm}(long k){{__asm__ volatile("vxorps %%ymm0,%%ymm0,%%ymm0\\nvxorps %%ymm1,%%ymm1,%%ymm1\\n.p2align 6\\n{"nop" if ph else ""}\\n.p2align 6\\n1:\\n{body}\\nnop\\ndec %[k]\\njnz 1b\\nvzeroupper":[k]"+r"(k):[b]"r"(b):{",".join(chr(34)+"ymm"+str(i)+chr(34) for i in range(16))},"cc","memory");}}')
print('struct{const char*n;int par,ph;void(*g)(long);}T[]={'+','.join(f'{{"{bg} {n}",{par},{ph},t_{nm}}}' for bg,n,par,ph,nm in T)+'};')
print('''int main(){ unsigned x; unsigned long long bb=~0ull,q; for(int t=0;t<2000;t++){unsigned long long v=3;q=__rdtscp(&x);for(int i=0;i<200;i++)__asm__ volatile("imul %0,%0\\nimul %0,%0\\nimul %0,%0\\nimul %0,%0\\nimul %0,%0":"+r"(v));q=__rdtscp(&x)-q;if(q<bb)bb=q;} double k=3000.0/bb;
 for(unsigned i=0;i<sizeof T/sizeof*T;i++){ unsigned long long best=~0ull; for(int r=0;r<300;r++){ q=__rdtscp(&x); T[i].g(200); q=__rdtscp(&x)-q; if(q<best)best=q;} if(i%4==0)printf("%sRES %-12s",i?"\\n":"",T[i].n); printf(" %s%d %.2f","eo"+0==0?"":(T[i].par?"odd":"even"),T[i].ph,best*k/200/16);} puts(""); }''')

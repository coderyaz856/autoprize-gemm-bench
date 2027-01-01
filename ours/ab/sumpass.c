/* sumpass.c: what the alternative basis can save in the 2048 entry's level-3 operand pass (one per side in each of the 49
 * products of size 512). Each pass reads the four 256 x 256 quarters of a 512 operand and writes its operand sums.
 * W : Winograd's sums, as the entry forms them: 4 additions, 4 blocks written.
 * K : the alternative-basis core (Karstadt and Schwartz form of Winograd's scheme, algebra/altbasis.json): 3 additions, 3 blocks written.
 * W3: 4 additions, 3 blocks written; K4: 3 additions, 4 blocks written (controls: is it the additions or the writes?)
 * Default: the level-2 pass of the 2048 entry (sums_a_pk, sums_b_pk): a 1024 operand in, its sums out, 6 such passes per call,
 * inputs all different, outputs one reused set, stores streamed past the caches with -DNT as in the entry. */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef Q
#define Q 262144 /* floats per 512 x 512 quarter: the level-2 pass on a 1024 operand */
#endif
#ifndef NOP
#define NOP 6 /* level-2 passes per side in one 2048 call */
#endif
#ifdef NT
#define ST _mm256_stream_ps /* the entry streams its sums past the caches */
#else
#define ST _mm256_store_ps
#endif
typedef __m256 V;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static __attribute__((noinline)) void pW(const float*x,float*o){for(int i=0;i<Q;i+=8){V a=_mm256_load_ps(x+i),b=_mm256_load_ps(x+Q+i),c=_mm256_load_ps(x+2*Q+i),d=_mm256_load_ps(x+3*Q+i);
 V s1=_mm256_add_ps(c,d),s2=_mm256_sub_ps(s1,a),s3=_mm256_sub_ps(a,c),s4=_mm256_sub_ps(b,s2);ST(o+i,s1);ST(o+Q+i,s2);ST(o+2*Q+i,s3);ST(o+3*Q+i,s4);}}
static __attribute__((noinline)) void pK(const float*x,float*o){for(int i=0;i<Q;i+=8){V a=_mm256_load_ps(x+i),b=_mm256_load_ps(x+Q+i),c=_mm256_load_ps(x+2*Q+i),d=_mm256_load_ps(x+3*Q+i);
 V t=_mm256_sub_ps(b,d),r3=_mm256_sub_ps(c,t),r7=_mm256_sub_ps(a,t);ST(o+i,t);ST(o+Q+i,r3);ST(o+2*Q+i,r7);}}
static __attribute__((noinline)) void pW3(const float*x,float*o){for(int i=0;i<Q;i+=8){V a=_mm256_load_ps(x+i),b=_mm256_load_ps(x+Q+i),c=_mm256_load_ps(x+2*Q+i),d=_mm256_load_ps(x+3*Q+i);
 V s1=_mm256_add_ps(c,d),s2=_mm256_sub_ps(s1,a),s3=_mm256_sub_ps(a,c),s4=_mm256_sub_ps(b,s2);ST(o+i,_mm256_add_ps(s1,s4));ST(o+Q+i,s2);ST(o+2*Q+i,s3);}}
static __attribute__((noinline)) void pK4(const float*x,float*o){for(int i=0;i<Q;i+=8){V a=_mm256_load_ps(x+i),b=_mm256_load_ps(x+Q+i),c=_mm256_load_ps(x+2*Q+i),d=_mm256_load_ps(x+3*Q+i);
 V t=_mm256_sub_ps(b,d),r3=_mm256_sub_ps(c,t),r7=_mm256_sub_ps(a,t);ST(o+i,t);ST(o+Q+i,r3);ST(o+2*Q+i,r7);ST(o+3*Q+i,d);}}
typedef void(*F)(const float*,float*);
int main(int argc,char**argv){
 int hot=argc>1&&argv[1][0]=='h',R=argc>2?atoi(argv[2]):40;
 float*in=aligned_alloc(4096,(size_t)NOP*4*Q*4),*out=aligned_alloc(4096,(size_t)4*Q*4);
 for(size_t i=0;i<(size_t)NOP*4*Q;i++)in[i]=(float)((i*2654435761u)%2001)/1000.f-1.f; memset(out,0,(size_t)4*Q*4);
 F f[4]={pW,pK,pW3,pK4};const char*nm[4]={"W","K","W3","K4"};double best[4],sum[4]={0};for(int v=0;v<4;v++)best[v]=1e9;
 /* check: K's three sums and W's four give the same operands as the scheme (spot check against scalar formulas) */
 pW(in,out);if(out[5]!=in[2*Q+5]+in[3*Q+5])return 1; pK(in,out);if(out[Q+7]!=in[2*Q+7]-(in[Q+7]-in[3*Q+7]))return 2;
 for(int r=0;r<R;r++)for(int k=0;k<4;k++){int v=(k+r)%4;double t0=now();for(int p=0;p<NOP;p++)f[v](in+(size_t)(hot?0:p)*4*Q,out);_mm_sfence();double t=now()-t0;if(t<best[v])best[v]=t;sum[v]+=t;}
 for(int v=0;v<4;v++)printf("SUMPASS %s %s best_ms %.4f mean_ms %.4f\n",hot?"hot":"cold",nm[v],1e3*best[v],1e3*sum[v]/R);
 return 0;}

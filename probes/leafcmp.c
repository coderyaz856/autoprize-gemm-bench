/* cycles of one 256 product (packed256_*) of an entry, operands refreshed before each timing. gcc -DENTRY='"x.c"' */
#include ENTRY
#include <x86intrin.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef L4
float *RAH_dummy;
#endif
static float SA[PBUF] BUF, SB[PBUF] BUF;
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
int main(void){ unsigned s=1; for(long i=0;i<PBUF;i++){ s=s*1103515245+12345; SA[i]=(s>>16&1023)/512.f-1; s=s*1103515245+12345; SB[i]=(s>>16&1023)/512.f-1; }
 float*b=(float*)&AR.s.b; float*A=b,*B=b+1*(PBUF+1024),*C=b+2*(PBUF+2048),*Z=b+3*(PBUF+1536),*R=b+4*(PBUF+1200),*O=b+5*(PBUF+1808),*N=b+6*(PBUF+512); memset(&AR,0,sizeof AR);
#ifdef L4
 RAH=N;
#endif
 enum{T=400}; static double t[4][T]; for(int i=0;i<T;i++) for(int k=0;k<4;k++){ memcpy(A,SA,4*PBUF); memcpy(B,SB,4*PBUF); memset(Z,0,4*PBUF); memset(R,0,4*PBUF); unsigned a; _mm_mfence(); double x=__rdtsc();
  if(k==0) packed256_U0(A,B,C,N,32,POOL.x1[0],0,0,0); if(k==1) packed256_U(A,B,C,N,32,POOL.x1[0],Z,0,0); if(k==2) packed256_5a(A,B,C,N,32,POOL.x1[0],Z,0,O); if(k==3) packed256_2b(A,B,C,N,32,POOL.x1[0],Z,R,0); _mm_mfence(); t[k][i]=__rdtsc()-x; }
 printf("RES LEAF " ENTRY); for(int k=0;k<4;k++){ qsort(t[k],T,8,cmp); printf(" %.0f",t[k][T/4]); } puts(""); return 0; }

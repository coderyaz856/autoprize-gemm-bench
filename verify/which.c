#include <stdio.h>
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
int main(int c,char**v){ void(*f)(const float*,const float*,float*,int,int,int)=dlsym(dlopen(v[1],2),"challenge_gemm"); int G[12][3]={{7,7,7},{13,13,13},{15,15,15},{23,23,23},{31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},{48,48,100},{16,128,128},{128,16,128}}; for(int g=0;g<12;g++){ int M=G[g][0],N=G[g][1],K=G[g][2]; float*A=aligned_alloc(64,M*K*4+63&~63),*B=aligned_alloc(64,N*K*4+63&~63),*C=aligned_alloc(64,M*N*4+63&~63); for(int i=0;i<M*K;i++)A[i]=1.f/3; for(int i=0;i<N*K;i++)B[i]=.7f; f(A,B,C,M,N,K); double t=(double)A[0]*B[0]*K,e=0; for(int i=0;i<M*N;i++)e=fmax(e,fabs(C[i]-t)); printf("%dx%dx%d %.2e  ",M,N,K,e/((double)A[0]*B[0])); } puts(""); }

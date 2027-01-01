/* plain FP32 loop, for comparison */
void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){ for(int i=0;i<M;i++){ float*c=C+(long)i*N; for(int j=0;j<N;j++) c[j]=0; for(int k=0;k<K;k++){ float a=A[(long)i*K+k]; const float*b=B+(long)k*N; for(int j=0;j<N;j++) c[j]+=a*b[j]; } } }

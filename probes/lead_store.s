vmovaps -512(%rax), %ymm4
vmovaps -480(%rax), %ymm5
vaddps %ymm5, %ymm1, %ymm6
vaddps %ymm4, %ymm0, %ymm7
vaddps %ymm4, %ymm3, %ymm4
vaddps %ymm5, %ymm2, %ymm5
vfmadd231ps %ymm6, %ymm7, %ymm12
vmovaps -448(%rax), %ymm6
vmovaps -416(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm8
vaddps %ymm7, %ymm2, %ymm4
vaddps %ymm6, %ymm3, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vaddps %ymm7, %ymm1, %ymm4
vbroadcastss 0(%rdx), %ymm5
vbroadcastss 32(%rdx), %ymm7
vaddps %ymm6, %ymm0, %ymm6
vfmadd231ps %ymm4, %ymm6, %ymm13
vmovaps -576(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm10
vfmadd231ps %ymm4, %ymm7, %ymm14
vmovaps -544(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm11
vfmadd231ps %ymm4, %ymm7, %ymm15
vmovaps -640(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm8
vfmadd231ps %ymm4, %ymm7, %ymm12
vmovaps -608(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm9
vfmadd231ps %ymm4, %ymm7, %ymm13
vmovaps -256(%rax), %ymm4
vaddps %ymm4, %ymm0, %ymm5
vaddps %ymm4, %ymm3, %ymm4
vmovaps -224(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm7
vaddps %ymm6, %ymm2, %ymm6
vfmadd231ps %ymm7, %ymm5, %ymm14
vmovaps -192(%rax), %ymm5
vmovaps -160(%rax), %ymm7
vaddps %ymm7, %ymm2, %ymm2
vaddps %ymm7, %ymm1, %ymm1
vfmadd231ps %ymm6, %ymm4, %ymm10
vbroadcastss 4(%rdx), %ymm4
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm3
vbroadcastss 108(%rdx), %ymm0
vfmadd231ps %ymm2, %ymm3, %ymm11
vfmadd231ps %ymm1, %ymm6, %ymm15
vmovaps -384(%rax), %ymm1
vbroadcastss 36(%rdx), %ymm3
vmovaps -320(%rax), %ymm2
vmovaps -288(%rax), %ymm5
vmovaps -352(%rax), %ymm6
vfmadd231ps %ymm1, %ymm3, %ymm12
vfmadd231ps %ymm1, %ymm4, %ymm8
vfmadd231ps %ymm6, %ymm4, %ymm9
vfmadd231ps %ymm6, %ymm3, %ymm13
vbroadcastss 104(%rdx), %ymm1
vfmadd231ps %ymm2, %ymm4, %ymm10
vfmadd231ps %ymm2, %ymm3, %ymm14
vbroadcastss 72(%rdx), %ymm2
vfmadd231ps %ymm5, %ymm4, %ymm11
vfmadd231ps %ymm5, %ymm3, %ymm15
vbroadcastss 76(%rdx), %ymm3
vmovaps 0(%rax), %ymm4
vmovaps 32(%rax), %ymm5
vaddps %ymm5, %ymm1, %ymm6
vaddps %ymm4, %ymm0, %ymm7
vaddps %ymm4, %ymm3, %ymm4
vaddps %ymm5, %ymm2, %ymm5
vfmadd231ps %ymm6, %ymm7, %ymm12
vmovaps 64(%rax), %ymm6
vmovaps 96(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm8
vaddps %ymm7, %ymm2, %ymm4
vaddps %ymm6, %ymm3, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vaddps %ymm7, %ymm1, %ymm4
vbroadcastss 8(%rdx), %ymm5
vbroadcastss 40(%rdx), %ymm7
vaddps %ymm6, %ymm0, %ymm6
vfmadd231ps %ymm4, %ymm6, %ymm13
vmovaps -64(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm10
vfmadd231ps %ymm4, %ymm7, %ymm14
vmovaps -32(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm11
vfmadd231ps %ymm4, %ymm7, %ymm15
vmovaps -128(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm8
vfmadd231ps %ymm4, %ymm7, %ymm12
vmovaps -96(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm9
vfmadd231ps %ymm4, %ymm7, %ymm13
vmovaps 256(%rax), %ymm4
vaddps %ymm4, %ymm0, %ymm5
vaddps %ymm4, %ymm3, %ymm4
vmovaps 288(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm7
vaddps %ymm6, %ymm2, %ymm6
vfmadd231ps %ymm7, %ymm5, %ymm14
vmovaps 320(%rax), %ymm5
vmovaps 352(%rax), %ymm7
vaddps %ymm7, %ymm2, %ymm2
vaddps %ymm7, %ymm1, %ymm1
vfmadd231ps %ymm6, %ymm4, %ymm10
vbroadcastss 12(%rdx), %ymm4
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm3
vbroadcastss 116(%rdx), %ymm0
vfmadd231ps %ymm2, %ymm3, %ymm11
vfmadd231ps %ymm1, %ymm6, %ymm15
vmovaps 128(%rax), %ymm1
vbroadcastss 44(%rdx), %ymm3
vmovaps 192(%rax), %ymm2
vmovaps 224(%rax), %ymm5
vmovaps 160(%rax), %ymm6
vfmadd231ps %ymm1, %ymm3, %ymm12
vfmadd231ps %ymm1, %ymm4, %ymm8
vfmadd231ps %ymm6, %ymm4, %ymm9
vfmadd231ps %ymm6, %ymm3, %ymm13
vbroadcastss 112(%rdx), %ymm1
vfmadd231ps %ymm2, %ymm4, %ymm10
vfmadd231ps %ymm2, %ymm3, %ymm14
vbroadcastss 80(%rdx), %ymm2
vfmadd231ps %ymm5, %ymm4, %ymm11
vfmadd231ps %ymm5, %ymm3, %ymm15
vbroadcastss 84(%rdx), %ymm3
vmovaps 512(%rax), %ymm4
vmovaps 544(%rax), %ymm5
vaddps %ymm5, %ymm1, %ymm6
vaddps %ymm4, %ymm0, %ymm7
vaddps %ymm4, %ymm3, %ymm4
vaddps %ymm5, %ymm2, %ymm5
vfmadd231ps %ymm6, %ymm7, %ymm12
vmovaps 576(%rax), %ymm6
vmovaps 608(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm8
vaddps %ymm7, %ymm2, %ymm4
vaddps %ymm6, %ymm3, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vaddps %ymm7, %ymm1, %ymm4
vbroadcastss 16(%rdx), %ymm5
vbroadcastss 48(%rdx), %ymm7
vaddps %ymm6, %ymm0, %ymm6
vfmadd231ps %ymm4, %ymm6, %ymm13
vmovaps 448(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm10
vfmadd231ps %ymm4, %ymm7, %ymm14
vmovaps 480(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm11
vfmadd231ps %ymm4, %ymm7, %ymm15
vmovaps 384(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm8
vfmadd231ps %ymm4, %ymm7, %ymm12
vmovaps 416(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm9
vfmadd231ps %ymm4, %ymm7, %ymm13
vmovaps 768(%rax), %ymm4
vaddps %ymm4, %ymm0, %ymm5
vaddps %ymm4, %ymm3, %ymm4
vmovaps 800(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm7
vaddps %ymm6, %ymm2, %ymm6
vfmadd231ps %ymm7, %ymm5, %ymm14
vmovaps 832(%rax), %ymm5
vmovaps 864(%rax), %ymm7
vaddps %ymm7, %ymm2, %ymm2
vaddps %ymm7, %ymm1, %ymm1
vfmadd231ps %ymm6, %ymm4, %ymm10
vbroadcastss 20(%rdx), %ymm4
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm3
vbroadcastss 124(%rdx), %ymm0
vfmadd231ps %ymm2, %ymm3, %ymm11
vfmadd231ps %ymm1, %ymm6, %ymm15
vmovaps 640(%rax), %ymm1
vbroadcastss 52(%rdx), %ymm3
vmovaps 704(%rax), %ymm2
vmovaps 736(%rax), %ymm5
vmovaps 672(%rax), %ymm6
vfmadd231ps %ymm1, %ymm3, %ymm12
vfmadd231ps %ymm1, %ymm4, %ymm8
vfmadd231ps %ymm6, %ymm4, %ymm9
vfmadd231ps %ymm6, %ymm3, %ymm13
vbroadcastss 120(%rdx), %ymm1
vfmadd231ps %ymm2, %ymm4, %ymm10
vfmadd231ps %ymm2, %ymm3, %ymm14
vbroadcastss 88(%rdx), %ymm2
vfmadd231ps %ymm5, %ymm4, %ymm11
vfmadd231ps %ymm5, %ymm3, %ymm15
vbroadcastss 92(%rdx), %ymm3
vmovaps 1024(%rax), %ymm4
vmovaps 1056(%rax), %ymm5
vaddps %ymm5, %ymm1, %ymm6
vaddps %ymm4, %ymm0, %ymm7
vaddps %ymm4, %ymm3, %ymm4
vaddps %ymm5, %ymm2, %ymm5
vfmadd231ps %ymm6, %ymm7, %ymm12
vmovaps 1088(%rax), %ymm6
vmovaps 1120(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm8
vaddps %ymm7, %ymm2, %ymm4
vaddps %ymm6, %ymm3, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vaddps %ymm7, %ymm1, %ymm4
vbroadcastss 24(%rdx), %ymm5
vbroadcastss 56(%rdx), %ymm7
vaddps %ymm6, %ymm0, %ymm6
vfmadd231ps %ymm4, %ymm6, %ymm13
vmovaps 960(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm10
vfmadd231ps %ymm4, %ymm7, %ymm14
vmovaps 992(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm11
vfmadd231ps %ymm4, %ymm7, %ymm15
vmovaps 896(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm8
vfmadd231ps %ymm4, %ymm7, %ymm12
vmovaps 928(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm9
vfmadd231ps %ymm4, %ymm7, %ymm13
vmovaps 1280(%rax), %ymm4
vaddps %ymm4, %ymm0, %ymm5
vaddps %ymm4, %ymm3, %ymm4
vmovaps 1312(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm7
vaddps %ymm6, %ymm2, %ymm6
vfmadd231ps %ymm7, %ymm5, %ymm14
vmovaps 1344(%rax), %ymm5
vmovaps 1376(%rax), %ymm7
vaddps %ymm7, %ymm2, %ymm2
vaddps %ymm7, %ymm1, %ymm1
vfmadd231ps %ymm6, %ymm4, %ymm10
vbroadcastss 28(%rdx), %ymm4
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm3
vbroadcastss 228(%rdx), %ymm0
vfmadd231ps %ymm2, %ymm3, %ymm11
vfmadd231ps %ymm1, %ymm6, %ymm15
vmovaps 1152(%rax), %ymm1
vbroadcastss 60(%rdx), %ymm3
vmovaps 1216(%rax), %ymm2
vmovaps 1248(%rax), %ymm5
vmovaps 1184(%rax), %ymm6
vfmadd231ps %ymm1, %ymm3, %ymm12
vfmadd231ps %ymm1, %ymm4, %ymm8
vfmadd231ps %ymm6, %ymm4, %ymm9
vfmadd231ps %ymm6, %ymm3, %ymm13
vbroadcastss 224(%rdx), %ymm1
vfmadd231ps %ymm2, %ymm4, %ymm10
vfmadd231ps %ymm2, %ymm3, %ymm14
vbroadcastss 192(%rdx), %ymm2
vfmadd231ps %ymm5, %ymm4, %ymm11
vfmadd231ps %ymm5, %ymm3, %ymm15
vbroadcastss 196(%rdx), %ymm3

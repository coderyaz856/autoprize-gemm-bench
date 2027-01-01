vmovaps -512(%rax), %ymm4
vmovaps -480(%rax), %ymm5
vaddps %ymm4, %ymm2, %ymm6
vaddps %ymm5, %ymm3, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm8
vaddps %ymm4, %ymm1, %ymm4
vaddps %ymm5, %ymm0, %ymm5
vmovaps -448(%rax), %ymm6
vmovaps -416(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vaddps %ymm7, %ymm3, %ymm4
vaddps %ymm6, %ymm2, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vbroadcastss 0(%rdx), %ymm4
vbroadcastss 32(%rdx), %ymm5
vaddps %ymm7, %ymm0, %ymm7
vaddps %ymm6, %ymm1, %ymm6
vfmadd231ps %ymm7, %ymm6, %ymm13
vmovaps -576(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm10
vfmadd231ps %ymm6, %ymm5, %ymm14
vmovaps -544(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm11
vfmadd231ps %ymm6, %ymm5, %ymm15
vmovaps -640(%rax), %ymm6
vmovaps -608(%rax), %ymm7
vfmadd231ps %ymm6, %ymm5, %ymm12
vfmadd231ps %ymm6, %ymm4, %ymm8
vfmadd231ps %ymm7, %ymm4, %ymm9
vfmadd231ps %ymm7, %ymm5, %ymm13
vmovaps -256(%rax), %ymm4
vmovaps -224(%rax), %ymm5
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm5
vaddps %ymm4, %ymm1, %ymm7
vaddps %ymm4, %ymm2, %ymm4
vfmadd231ps %ymm6, %ymm7, %ymm14
vmovaps -192(%rax), %ymm6
vmovaps -160(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm10
vaddps %ymm7, %ymm0, %ymm0
vaddps %ymm6, %ymm1, %ymm1
vbroadcastss 36(%rdx), %ymm4
vmovaps -384(%rax), %ymm5
vaddps %ymm6, %ymm2, %ymm2
vaddps %ymm7, %ymm3, %ymm3
vfmadd231ps %ymm0, %ymm1, %ymm15
vfmadd231ps %ymm3, %ymm2, %ymm11
vmovaps -352(%rax), %ymm1
vbroadcastss 4(%rdx), %ymm3
vbroadcastss 104(%rdx), %ymm0
vmovaps -288(%rax), %ymm6
vmovaps -320(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vfmadd231ps %ymm5, %ymm3, %ymm8
vfmadd231ps %ymm1, %ymm4, %ymm13
vfmadd231ps %ymm1, %ymm3, %ymm9
vbroadcastss 108(%rdx), %ymm1
vbroadcastss 76(%rdx), %ymm2
vfmadd231ps %ymm7, %ymm4, %ymm14
vfmadd231ps %ymm7, %ymm3, %ymm10
vfmadd231ps %ymm6, %ymm4, %ymm15
vfmadd231ps %ymm6, %ymm3, %ymm11
vbroadcastss 72(%rdx), %ymm3
vmovaps 0(%rax), %ymm4
vmovaps 32(%rax), %ymm5
vaddps %ymm4, %ymm2, %ymm6
vaddps %ymm5, %ymm3, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm8
vaddps %ymm4, %ymm1, %ymm4
vaddps %ymm5, %ymm0, %ymm5
vmovaps 64(%rax), %ymm6
vmovaps 96(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vaddps %ymm7, %ymm3, %ymm4
vaddps %ymm6, %ymm2, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vbroadcastss 8(%rdx), %ymm4
vbroadcastss 40(%rdx), %ymm5
vaddps %ymm7, %ymm0, %ymm7
vaddps %ymm6, %ymm1, %ymm6
vfmadd231ps %ymm7, %ymm6, %ymm13
vmovaps -64(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm10
vfmadd231ps %ymm6, %ymm5, %ymm14
vmovaps -32(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm11
vfmadd231ps %ymm6, %ymm5, %ymm15
vmovaps -128(%rax), %ymm6
vmovaps -96(%rax), %ymm7
vfmadd231ps %ymm6, %ymm5, %ymm12
vfmadd231ps %ymm6, %ymm4, %ymm8
vfmadd231ps %ymm7, %ymm4, %ymm9
vfmadd231ps %ymm7, %ymm5, %ymm13
vmovaps 256(%rax), %ymm4
vmovaps 288(%rax), %ymm5
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm5
vaddps %ymm4, %ymm1, %ymm7
vaddps %ymm4, %ymm2, %ymm4
vfmadd231ps %ymm6, %ymm7, %ymm14
vmovaps 320(%rax), %ymm6
vmovaps 352(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm10
vaddps %ymm7, %ymm0, %ymm0
vaddps %ymm6, %ymm1, %ymm1
vbroadcastss 44(%rdx), %ymm4
vmovaps 128(%rax), %ymm5
vaddps %ymm6, %ymm2, %ymm2
vaddps %ymm7, %ymm3, %ymm3
vfmadd231ps %ymm0, %ymm1, %ymm15
vfmadd231ps %ymm3, %ymm2, %ymm11
vmovaps 160(%rax), %ymm1
vbroadcastss 12(%rdx), %ymm3
vbroadcastss 112(%rdx), %ymm0
vmovaps 224(%rax), %ymm6
vmovaps 192(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vfmadd231ps %ymm5, %ymm3, %ymm8
vfmadd231ps %ymm1, %ymm4, %ymm13
vfmadd231ps %ymm1, %ymm3, %ymm9
vbroadcastss 116(%rdx), %ymm1
vbroadcastss 84(%rdx), %ymm2
vfmadd231ps %ymm7, %ymm4, %ymm14
vfmadd231ps %ymm7, %ymm3, %ymm10
vfmadd231ps %ymm6, %ymm4, %ymm15
vfmadd231ps %ymm6, %ymm3, %ymm11
vbroadcastss 80(%rdx), %ymm3
vmovaps 512(%rax), %ymm4
vmovaps 544(%rax), %ymm5
vaddps %ymm4, %ymm2, %ymm6
vaddps %ymm5, %ymm3, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm8
vaddps %ymm4, %ymm1, %ymm4
vaddps %ymm5, %ymm0, %ymm5
vmovaps 576(%rax), %ymm6
vmovaps 608(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vaddps %ymm7, %ymm3, %ymm4
vaddps %ymm6, %ymm2, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vbroadcastss 16(%rdx), %ymm4
vbroadcastss 48(%rdx), %ymm5
vaddps %ymm7, %ymm0, %ymm7
vaddps %ymm6, %ymm1, %ymm6
vfmadd231ps %ymm7, %ymm6, %ymm13
vmovaps 448(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm10
vfmadd231ps %ymm6, %ymm5, %ymm14
vmovaps 480(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm11
vfmadd231ps %ymm6, %ymm5, %ymm15
vmovaps 384(%rax), %ymm6
vmovaps 416(%rax), %ymm7
vfmadd231ps %ymm6, %ymm5, %ymm12
vfmadd231ps %ymm6, %ymm4, %ymm8
vfmadd231ps %ymm7, %ymm4, %ymm9
vfmadd231ps %ymm7, %ymm5, %ymm13
vmovaps 768(%rax), %ymm4
vmovaps 800(%rax), %ymm5
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm5
vaddps %ymm4, %ymm1, %ymm7
vaddps %ymm4, %ymm2, %ymm4
vfmadd231ps %ymm6, %ymm7, %ymm14
vmovaps 832(%rax), %ymm6
vmovaps 864(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm10
vaddps %ymm7, %ymm0, %ymm0
vaddps %ymm6, %ymm1, %ymm1
vbroadcastss 52(%rdx), %ymm4
vmovaps 640(%rax), %ymm5
vaddps %ymm6, %ymm2, %ymm2
vaddps %ymm7, %ymm3, %ymm3
vfmadd231ps %ymm0, %ymm1, %ymm15
vfmadd231ps %ymm3, %ymm2, %ymm11
vmovaps 672(%rax), %ymm1
vbroadcastss 20(%rdx), %ymm3
vbroadcastss 120(%rdx), %ymm0
vmovaps 736(%rax), %ymm6
vmovaps 704(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vfmadd231ps %ymm5, %ymm3, %ymm8
vfmadd231ps %ymm1, %ymm4, %ymm13
vfmadd231ps %ymm1, %ymm3, %ymm9
vbroadcastss 124(%rdx), %ymm1
vbroadcastss 92(%rdx), %ymm2
vfmadd231ps %ymm7, %ymm4, %ymm14
vfmadd231ps %ymm7, %ymm3, %ymm10
vfmadd231ps %ymm6, %ymm4, %ymm15
vfmadd231ps %ymm6, %ymm3, %ymm11
vbroadcastss 88(%rdx), %ymm3
vmovaps 1024(%rax), %ymm4
vmovaps 1056(%rax), %ymm5
vaddps %ymm4, %ymm2, %ymm6
vaddps %ymm5, %ymm3, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm8
vaddps %ymm4, %ymm1, %ymm4
vaddps %ymm5, %ymm0, %ymm5
vmovaps 1088(%rax), %ymm6
vmovaps 1120(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vaddps %ymm7, %ymm3, %ymm4
vaddps %ymm6, %ymm2, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm9
vbroadcastss 24(%rdx), %ymm4
vbroadcastss 56(%rdx), %ymm5
vaddps %ymm7, %ymm0, %ymm7
vaddps %ymm6, %ymm1, %ymm6
vfmadd231ps %ymm7, %ymm6, %ymm13
vmovaps 960(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm10
vfmadd231ps %ymm6, %ymm5, %ymm14
vmovaps 992(%rax), %ymm6
vfmadd231ps %ymm6, %ymm4, %ymm11
vfmadd231ps %ymm6, %ymm5, %ymm15
vmovaps 896(%rax), %ymm6
vmovaps 928(%rax), %ymm7
vfmadd231ps %ymm6, %ymm5, %ymm12
vfmadd231ps %ymm6, %ymm4, %ymm8
vfmadd231ps %ymm7, %ymm4, %ymm9
vfmadd231ps %ymm7, %ymm5, %ymm13
vmovaps 1280(%rax), %ymm4
vmovaps 1312(%rax), %ymm5
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm5, %ymm3, %ymm5
vaddps %ymm4, %ymm1, %ymm7
vaddps %ymm4, %ymm2, %ymm4
vfmadd231ps %ymm6, %ymm7, %ymm14
vmovaps 1344(%rax), %ymm6
vmovaps 1376(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm10
vaddps %ymm7, %ymm0, %ymm0
vaddps %ymm6, %ymm1, %ymm1
vbroadcastss 60(%rdx), %ymm4
vmovaps 1152(%rax), %ymm5
vaddps %ymm6, %ymm2, %ymm2
vaddps %ymm7, %ymm3, %ymm3
vfmadd231ps %ymm0, %ymm1, %ymm15
vfmadd231ps %ymm3, %ymm2, %ymm11
vmovaps 1184(%rax), %ymm1
vbroadcastss 28(%rdx), %ymm3
vbroadcastss 224(%rdx), %ymm0
vmovaps 1248(%rax), %ymm6
vmovaps 1216(%rax), %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vfmadd231ps %ymm5, %ymm3, %ymm8
vfmadd231ps %ymm1, %ymm4, %ymm13
vfmadd231ps %ymm1, %ymm3, %ymm9
vbroadcastss 228(%rdx), %ymm1
vbroadcastss 196(%rdx), %ymm2
vfmadd231ps %ymm7, %ymm4, %ymm14
vfmadd231ps %ymm7, %ymm3, %ymm10
vfmadd231ps %ymm6, %ymm4, %ymm15
vfmadd231ps %ymm6, %ymm3, %ymm11
vbroadcastss 192(%rdx), %ymm3

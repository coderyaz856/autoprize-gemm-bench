# strides 256 4096
vbroadcastsd 0(%rdx), %ymm2
vbroadcastsd 8(%rdx), %ymm6
vpermilps $177, %ymm2, %ymm5
vmovaps 0(%rax), %ymm3
vpermilps $177, %ymm6, %ymm0
vmovaps 128(%rax), %ymm1
vaddps %ymm1, %ymm2, %ymm4
vaddps %ymm3, %ymm5, %ymm7
vaddps %ymm1, %ymm6, %ymm1
vaddps %ymm3, %ymm0, %ymm3
vfmadd231ps %ymm7, %ymm4, %ymm8
vfmadd231ps %ymm3, %ymm1, %ymm12
vmovaps 32(%rax), %ymm1
vmovaps 160(%rax), %ymm3
vaddps %ymm3, %ymm2, %ymm4
vaddps %ymm1, %ymm5, %ymm7
vaddps %ymm3, %ymm6, %ymm3
vaddps %ymm1, %ymm0, %ymm1
vfmadd231ps %ymm7, %ymm4, %ymm9
vfmadd231ps %ymm1, %ymm3, %ymm13
vbroadcastsd 16(%rdx), %ymm1
vbroadcastsd 24(%rdx), %ymm3
vmovaps 320(%rax), %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm10
vfmadd231ps %ymm4, %ymm3, %ymm14
vmovaps 352(%rax), %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm11
vfmadd231ps %ymm4, %ymm3, %ymm15
vmovaps 256(%rax), %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm8
vfmadd231ps %ymm4, %ymm3, %ymm12
vmovaps 288(%rax), %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm9
vfmadd231ps %ymm4, %ymm3, %ymm13
vpermilps $177, %ymm1, %ymm1
vmovaps 448(%rax), %ymm4
vpermilps $177, %ymm3, %ymm3
vfmadd231ps %ymm4, %ymm1, %ymm10
vfmadd231ps %ymm4, %ymm3, %ymm14
vmovaps 480(%rax), %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm11
vfmadd231ps %ymm4, %ymm3, %ymm15
vmovaps 384(%rax), %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm8
vfmadd231ps %ymm4, %ymm3, %ymm12
vmovaps 416(%rax), %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm9
vfmadd231ps %ymm4, %ymm3, %ymm13
vaddps 192(%rax), %ymm2, %ymm3
vaddps 64(%rax), %ymm5, %ymm4
vfmadd231ps %ymm4, %ymm3, %ymm10
vaddps 192(%rax), %ymm6, %ymm3
vaddps 64(%rax), %ymm0, %ymm4
vfmadd231ps %ymm4, %ymm3, %ymm14
vaddps 224(%rax), %ymm2, %ymm2
vaddps 96(%rax), %ymm5, %ymm5
vfmadd231ps %ymm5, %ymm2, %ymm11
vaddps 224(%rax), %ymm6, %ymm6
vaddps 96(%rax), %ymm0, %ymm0
vfmadd231ps %ymm0, %ymm6, %ymm15
vbroadcastsd 32(%rdx), %ymm0
vbroadcastsd 40(%rdx), %ymm1
vpermilps $177, %ymm0, %ymm2
vmovaps 512(%rax), %ymm3
vpermilps $177, %ymm1, %ymm4
vmovaps 640(%rax), %ymm5
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm3, %ymm2, %ymm7
vaddps %ymm5, %ymm1, %ymm5
vaddps %ymm3, %ymm4, %ymm3
vfmadd231ps %ymm7, %ymm6, %ymm8
vfmadd231ps %ymm3, %ymm5, %ymm12
vmovaps 544(%rax), %ymm3
vmovaps 672(%rax), %ymm5
vaddps %ymm5, %ymm0, %ymm6
vaddps %ymm3, %ymm2, %ymm7
vaddps %ymm5, %ymm1, %ymm5
vaddps %ymm3, %ymm4, %ymm3
vfmadd231ps %ymm7, %ymm6, %ymm9
vfmadd231ps %ymm3, %ymm5, %ymm13
vbroadcastss 48(%rdx), %ymm3
vbroadcastss 56(%rdx), %ymm5
vmovaps 832(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm10
vfmadd231ps %ymm6, %ymm5, %ymm14
vmovaps 864(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm11
vfmadd231ps %ymm6, %ymm5, %ymm15
vmovaps 768(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm8
vfmadd231ps %ymm6, %ymm5, %ymm12
vmovaps 800(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm9
vfmadd231ps %ymm6, %ymm5, %ymm13
vaddps 704(%rax), %ymm0, %ymm5
vaddps 576(%rax), %ymm2, %ymm6
vfmadd231ps %ymm6, %ymm5, %ymm10
vaddps 704(%rax), %ymm1, %ymm5
vaddps 576(%rax), %ymm4, %ymm6
vfmadd231ps %ymm6, %ymm5, %ymm14
vaddps 736(%rax), %ymm0, %ymm0
vaddps 608(%rax), %ymm2, %ymm2
vfmadd231ps %ymm2, %ymm0, %ymm11
vaddps 736(%rax), %ymm1, %ymm1
vaddps 608(%rax), %ymm4, %ymm4
vfmadd231ps %ymm4, %ymm1, %ymm15
vbroadcastsd 64(%rdx), %ymm1
vbroadcastsd 72(%rdx), %ymm4
vpermilps $177, %ymm1, %ymm0
vmovaps 1024(%rax), %ymm2
vpermilps $177, %ymm4, %ymm5
vmovaps 1152(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm3
vaddps %ymm2, %ymm0, %ymm7
vaddps %ymm6, %ymm4, %ymm6
vaddps %ymm2, %ymm5, %ymm2
vfmadd231ps %ymm7, %ymm3, %ymm8
vfmadd231ps %ymm2, %ymm6, %ymm12
vmovaps 1056(%rax), %ymm2
vmovaps 1184(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm3
vaddps %ymm2, %ymm0, %ymm7
vaddps %ymm6, %ymm4, %ymm6
vaddps %ymm2, %ymm5, %ymm2
vfmadd231ps %ymm7, %ymm3, %ymm9
vfmadd231ps %ymm2, %ymm6, %ymm13
vbroadcastss 52(%rdx), %ymm2
vbroadcastss 60(%rdx), %ymm6
vmovaps 960(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm10
vfmadd231ps %ymm3, %ymm6, %ymm14
vmovaps 992(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm11
vfmadd231ps %ymm3, %ymm6, %ymm15
vmovaps 896(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm8
vfmadd231ps %ymm3, %ymm6, %ymm12
vmovaps 928(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm9
vfmadd231ps %ymm3, %ymm6, %ymm13
vmovaps 1088(%rax), %ymm3
vmovaps 1216(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm2
vaddps %ymm3, %ymm0, %ymm7
vaddps %ymm6, %ymm4, %ymm6
vaddps %ymm3, %ymm5, %ymm3
vfmadd231ps %ymm7, %ymm2, %ymm10
vfmadd231ps %ymm3, %ymm6, %ymm14
vmovaps 1120(%rax), %ymm3
vmovaps 1248(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm1
vaddps %ymm3, %ymm0, %ymm0
vaddps %ymm6, %ymm4, %ymm4
vaddps %ymm3, %ymm5, %ymm3
vfmadd231ps %ymm0, %ymm1, %ymm11
vfmadd231ps %ymm3, %ymm4, %ymm15
vbroadcastsd 80(%rdx), %ymm3
vbroadcastsd 88(%rdx), %ymm4
vmovaps 1280(%rax), %ymm0
vfmadd231ps %ymm0, %ymm3, %ymm8
vfmadd231ps %ymm0, %ymm4, %ymm12
vmovaps 1312(%rax), %ymm0
vfmadd231ps %ymm0, %ymm3, %ymm9
vfmadd231ps %ymm0, %ymm4, %ymm13
vmovaps 1344(%rax), %ymm0
vfmadd231ps %ymm0, %ymm3, %ymm10
vfmadd231ps %ymm0, %ymm4, %ymm14
vmovaps 1376(%rax), %ymm0
vfmadd231ps %ymm0, %ymm3, %ymm11
vfmadd231ps %ymm0, %ymm4, %ymm15
vbroadcastsd 96(%rdx), %ymm0
vbroadcastsd 104(%rdx), %ymm1
vpermilps $177, %ymm0, %ymm5
vaddps 1664(%rax), %ymm0, %ymm6
vpermilps $177, %ymm1, %ymm2
vaddps 1536(%rax), %ymm5, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm8
vaddps 1664(%rax), %ymm1, %ymm6
vaddps 1536(%rax), %ymm2, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm12
vaddps 1696(%rax), %ymm0, %ymm6
vaddps 1568(%rax), %ymm5, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm9
vaddps 1696(%rax), %ymm1, %ymm6
vaddps 1568(%rax), %ymm2, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm13
vpermilps $177, %ymm3, %ymm3
vmovaps 1472(%rax), %ymm6
vpermilps $177, %ymm4, %ymm4
vfmadd231ps %ymm6, %ymm3, %ymm10
vfmadd231ps %ymm6, %ymm4, %ymm14
vmovaps 1504(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm11
vfmadd231ps %ymm6, %ymm4, %ymm15
vmovaps 1408(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm8
vfmadd231ps %ymm6, %ymm4, %ymm12
vmovaps 1440(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm9
vfmadd231ps %ymm6, %ymm4, %ymm13
vmovaps 1600(%rax), %ymm4
vmovaps 1728(%rax), %ymm6
vaddps %ymm6, %ymm0, %ymm3
vaddps %ymm4, %ymm5, %ymm7
vaddps %ymm6, %ymm1, %ymm6
vaddps %ymm4, %ymm2, %ymm4
vfmadd231ps %ymm7, %ymm3, %ymm10
vfmadd231ps %ymm4, %ymm6, %ymm14
vmovaps 1632(%rax), %ymm4
vmovaps 1760(%rax), %ymm6
vaddps %ymm6, %ymm0, %ymm0
vaddps %ymm4, %ymm5, %ymm5
vaddps %ymm6, %ymm1, %ymm1
vaddps %ymm4, %ymm2, %ymm2
vfmadd231ps %ymm5, %ymm0, %ymm11
vfmadd231ps %ymm2, %ymm1, %ymm15
vbroadcastss 112(%rdx), %ymm1
vbroadcastss 116(%rdx), %ymm2
vbroadcastss 120(%rdx), %ymm0
vbroadcastss 124(%rdx), %ymm5
vmovaps 1792(%rax), %ymm4
vmovaps 1920(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm3
vaddps %ymm4, %ymm2, %ymm7
vaddps %ymm6, %ymm0, %ymm6
vaddps %ymm4, %ymm5, %ymm4
vfmadd231ps %ymm7, %ymm3, %ymm8
vfmadd231ps %ymm4, %ymm6, %ymm12
vmovaps 1824(%rax), %ymm4
vmovaps 1952(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm3
vaddps %ymm4, %ymm2, %ymm7
vaddps %ymm6, %ymm0, %ymm6
vaddps %ymm4, %ymm5, %ymm4
vfmadd231ps %ymm7, %ymm3, %ymm9
vfmadd231ps %ymm4, %ymm6, %ymm13
vbroadcastsd 128(%rdx), %ymm4
vbroadcastsd 136(%rdx), %ymm6
vmovaps 2112(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm10
vfmadd231ps %ymm3, %ymm6, %ymm14
vmovaps 2144(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm11
vfmadd231ps %ymm3, %ymm6, %ymm15
vmovaps 2048(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm8
vfmadd231ps %ymm3, %ymm6, %ymm12
vmovaps 2080(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm9
vfmadd231ps %ymm3, %ymm6, %ymm13
vaddps 1984(%rax), %ymm1, %ymm3
vaddps 1856(%rax), %ymm2, %ymm7
vfmadd231ps %ymm7, %ymm3, %ymm10
vaddps 1984(%rax), %ymm0, %ymm3
vaddps 1856(%rax), %ymm5, %ymm7
vfmadd231ps %ymm7, %ymm3, %ymm14
vaddps 2016(%rax), %ymm1, %ymm1
vaddps 1888(%rax), %ymm2, %ymm2
vfmadd231ps %ymm2, %ymm1, %ymm11
vaddps 2016(%rax), %ymm0, %ymm0
vaddps 1888(%rax), %ymm5, %ymm5
vfmadd231ps %ymm5, %ymm0, %ymm15
vpermilps $177, %ymm4, %ymm4
vmovaps 2176(%rax), %ymm0
vpermilps $177, %ymm6, %ymm6
vfmadd231ps %ymm0, %ymm4, %ymm8
vfmadd231ps %ymm0, %ymm6, %ymm12
vmovaps 2208(%rax), %ymm0
vfmadd231ps %ymm0, %ymm4, %ymm9
vfmadd231ps %ymm0, %ymm6, %ymm13
vmovaps 2240(%rax), %ymm0
vfmadd231ps %ymm0, %ymm4, %ymm10
vfmadd231ps %ymm0, %ymm6, %ymm14
vmovaps 2272(%rax), %ymm0
vfmadd231ps %ymm0, %ymm4, %ymm11
vfmadd231ps %ymm0, %ymm6, %ymm15
vbroadcastsd 144(%rdx), %ymm0
vbroadcastsd 152(%rdx), %ymm6
vpermilps $177, %ymm0, %ymm4
vmovaps 2304(%rax), %ymm5
vpermilps $177, %ymm6, %ymm1
vmovaps 2432(%rax), %ymm2
vaddps %ymm2, %ymm0, %ymm3
vaddps %ymm5, %ymm4, %ymm7
vaddps %ymm2, %ymm6, %ymm2
vaddps %ymm5, %ymm1, %ymm5
vfmadd231ps %ymm7, %ymm3, %ymm8
vfmadd231ps %ymm5, %ymm2, %ymm12
vmovaps 2336(%rax), %ymm2
vmovaps 2464(%rax), %ymm5
vaddps %ymm5, %ymm0, %ymm3
vaddps %ymm2, %ymm4, %ymm7
vaddps %ymm5, %ymm6, %ymm5
vaddps %ymm2, %ymm1, %ymm2
vfmadd231ps %ymm7, %ymm3, %ymm9
vfmadd231ps %ymm2, %ymm5, %ymm13
vbroadcastsd 160(%rdx), %ymm2
vbroadcastsd 168(%rdx), %ymm5
vmovaps 2624(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm10
vfmadd231ps %ymm3, %ymm5, %ymm14
vmovaps 2656(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm11
vfmadd231ps %ymm3, %ymm5, %ymm15
vmovaps 2560(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm8
vfmadd231ps %ymm3, %ymm5, %ymm12
vmovaps 2592(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm9
vfmadd231ps %ymm3, %ymm5, %ymm13
vaddps 2496(%rax), %ymm0, %ymm3
vaddps 2368(%rax), %ymm4, %ymm7
vfmadd231ps %ymm7, %ymm3, %ymm10
vaddps 2496(%rax), %ymm6, %ymm3
vaddps 2368(%rax), %ymm1, %ymm7
vfmadd231ps %ymm7, %ymm3, %ymm14
vaddps 2528(%rax), %ymm0, %ymm0
vaddps 2400(%rax), %ymm4, %ymm4
vfmadd231ps %ymm4, %ymm0, %ymm11
vaddps 2528(%rax), %ymm6, %ymm6
vaddps 2400(%rax), %ymm1, %ymm1
vfmadd231ps %ymm1, %ymm6, %ymm15
vpermilps $177, %ymm2, %ymm2
vmovaps 2688(%rax), %ymm1
vpermilps $177, %ymm5, %ymm5
vfmadd231ps %ymm1, %ymm2, %ymm8
vfmadd231ps %ymm1, %ymm5, %ymm12
vmovaps 2720(%rax), %ymm1
vfmadd231ps %ymm1, %ymm2, %ymm9
vfmadd231ps %ymm1, %ymm5, %ymm13
vmovaps 2752(%rax), %ymm1
vfmadd231ps %ymm1, %ymm2, %ymm10
vfmadd231ps %ymm1, %ymm5, %ymm14
vmovaps 2784(%rax), %ymm1
vfmadd231ps %ymm1, %ymm2, %ymm11
vfmadd231ps %ymm1, %ymm5, %ymm15
vbroadcastsd 176(%rdx), %ymm1
vbroadcastsd 184(%rdx), %ymm5
vpermilps $177, %ymm1, %ymm2
vmovaps 2816(%rax), %ymm6
vpermilps $177, %ymm5, %ymm0
vmovaps 2944(%rax), %ymm4
vaddps %ymm4, %ymm1, %ymm3
vaddps %ymm6, %ymm2, %ymm7
vaddps %ymm4, %ymm5, %ymm4
vaddps %ymm6, %ymm0, %ymm6
vfmadd231ps %ymm7, %ymm3, %ymm8
vfmadd231ps %ymm6, %ymm4, %ymm12
vmovaps 2848(%rax), %ymm4
vmovaps 2976(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm3
vaddps %ymm4, %ymm2, %ymm7
vaddps %ymm6, %ymm5, %ymm6
vaddps %ymm4, %ymm0, %ymm4
vfmadd231ps %ymm7, %ymm3, %ymm9
vfmadd231ps %ymm4, %ymm6, %ymm13
vbroadcastss 192(%rdx), %ymm4
vbroadcastss 200(%rdx), %ymm6
vmovaps 3136(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm10
vfmadd231ps %ymm3, %ymm6, %ymm14
vmovaps 3168(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm11
vfmadd231ps %ymm3, %ymm6, %ymm15
vmovaps 3072(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm8
vfmadd231ps %ymm3, %ymm6, %ymm12
vmovaps 3104(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm9
vfmadd231ps %ymm3, %ymm6, %ymm13
vmovaps 2880(%rax), %ymm3
vmovaps 3008(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm4
vaddps %ymm3, %ymm2, %ymm7
vaddps %ymm6, %ymm5, %ymm6
vaddps %ymm3, %ymm0, %ymm3
vfmadd231ps %ymm7, %ymm4, %ymm10
vfmadd231ps %ymm3, %ymm6, %ymm14
vmovaps 2912(%rax), %ymm3
vmovaps 3040(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm1
vaddps %ymm3, %ymm2, %ymm2
vaddps %ymm6, %ymm5, %ymm5
vaddps %ymm3, %ymm0, %ymm0
vfmadd231ps %ymm2, %ymm1, %ymm11
vfmadd231ps %ymm0, %ymm5, %ymm15
vbroadcastss 208(%rdx), %ymm0
vbroadcastss 212(%rdx), %ymm5
vbroadcastss 216(%rdx), %ymm1
vbroadcastss 220(%rdx), %ymm2
vaddps 3456(%rax), %ymm0, %ymm3
vaddps 3328(%rax), %ymm5, %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm8
vaddps 3456(%rax), %ymm1, %ymm3
vaddps 3328(%rax), %ymm2, %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm12
vaddps 3488(%rax), %ymm0, %ymm3
vaddps 3360(%rax), %ymm5, %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm9
vaddps 3488(%rax), %ymm1, %ymm3
vaddps 3360(%rax), %ymm2, %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm13
vmovaps 3392(%rax), %ymm3
vmovaps 3520(%rax), %ymm6
vaddps %ymm6, %ymm0, %ymm4
vaddps %ymm3, %ymm5, %ymm7
vaddps %ymm6, %ymm1, %ymm6
vaddps %ymm3, %ymm2, %ymm3
vfmadd231ps %ymm7, %ymm4, %ymm10
vfmadd231ps %ymm3, %ymm6, %ymm14
vmovaps 3424(%rax), %ymm3
vmovaps 3552(%rax), %ymm6
vaddps %ymm6, %ymm0, %ymm0
vaddps %ymm3, %ymm5, %ymm5
vaddps %ymm6, %ymm1, %ymm1
vaddps %ymm3, %ymm2, %ymm2
vfmadd231ps %ymm5, %ymm0, %ymm11
vfmadd231ps %ymm2, %ymm1, %ymm15
vbroadcastss 196(%rdx), %ymm1
vbroadcastss 204(%rdx), %ymm2
vmovaps 3200(%rax), %ymm0
vfmadd231ps %ymm0, %ymm1, %ymm8
vfmadd231ps %ymm0, %ymm2, %ymm12
vmovaps 3232(%rax), %ymm0
vfmadd231ps %ymm0, %ymm1, %ymm9
vfmadd231ps %ymm0, %ymm2, %ymm13
vmovaps 3264(%rax), %ymm0
vfmadd231ps %ymm0, %ymm1, %ymm10
vfmadd231ps %ymm0, %ymm2, %ymm14
vmovaps 3296(%rax), %ymm0
vfmadd231ps %ymm0, %ymm1, %ymm11
vfmadd231ps %ymm0, %ymm2, %ymm15
vbroadcastsd 224(%rdx), %ymm0
vbroadcastsd 232(%rdx), %ymm2
vpermilps $177, %ymm0, %ymm1
vmovaps 3584(%rax), %ymm5
vpermilps $177, %ymm2, %ymm3
vmovaps 3712(%rax), %ymm6
vaddps %ymm6, %ymm0, %ymm4
vaddps %ymm5, %ymm1, %ymm7
vaddps %ymm6, %ymm2, %ymm6
vaddps %ymm5, %ymm3, %ymm5
vfmadd231ps %ymm7, %ymm4, %ymm8
vfmadd231ps %ymm5, %ymm6, %ymm12
vmovaps 3616(%rax), %ymm5
vmovaps 3744(%rax), %ymm6
vaddps %ymm6, %ymm0, %ymm4
vaddps %ymm5, %ymm1, %ymm7
vaddps %ymm6, %ymm2, %ymm6
vaddps %ymm5, %ymm3, %ymm5
vfmadd231ps %ymm7, %ymm4, %ymm9
vfmadd231ps %ymm5, %ymm6, %ymm13
vbroadcastsd 240(%rdx), %ymm5
vbroadcastsd 248(%rdx), %ymm6
vmovaps 3904(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm10
vfmadd231ps %ymm4, %ymm6, %ymm14
vmovaps 3936(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm11
vfmadd231ps %ymm4, %ymm6, %ymm15
vmovaps 3840(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm8
vfmadd231ps %ymm4, %ymm6, %ymm12
vmovaps 3872(%rax), %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm9
vfmadd231ps %ymm4, %ymm6, %ymm13
vaddps 3776(%rax), %ymm0, %ymm4
vaddps 3648(%rax), %ymm1, %ymm7
vfmadd231ps %ymm7, %ymm4, %ymm10
vaddps 3776(%rax), %ymm2, %ymm4
vaddps 3648(%rax), %ymm3, %ymm7
vfmadd231ps %ymm7, %ymm4, %ymm14
vaddps 3808(%rax), %ymm0, %ymm0
vaddps 3680(%rax), %ymm1, %ymm1
vfmadd231ps %ymm1, %ymm0, %ymm11
vaddps 3808(%rax), %ymm2, %ymm2
vaddps 3680(%rax), %ymm3, %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm15
vpermilps $177, %ymm5, %ymm5
vmovaps 3968(%rax), %ymm2
vpermilps $177, %ymm6, %ymm6
vfmadd231ps %ymm2, %ymm5, %ymm8
vfmadd231ps %ymm2, %ymm6, %ymm12
vmovaps 4000(%rax), %ymm2
vfmadd231ps %ymm2, %ymm5, %ymm9
vfmadd231ps %ymm2, %ymm6, %ymm13
vmovaps 4032(%rax), %ymm2
vfmadd231ps %ymm2, %ymm5, %ymm10
vfmadd231ps %ymm2, %ymm6, %ymm14
vmovaps 4064(%rax), %ymm2
vfmadd231ps %ymm2, %ymm5, %ymm11
vfmadd231ps %ymm2, %ymm6, %ymm15

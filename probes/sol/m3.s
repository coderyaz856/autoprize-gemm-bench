# strides 256 4096
vbroadcastsd 8(%rdx), %ymm1
vmovaps 160(%rax), %ymm2
{vex3} vmovaps 128(%rax), %ymm3
{vex3} vaddps %ymm3, %ymm1, %ymm4
vpermilps $177, %ymm1, %ymm5
vbroadcastsd 0(%rdx), %ymm6
{vex3} vaddps %ymm5, %ymm0, %ymm7
vfmadd231ps %ymm4, %ymm7, %ymm12
vpermilps $177, %ymm6, %ymm4
{vex3} vaddps %ymm4, %ymm0, %ymm0
{vex3} vaddps %ymm2, %ymm6, %ymm7
vaddps %ymm3, %ymm6, %ymm3
vfmadd231ps %ymm0, %ymm3, %ymm8
vmovaps 32(%rax), %ymm0
vaddps %ymm0, %ymm5, %ymm3
{vex3} vaddps %ymm0, %ymm4, %ymm0
vfmadd231ps %ymm7, %ymm0, %ymm9
vmovaps 192(%rax), %ymm0
{vex3} vaddps %ymm1, %ymm2, %ymm2
vfmadd231ps %ymm3, %ymm2, %ymm13
{vex3} vaddps %ymm6, %ymm0, %ymm2
vmovaps 64(%rax), %ymm3
vaddps %ymm5, %ymm3, %ymm7
{vex3} vaddps %ymm0, %ymm1, %ymm0
vfmadd231ps %ymm0, %ymm7, %ymm14
{vex3} vaddps %ymm4, %ymm3, %ymm3
vbroadcastsd 32(%rdx), %ymm0
{vex3} vmovaps 96(%rax), %ymm7
vfmadd231ps %ymm2, %ymm3, %ymm10
vaddps %ymm4, %ymm7, %ymm4
vmovaps 224(%rax), %ymm2
{vex3} vaddps %ymm2, %ymm6, %ymm6
vfmadd231ps %ymm4, %ymm6, %ymm11
vaddps %ymm5, %ymm7, %ymm5
vbroadcastsd 16(%rdx), %ymm7
vmovaps 352(%rax), %ymm4
{vex3} vmovaps 288(%rax), %ymm6
vaddps %ymm2, %ymm1, %ymm1
vbroadcastsd 24(%rdx), %ymm2
vfmadd231ps %ymm4, %ymm2, %ymm15
vpermilps $177, %ymm0, %ymm3
vfmadd231ps %ymm5, %ymm1, %ymm15
vfmadd231ps %ymm6, %ymm7, %ymm9
vmovaps 256(%rax), %ymm1
vmovaps 320(%rax), %ymm5
vfmadd231ps %ymm1, %ymm2, %ymm12
vfmadd231ps %ymm4, %ymm7, %ymm11
vaddps 640(%rax), %ymm0, %ymm4
vfmadd231ps %ymm7, %ymm5, %ymm10
vfmadd231ps %ymm1, %ymm7, %ymm8
vaddps 512(%rax), %ymm3, %ymm1
vfmadd231ps %ymm4, %ymm1, %ymm8
vbroadcastsd 40(%rdx), %ymm1
vfmadd231ps %ymm6, %ymm2, %ymm13
vpermilps $177, %ymm1, %ymm6
vfmadd231ps %ymm5, %ymm2, %ymm14
{vex3} vaddps 512(%rax), %ymm6, %ymm5
vaddps 640(%rax), %ymm1, %ymm4
vpermilps $177, %ymm7, %ymm7
vfmadd231ps %ymm5, %ymm4, %ymm12
vaddps 544(%rax), %ymm3, %ymm4
{vex3} vaddps 672(%rax), %ymm0, %ymm5
vfmadd231ps %ymm5, %ymm4, %ymm9
vaddps 544(%rax), %ymm6, %ymm4
{vex3} vaddps 672(%rax), %ymm1, %ymm5
vfmadd231ps %ymm5, %ymm4, %ymm13
vpermilps $177, %ymm2, %ymm2
{vex3} vmovaps 448(%rax), %ymm4
vmovaps 384(%rax), %ymm5
vfmadd231ps %ymm4, %ymm2, %ymm14
vfmadd231ps %ymm7, %ymm4, %ymm10
{vex3} vmovaps 416(%rax), %ymm4
vfmadd231ps %ymm5, %ymm7, %ymm8
vfmadd231ps %ymm5, %ymm2, %ymm12
vfmadd231ps %ymm7, %ymm4, %ymm9
vmovaps 480(%rax), %ymm5
vfmadd231ps %ymm2, %ymm4, %ymm13
vfmadd231ps %ymm7, %ymm5, %ymm11
vfmadd231ps %ymm5, %ymm2, %ymm15
{vex3} vmovaps 576(%rax), %ymm2
{vex3} vmovaps 704(%rax), %ymm5
{vex3} vaddps %ymm2, %ymm3, %ymm7
{vex3} vaddps %ymm2, %ymm6, %ymm2
vaddps %ymm0, %ymm5, %ymm4
{vex3} vaddps %ymm5, %ymm1, %ymm5
vfmadd231ps %ymm2, %ymm5, %ymm14
{vex3} vmovaps 736(%rax), %ymm2
vmovaps 608(%rax), %ymm5
{vex3} vaddps %ymm0, %ymm2, %ymm0
vaddps %ymm3, %ymm5, %ymm3
vfmadd231ps %ymm3, %ymm0, %ymm11
vbroadcastsd 64(%rdx), %ymm0
{vex3} vaddps %ymm5, %ymm6, %ymm5
vaddps %ymm1, %ymm2, %ymm1
vbroadcastsd 48(%rdx), %ymm2
{vex3} vmovaps 800(%rax), %ymm6
{vex3} vmovaps 832(%rax), %ymm3
vfmadd231ps %ymm7, %ymm4, %ymm10
vbroadcastsd 72(%rdx), %ymm4
vbroadcastsd 56(%rdx), %ymm7
vfmadd231ps %ymm5, %ymm1, %ymm15
{vex3} vmovaps 768(%rax), %ymm1
{vex3} vmovaps 864(%rax), %ymm5
vfmadd231ps %ymm1, %ymm7, %ymm12
vfmadd231ps %ymm2, %ymm6, %ymm9
vfmadd231ps %ymm2, %ymm3, %ymm10
vfmadd231ps %ymm7, %ymm3, %ymm14
vfmadd231ps %ymm2, %ymm5, %ymm11
vfmadd231ps %ymm7, %ymm5, %ymm15
vfmadd231ps %ymm6, %ymm7, %ymm13
vpermilps $177, %ymm0, %ymm6
vfmadd231ps %ymm1, %ymm2, %ymm8
{vex3} vaddps 1024(%rax), %ymm6, %ymm1
vaddps 1152(%rax), %ymm0, %ymm5
vpermilps $177, %ymm4, %ymm3
vfmadd231ps %ymm5, %ymm1, %ymm8
{vex3} vaddps 1024(%rax), %ymm3, %ymm1
{vex3} vaddps 1152(%rax), %ymm4, %ymm5
vpermilps $177, %ymm2, %ymm2
vfmadd231ps %ymm1, %ymm5, %ymm12
{vex3} vaddps 1056(%rax), %ymm6, %ymm1
vaddps 1184(%rax), %ymm0, %ymm5
vfmadd231ps %ymm5, %ymm1, %ymm9
{vex3} vaddps 1184(%rax), %ymm4, %ymm1
vaddps 1056(%rax), %ymm3, %ymm5
vfmadd231ps %ymm5, %ymm1, %ymm13
vmovaps 992(%rax), %ymm1
{vex3} vmovaps 896(%rax), %ymm5
vpermilps $177, %ymm7, %ymm7
vfmadd231ps %ymm2, %ymm1, %ymm11
vfmadd231ps %ymm7, %ymm1, %ymm15
vmovaps 928(%rax), %ymm1
vfmadd231ps %ymm5, %ymm2, %ymm8
vfmadd231ps %ymm7, %ymm5, %ymm12
vmovaps 1088(%rax), %ymm5
vfmadd231ps %ymm1, %ymm7, %ymm13
vfmadd231ps %ymm1, %ymm2, %ymm9
{vex3} vmovaps 960(%rax), %ymm1
vfmadd231ps %ymm1, %ymm7, %ymm14
{vex3} vmovaps 1216(%rax), %ymm7
vfmadd231ps %ymm1, %ymm2, %ymm10
{vex3} vaddps %ymm3, %ymm5, %ymm1
vaddps %ymm7, %ymm4, %ymm2
vaddps %ymm5, %ymm6, %ymm5
vfmadd231ps %ymm1, %ymm2, %ymm14
{vex3} vmovaps 1248(%rax), %ymm1
vmovaps 1120(%rax), %ymm2
vaddps %ymm4, %ymm1, %ymm4
vaddps %ymm0, %ymm7, %ymm7
{vex3} vaddps %ymm0, %ymm1, %ymm0
vbroadcastsd 80(%rdx), %ymm1
vaddps %ymm6, %ymm2, %ymm6
{vex3} vaddps %ymm3, %ymm2, %ymm2
vfmadd231ps %ymm5, %ymm7, %ymm10
vfmadd231ps %ymm0, %ymm6, %ymm11
vfmadd231ps %ymm2, %ymm4, %ymm15
{vex3} vmovaps 1280(%rax), %ymm2
{vex3} vmovaps 1408(%rax), %ymm4
vmovaps 1440(%rax), %ymm0
vpermilps $177, %ymm1, %ymm6
vaddps %ymm1, %ymm4, %ymm5
{vex3} vaddps %ymm2, %ymm6, %ymm7
vfmadd231ps %ymm5, %ymm7, %ymm8
vbroadcastsd 88(%rdx), %ymm5
vpermilps $177, %ymm5, %ymm7
{vex3} vaddps %ymm4, %ymm5, %ymm4
{vex3} vaddps %ymm7, %ymm2, %ymm2
vmovaps 1312(%rax), %ymm3
vfmadd231ps %ymm2, %ymm4, %ymm12
{vex3} vaddps %ymm1, %ymm0, %ymm2
vaddps %ymm3, %ymm6, %ymm4
vfmadd231ps %ymm2, %ymm4, %ymm9
vbroadcastsd 104(%rdx), %ymm2
vaddps %ymm3, %ymm7, %ymm3
vaddps %ymm5, %ymm0, %ymm0
vfmadd231ps %ymm3, %ymm0, %ymm13
vbroadcastsd 96(%rdx), %ymm0
{vex3} vmovaps 1632(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm15
vmovaps 1536(%rax), %ymm4
vfmadd231ps %ymm4, %ymm2, %ymm12
vfmadd231ps %ymm4, %ymm0, %ymm8
vmovaps 1600(%rax), %ymm4
vfmadd231ps %ymm0, %ymm3, %ymm11
vfmadd231ps %ymm0, %ymm4, %ymm10
{vex3} vaddps 1376(%rax), %ymm6, %ymm3
vfmadd231ps %ymm4, %ymm2, %ymm14
vmovaps 1568(%rax), %ymm4
vfmadd231ps %ymm4, %ymm2, %ymm13
vfmadd231ps %ymm4, %ymm0, %ymm9
vpermilps $177, %ymm0, %ymm0
{vex3} vaddps 1504(%rax), %ymm1, %ymm4
{vex3} vaddps 1344(%rax), %ymm6, %ymm6
vfmadd231ps %ymm4, %ymm3, %ymm11
vaddps 1472(%rax), %ymm1, %ymm1
vmovaps 1792(%rax), %ymm3
{vex3} vaddps 1472(%rax), %ymm5, %ymm4
vpermilps $177, %ymm2, %ymm2
vfmadd231ps %ymm1, %ymm6, %ymm10
vmovaps 1696(%rax), %ymm1
vfmadd231ps %ymm1, %ymm2, %ymm13
vfmadd231ps %ymm0, %ymm1, %ymm9
{vex3} vaddps 1376(%rax), %ymm7, %ymm1
vaddps 1504(%rax), %ymm5, %ymm5
{vex3} vaddps 1344(%rax), %ymm7, %ymm7
{vex3} vmovaps 1760(%rax), %ymm6
vfmadd231ps %ymm7, %ymm4, %ymm14
vbroadcastsd 120(%rdx), %ymm4
vfmadd231ps %ymm1, %ymm5, %ymm15
vmovaps 1728(%rax), %ymm1
vbroadcastsd 112(%rdx), %ymm5
vfmadd231ps %ymm6, %ymm0, %ymm11
vmovaps 1664(%rax), %ymm7
vfmadd231ps %ymm0, %ymm7, %ymm8
vfmadd231ps %ymm0, %ymm1, %ymm10
vfmadd231ps %ymm1, %ymm2, %ymm14
vpermilps $177, %ymm5, %ymm1
vfmadd231ps %ymm2, %ymm7, %ymm12
vfmadd231ps %ymm2, %ymm6, %ymm15
{vex3} vmovaps 1920(%rax), %ymm2
vpermilps $177, %ymm4, %ymm6
vaddps %ymm1, %ymm3, %ymm7
{vex3} vaddps %ymm2, %ymm5, %ymm0
{vex3} vaddps %ymm2, %ymm4, %ymm2
vfmadd231ps %ymm0, %ymm7, %ymm8
{vex3} vaddps %ymm6, %ymm3, %ymm3
{vex3} vmovaps 1952(%rax), %ymm0
vfmadd231ps %ymm3, %ymm2, %ymm12
vaddps %ymm4, %ymm0, %ymm2
vmovaps 1824(%rax), %ymm3
{vex3} vaddps %ymm6, %ymm3, %ymm7
{vex3} vaddps %ymm0, %ymm5, %ymm0
{vex3} vaddps %ymm1, %ymm3, %ymm3
vfmadd231ps %ymm0, %ymm3, %ymm9
vfmadd231ps %ymm2, %ymm7, %ymm13
vmovaps 2112(%rax), %ymm2
{vex3} vmovaps 2144(%rax), %ymm7
vbroadcastsd 128(%rdx), %ymm0
vbroadcastsd 136(%rdx), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm14
vfmadd231ps %ymm0, %ymm2, %ymm10
vfmadd231ps %ymm7, %ymm3, %ymm15
vfmadd231ps %ymm7, %ymm0, %ymm11
vmovaps 2048(%rax), %ymm7
vmovaps 2080(%rax), %ymm2
vfmadd231ps %ymm2, %ymm0, %ymm9
vfmadd231ps %ymm2, %ymm3, %ymm13
vfmadd231ps %ymm7, %ymm3, %ymm12
vpermilps $177, %ymm0, %ymm2
vfmadd231ps %ymm0, %ymm7, %ymm8
{vex3} vaddps 1888(%rax), %ymm1, %ymm0
{vex3} vaddps 2016(%rax), %ymm5, %ymm7
vfmadd231ps %ymm7, %ymm0, %ymm11
vaddps 1984(%rax), %ymm5, %ymm5
{vex3} vaddps 2016(%rax), %ymm4, %ymm0
vaddps 1856(%rax), %ymm1, %ymm1
vpermilps $177, %ymm3, %ymm3
{vex3} vaddps 1888(%rax), %ymm6, %ymm7
vfmadd231ps %ymm7, %ymm0, %ymm15
vaddps 1856(%rax), %ymm6, %ymm6
{vex3} vmovaps 2176(%rax), %ymm0
{vex3} vmovaps 2272(%rax), %ymm7
vfmadd231ps %ymm1, %ymm5, %ymm10
vbroadcastsd 152(%rdx), %ymm1
{vex3} vaddps 1984(%rax), %ymm4, %ymm4
{vex3} vmovaps 2336(%rax), %ymm5
vfmadd231ps %ymm0, %ymm3, %ymm12
vfmadd231ps %ymm2, %ymm0, %ymm8
vmovaps 2208(%rax), %ymm0
vfmadd231ps %ymm4, %ymm6, %ymm14
vfmadd231ps %ymm2, %ymm7, %ymm11
vfmadd231ps %ymm3, %ymm0, %ymm13
{vex3} vmovaps 2240(%rax), %ymm4
vfmadd231ps %ymm3, %ymm7, %ymm15
vfmadd231ps %ymm2, %ymm4, %ymm10
vfmadd231ps %ymm2, %ymm0, %ymm9
vpermilps $177, %ymm1, %ymm0
{vex3} vmovaps 2304(%rax), %ymm2
vfmadd231ps %ymm3, %ymm4, %ymm14
vbroadcastsd 144(%rdx), %ymm3
vmovaps 2432(%rax), %ymm4
vaddps %ymm2, %ymm0, %ymm7
{vex3} vaddps %ymm4, %ymm1, %ymm6
vfmadd231ps %ymm6, %ymm7, %ymm12
vpermilps $177, %ymm3, %ymm6
vaddps %ymm2, %ymm6, %ymm2
vmovaps 2464(%rax), %ymm7
vaddps %ymm3, %ymm4, %ymm4
vfmadd231ps %ymm4, %ymm2, %ymm8
vaddps %ymm7, %ymm1, %ymm2
vaddps %ymm3, %ymm7, %ymm7
vaddps %ymm5, %ymm6, %ymm4
{vex3} vaddps %ymm0, %ymm5, %ymm5
vfmadd231ps %ymm4, %ymm7, %ymm9
vmovaps 2496(%rax), %ymm4
{vex3} vmovaps 2368(%rax), %ymm7
vfmadd231ps %ymm5, %ymm2, %ymm13
vaddps %ymm6, %ymm7, %ymm2
vaddps %ymm7, %ymm0, %ymm7
{vex3} vaddps %ymm1, %ymm4, %ymm5
vaddps %ymm3, %ymm4, %ymm4
vfmadd231ps %ymm2, %ymm4, %ymm10
vmovaps 2400(%rax), %ymm2
vfmadd231ps %ymm7, %ymm5, %ymm14
vbroadcastsd 176(%rdx), %ymm5
vaddps %ymm2, %ymm6, %ymm6
{vex3} vaddps %ymm0, %ymm2, %ymm0
vbroadcastsd 160(%rdx), %ymm2
vmovaps 2528(%rax), %ymm7
{vex3} vaddps %ymm3, %ymm7, %ymm3
vfmadd231ps %ymm3, %ymm6, %ymm11
vbroadcastsd 168(%rdx), %ymm3
{vex3} vaddps %ymm7, %ymm1, %ymm1
vmovaps 2592(%rax), %ymm7
vfmadd231ps %ymm1, %ymm0, %ymm15
vmovaps 2560(%rax), %ymm0
vmovaps 2624(%rax), %ymm1
vfmadd231ps %ymm7, %ymm2, %ymm9
vfmadd231ps %ymm3, %ymm7, %ymm13
vfmadd231ps %ymm2, %ymm0, %ymm8
vpermilps $177, %ymm3, %ymm7
{vex3} vmovaps 2656(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm15
vfmadd231ps %ymm2, %ymm6, %ymm11
vfmadd231ps %ymm2, %ymm1, %ymm10
vfmadd231ps %ymm3, %ymm0, %ymm12
vfmadd231ps %ymm3, %ymm1, %ymm14
vpermilps $177, %ymm2, %ymm2
vpermilps $177, %ymm5, %ymm1
{vex3} vaddps 2816(%rax), %ymm1, %ymm3
{vex3} vaddps 2944(%rax), %ymm5, %ymm0
vfmadd231ps %ymm3, %ymm0, %ymm8
vbroadcastsd 184(%rdx), %ymm0
vaddps 2944(%rax), %ymm0, %ymm3
vpermilps $177, %ymm0, %ymm6
vaddps 2816(%rax), %ymm6, %ymm4
vfmadd231ps %ymm4, %ymm3, %ymm12
{vex3} vaddps 2976(%rax), %ymm5, %ymm3
vaddps 2848(%rax), %ymm1, %ymm4
vfmadd231ps %ymm3, %ymm4, %ymm9
{vex3} vaddps 2848(%rax), %ymm6, %ymm3
vaddps 2976(%rax), %ymm0, %ymm4
vfmadd231ps %ymm4, %ymm3, %ymm13
vmovaps 2784(%rax), %ymm3
vfmadd231ps %ymm2, %ymm3, %ymm11
vfmadd231ps %ymm3, %ymm7, %ymm15
{vex3} vmovaps 2752(%rax), %ymm3
vmovaps 2688(%rax), %ymm4
vfmadd231ps %ymm2, %ymm4, %ymm8
vfmadd231ps %ymm7, %ymm4, %ymm12
vfmadd231ps %ymm2, %ymm3, %ymm10
{vex3} vmovaps 2720(%rax), %ymm4
vfmadd231ps %ymm3, %ymm7, %ymm14
vmovaps 2880(%rax), %ymm3
vfmadd231ps %ymm2, %ymm4, %ymm9
vfmadd231ps %ymm4, %ymm7, %ymm13
vaddps %ymm3, %ymm1, %ymm4
vmovaps 3008(%rax), %ymm7
vaddps %ymm7, %ymm0, %ymm2
vaddps %ymm6, %ymm3, %ymm3
vaddps %ymm5, %ymm7, %ymm7
vfmadd231ps %ymm7, %ymm4, %ymm10
vmovaps 3136(%rax), %ymm4
vfmadd231ps %ymm3, %ymm2, %ymm14
{vex3} vmovaps 2912(%rax), %ymm2
{vex3} vmovaps 3040(%rax), %ymm3
vaddps %ymm2, %ymm1, %ymm1
vaddps %ymm0, %ymm3, %ymm0
vmovaps 3168(%rax), %ymm7
vaddps %ymm2, %ymm6, %ymm2
vfmadd231ps %ymm0, %ymm2, %ymm15
vmovaps 3104(%rax), %ymm0
vbroadcastsd 200(%rdx), %ymm2
{vex3} vaddps %ymm3, %ymm5, %ymm3
vbroadcastsd 192(%rdx), %ymm5
vfmadd231ps %ymm1, %ymm3, %ymm11
vbroadcastsd 208(%rdx), %ymm1
vfmadd231ps %ymm0, %ymm2, %ymm13
vaddps 3456(%rax), %ymm1, %ymm3
vmovaps 3072(%rax), %ymm6
vfmadd231ps %ymm6, %ymm2, %ymm12
vfmadd231ps %ymm2, %ymm7, %ymm15
vfmadd231ps %ymm4, %ymm5, %ymm10
vfmadd231ps %ymm4, %ymm2, %ymm14
vpermilps $177, %ymm1, %ymm4
vfmadd231ps %ymm0, %ymm5, %ymm9
vfmadd231ps %ymm6, %ymm5, %ymm8
vbroadcastsd 216(%rdx), %ymm6
{vex3} vaddps 3328(%rax), %ymm4, %ymm0
vfmadd231ps %ymm3, %ymm0, %ymm8
vpermilps $177, %ymm6, %ymm0
{vex3} vaddps 3328(%rax), %ymm0, %ymm3
vfmadd231ps %ymm5, %ymm7, %ymm11
vaddps 3456(%rax), %ymm6, %ymm7
vfmadd231ps %ymm3, %ymm7, %ymm12
{vex3} vaddps 3488(%rax), %ymm1, %ymm3
{vex3} vaddps 3360(%rax), %ymm4, %ymm7
vfmadd231ps %ymm7, %ymm3, %ymm9
vaddps 3488(%rax), %ymm6, %ymm3
{vex3} vaddps 3360(%rax), %ymm0, %ymm7
vfmadd231ps %ymm7, %ymm3, %ymm13
vpermilps $177, %ymm2, %ymm2
vpermilps $177, %ymm5, %ymm5
{vex3} vmovaps 3264(%rax), %ymm3
{vex3} vmovaps 3296(%rax), %ymm7
vfmadd231ps %ymm3, %ymm2, %ymm14
vfmadd231ps %ymm2, %ymm7, %ymm15
vfmadd231ps %ymm7, %ymm5, %ymm11
vfmadd231ps %ymm3, %ymm5, %ymm10
{vex3} vmovaps 3200(%rax), %ymm3
vfmadd231ps %ymm3, %ymm2, %ymm12
vfmadd231ps %ymm5, %ymm3, %ymm8
{vex3} vmovaps 3232(%rax), %ymm3
vmovaps 3520(%rax), %ymm7
vfmadd231ps %ymm2, %ymm3, %ymm13
{vex3} vmovaps 3392(%rax), %ymm2
vfmadd231ps %ymm3, %ymm5, %ymm9
{vex3} vaddps %ymm4, %ymm2, %ymm3
{vex3} vaddps %ymm1, %ymm7, %ymm5
vfmadd231ps %ymm3, %ymm5, %ymm10
{vex3} vaddps %ymm6, %ymm7, %ymm7
vbroadcastsd 224(%rdx), %ymm3
{vex3} vmovaps 3552(%rax), %ymm5
vaddps %ymm1, %ymm5, %ymm1
vaddps %ymm5, %ymm6, %ymm5
vaddps %ymm2, %ymm0, %ymm2
vbroadcastsd 232(%rdx), %ymm6
vfmadd231ps %ymm7, %ymm2, %ymm14
vmovaps 3424(%rax), %ymm2
vaddps %ymm0, %ymm2, %ymm0
{vex3} vaddps %ymm2, %ymm4, %ymm2
{vex3} vmovaps 3712(%rax), %ymm4
{vex3} vmovaps 3584(%rax), %ymm7
vfmadd231ps %ymm2, %ymm1, %ymm11
vfmadd231ps %ymm0, %ymm5, %ymm15
vaddps %ymm4, %ymm6, %ymm0
vpermilps $177, %ymm6, %ymm5
{vex3} vaddps %ymm3, %ymm4, %ymm4
vpermilps $177, %ymm3, %ymm1
{vex3} vaddps %ymm7, %ymm1, %ymm2
vfmadd231ps %ymm4, %ymm2, %ymm8
vmovaps 3616(%rax), %ymm2
vaddps %ymm5, %ymm7, %ymm7
vfmadd231ps %ymm0, %ymm7, %ymm12
{vex3} vaddps %ymm2, %ymm5, %ymm0
{vex3} vmovaps 3744(%rax), %ymm7
{vex3} vaddps %ymm2, %ymm1, %ymm2
vaddps %ymm7, %ymm6, %ymm4
{vex3} vaddps %ymm3, %ymm7, %ymm7
vfmadd231ps %ymm7, %ymm2, %ymm9
vfmadd231ps %ymm0, %ymm4, %ymm13
vbroadcastsd 248(%rdx), %ymm0
vmovaps 3936(%rax), %ymm4
vbroadcastsd 240(%rdx), %ymm2
vfmadd231ps %ymm0, %ymm4, %ymm15
vfmadd231ps %ymm2, %ymm4, %ymm11
vmovaps 3872(%rax), %ymm4
{vex3} vmovaps 3904(%rax), %ymm7
vfmadd231ps %ymm7, %ymm0, %ymm14
vfmadd231ps %ymm2, %ymm7, %ymm10
vfmadd231ps %ymm0, %ymm4, %ymm13
vfmadd231ps %ymm2, %ymm4, %ymm9
vmovaps 3840(%rax), %ymm4
vfmadd231ps %ymm4, %ymm2, %ymm8
vfmadd231ps %ymm0, %ymm4, %ymm12
vaddps 3680(%rax), %ymm1, %ymm4
vaddps 3648(%rax), %ymm1, %ymm1
{vex3} vaddps 3808(%rax), %ymm3, %ymm7
vpermilps $177, %ymm2, %ymm2
vaddps 3776(%rax), %ymm3, %ymm3
vfmadd231ps %ymm4, %ymm7, %ymm11
{vex3} vaddps 3808(%rax), %ymm6, %ymm4
vpermilps $177, %ymm0, %ymm0
vfmadd231ps %ymm3, %ymm1, %ymm10
{vex3} vmovaps 4032(%rax), %ymm1
vmovaps 3968(%rax), %ymm3
vaddps 3680(%rax), %ymm5, %ymm7
{vex3} vaddps 3776(%rax), %ymm6, %ymm6
vfmadd231ps %ymm4, %ymm7, %ymm15
vfmadd231ps %ymm2, %ymm3, %ymm8
vmovaps 4064(%rax), %ymm4
vmovaps 4000(%rax), %ymm7
vfmadd231ps %ymm4, %ymm0, %ymm15
vfmadd231ps %ymm0, %ymm7, %ymm13
vaddps 3648(%rax), %ymm5, %ymm5
vfmadd231ps %ymm1, %ymm0, %ymm14
vfmadd231ps %ymm3, %ymm0, %ymm12
vfmadd231ps %ymm2, %ymm7, %ymm9
vfmadd231ps %ymm2, %ymm1, %ymm10
vfmadd231ps %ymm6, %ymm5, %ymm14
vfmadd231ps %ymm2, %ymm4, %ymm11
{vex3} vmovaps 4096(%rax), %ymm0  # next turn

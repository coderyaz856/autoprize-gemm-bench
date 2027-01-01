# strides 256 4096
{vex3} vmovaps 0(%rax), %ymm2
vaddps %ymm7, %ymm2, %ymm4
{vex3} vmovaps 128(%rax), %ymm1
vaddps %ymm1, %ymm3, %ymm5
{vex3} vaddps %ymm6, %ymm2, %ymm2
{vex3} vaddps %ymm0, %ymm1, %ymm1
vfmadd231ps %ymm5, %ymm2, %ymm12
vfmadd231ps %ymm4, %ymm1, %ymm8
vmovaps 160(%rax), %ymm1
vmovaps 32(%rax), %ymm4
{vex3} vaddps %ymm7, %ymm4, %ymm2
vaddps %ymm0, %ymm1, %ymm5
vfmadd231ps %ymm2, %ymm5, %ymm9
vbroadcastss 24(%rdx), %ymm2
vbroadcastss 16(%rdx), %ymm5
{vex3} vaddps %ymm4, %ymm6, %ymm4
vaddps %ymm3, %ymm1, %ymm1
vfmadd231ps %ymm1, %ymm4, %ymm13
{vex3} vmovaps 320(%rax), %ymm1
vfmadd231ps %ymm5, %ymm1, %ymm10
vfmadd231ps %ymm1, %ymm2, %ymm14
vmovaps 256(%rax), %ymm1
vmovaps 352(%rax), %ymm4
vfmadd231ps %ymm2, %ymm4, %ymm15
vfmadd231ps %ymm4, %ymm5, %ymm11
vmovaps 288(%rax), %ymm4
vfmadd231ps %ymm5, %ymm4, %ymm9
vfmadd231ps %ymm5, %ymm1, %ymm8
vmovaps 64(%rax), %ymm5
vfmadd231ps %ymm4, %ymm2, %ymm13
vfmadd231ps %ymm2, %ymm1, %ymm12
vmovaps 192(%rax), %ymm1
{vex3} vaddps %ymm3, %ymm1, %ymm2
vaddps %ymm0, %ymm1, %ymm1
vaddps %ymm6, %ymm5, %ymm4
vfmadd231ps %ymm2, %ymm4, %ymm14
vaddps %ymm7, %ymm5, %ymm5
{vex3} vmovaps 96(%rax), %ymm4
vmovaps 224(%rax), %ymm2
vaddps %ymm7, %ymm4, %ymm7
vfmadd231ps %ymm1, %ymm5, %ymm10
vaddps %ymm0, %ymm2, %ymm1
{vex3} vaddps %ymm3, %ymm2, %ymm3
vbroadcastsd 40(%rdx), %ymm0
vfmadd231ps %ymm1, %ymm7, %ymm11
vmovaps 480(%rax), %ymm1
{vex3} vmovaps 384(%rax), %ymm2
{vex3} vaddps %ymm4, %ymm6, %ymm4
vfmadd231ps %ymm4, %ymm3, %ymm15
vbroadcastss 28(%rdx), %ymm3
{vex3} vmovaps 416(%rax), %ymm4
vfmadd231ps %ymm2, %ymm3, %ymm12
vbroadcastss 20(%rdx), %ymm5
{vex3} vmovaps 640(%rax), %ymm6
vbroadcastss 32(%rdx), %ymm7
vfmadd231ps %ymm4, %ymm3, %ymm13
vfmadd231ps %ymm5, %ymm2, %ymm8
{vex3} vmovaps 448(%rax), %ymm2
vfmadd231ps %ymm3, %ymm2, %ymm14
vfmadd231ps %ymm5, %ymm4, %ymm9
vaddps %ymm6, %ymm0, %ymm4
vfmadd231ps %ymm5, %ymm1, %ymm11
vaddps %ymm7, %ymm6, %ymm6
vfmadd231ps %ymm1, %ymm3, %ymm15
vfmadd231ps %ymm5, %ymm2, %ymm10
vbroadcastss 36(%rdx), %ymm2
vmovaps 512(%rax), %ymm5
vpermilps $177, %ymm0, %ymm1
{vex3} vaddps %ymm5, %ymm2, %ymm3
{vex3} vaddps %ymm1, %ymm5, %ymm5
vfmadd231ps %ymm4, %ymm5, %ymm12
{vex3} vmovaps 672(%rax), %ymm4
vfmadd231ps %ymm3, %ymm6, %ymm8
{vex3} vaddps %ymm7, %ymm4, %ymm3
vmovaps 544(%rax), %ymm6
vaddps %ymm6, %ymm1, %ymm5
{vex3} vaddps %ymm6, %ymm2, %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm9
vaddps %ymm0, %ymm4, %ymm4
{vex3} vmovaps 864(%rax), %ymm3
vbroadcastss 48(%rdx), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm11
vfmadd231ps %ymm5, %ymm4, %ymm13
vbroadcastss 56(%rdx), %ymm4
{vex3} vmovaps 768(%rax), %ymm5
vfmadd231ps %ymm5, %ymm4, %ymm12
vfmadd231ps %ymm4, %ymm3, %ymm15
vmovaps 832(%rax), %ymm3
vfmadd231ps %ymm3, %ymm4, %ymm14
vfmadd231ps %ymm3, %ymm6, %ymm10
{vex3} vmovaps 800(%rax), %ymm3
vfmadd231ps %ymm3, %ymm6, %ymm9
vfmadd231ps %ymm6, %ymm5, %ymm8
vmovaps 704(%rax), %ymm5
vfmadd231ps %ymm4, %ymm3, %ymm13
{vex3} vmovaps 576(%rax), %ymm3
{vex3} vaddps %ymm0, %ymm5, %ymm4
{vex3} vaddps %ymm7, %ymm5, %ymm5
{vex3} vaddps %ymm2, %ymm3, %ymm6
{vex3} vaddps %ymm3, %ymm1, %ymm3
vfmadd231ps %ymm4, %ymm3, %ymm14
{vex3} vmovaps 608(%rax), %ymm3
{vex3} vaddps %ymm1, %ymm3, %ymm1
vmovaps 736(%rax), %ymm4
{vex3} vaddps %ymm4, %ymm0, %ymm0
vfmadd231ps %ymm0, %ymm1, %ymm15
vbroadcastss 60(%rdx), %ymm0
vfmadd231ps %ymm6, %ymm5, %ymm10
vmovaps 992(%rax), %ymm5
vbroadcastss 64(%rdx), %ymm6
vmovaps 896(%rax), %ymm1
vaddps %ymm3, %ymm2, %ymm2
vbroadcastss 52(%rdx), %ymm3
{vex3} vaddps %ymm4, %ymm7, %ymm4
vfmadd231ps %ymm0, %ymm1, %ymm12
vfmadd231ps %ymm5, %ymm3, %ymm11
{vex3} vmovaps 960(%rax), %ymm7
vfmadd231ps %ymm0, %ymm7, %ymm14
vfmadd231ps %ymm3, %ymm7, %ymm10
{vex3} vmovaps 928(%rax), %ymm7
vfmadd231ps %ymm3, %ymm1, %ymm8
vmovaps 1152(%rax), %ymm1
vfmadd231ps %ymm4, %ymm2, %ymm11
vfmadd231ps %ymm0, %ymm7, %ymm13
vmovaps 1024(%rax), %ymm2
vfmadd231ps %ymm3, %ymm7, %ymm9
vbroadcastss 72(%rdx), %ymm3
vfmadd231ps %ymm0, %ymm5, %ymm15
vbroadcastss 76(%rdx), %ymm0
{vex3} vaddps %ymm3, %ymm1, %ymm5
{vex3} vaddps %ymm2, %ymm0, %ymm7
vbroadcastss 68(%rdx), %ymm4
vfmadd231ps %ymm5, %ymm7, %ymm12
vaddps %ymm2, %ymm4, %ymm2
{vex3} vmovaps 1184(%rax), %ymm5
vmovaps 1056(%rax), %ymm7
{vex3} vaddps %ymm1, %ymm6, %ymm1
vfmadd231ps %ymm2, %ymm1, %ymm8
{vex3} vaddps %ymm7, %ymm4, %ymm1
vaddps %ymm5, %ymm6, %ymm2
vfmadd231ps %ymm1, %ymm2, %ymm9
vbroadcastss 80(%rdx), %ymm1
{vex3} vaddps %ymm0, %ymm7, %ymm7
{vex3} vaddps %ymm5, %ymm3, %ymm5
vfmadd231ps %ymm7, %ymm5, %ymm13
vmovaps 1280(%rax), %ymm5
vbroadcastss 88(%rdx), %ymm7
{vex3} vmovaps 1376(%rax), %ymm2
vfmadd231ps %ymm5, %ymm7, %ymm12
vfmadd231ps %ymm7, %ymm2, %ymm15
vfmadd231ps %ymm5, %ymm1, %ymm8
{vex3} vmovaps 1344(%rax), %ymm5
vfmadd231ps %ymm2, %ymm1, %ymm11
vfmadd231ps %ymm5, %ymm7, %ymm14
{vex3} vmovaps 1088(%rax), %ymm2
vfmadd231ps %ymm5, %ymm1, %ymm10
{vex3} vmovaps 1312(%rax), %ymm5
vfmadd231ps %ymm7, %ymm5, %ymm13
{vex3} vmovaps 1216(%rax), %ymm7
vfmadd231ps %ymm1, %ymm5, %ymm9
{vex3} vaddps %ymm7, %ymm3, %ymm1
{vex3} vaddps %ymm0, %ymm2, %ymm5
{vex3} vaddps %ymm4, %ymm2, %ymm2
vaddps %ymm6, %ymm7, %ymm7
vfmadd231ps %ymm5, %ymm1, %ymm14
vmovaps 1248(%rax), %ymm1
vfmadd231ps %ymm7, %ymm2, %ymm10
vmovaps 1120(%rax), %ymm2
{vex3} vaddps %ymm6, %ymm1, %ymm6
vbroadcastss 84(%rdx), %ymm7
{vex3} vaddps %ymm1, %ymm3, %ymm1
vmovaps 1408(%rax), %ymm3
vfmadd231ps %ymm7, %ymm3, %ymm8
{vex3} vaddps %ymm2, %ymm4, %ymm4
vmovaps 1536(%rax), %ymm5
vfmadd231ps %ymm4, %ymm6, %ymm11
vaddps %ymm2, %ymm0, %ymm0
{vex3} vmovaps 1440(%rax), %ymm2
vfmadd231ps %ymm0, %ymm1, %ymm15
vbroadcastsd 104(%rdx), %ymm0
{vex3} vmovaps 1472(%rax), %ymm1
vfmadd231ps %ymm7, %ymm2, %ymm9
vfmadd231ps %ymm7, %ymm1, %ymm10
vbroadcastss 100(%rdx), %ymm4
vbroadcastss 92(%rdx), %ymm6
vfmadd231ps %ymm3, %ymm6, %ymm12
vfmadd231ps %ymm1, %ymm6, %ymm14
vfmadd231ps %ymm2, %ymm6, %ymm13
{vex3} vmovaps 1504(%rax), %ymm2
vpermilps $177, %ymm0, %ymm1
vfmadd231ps %ymm2, %ymm7, %ymm11
{vex3} vmovaps 1568(%rax), %ymm7
{vex3} vmovaps 1664(%rax), %ymm3
vfmadd231ps %ymm6, %ymm2, %ymm15
{vex3} vaddps %ymm1, %ymm5, %ymm2
vaddps %ymm3, %ymm0, %ymm6
vfmadd231ps %ymm6, %ymm2, %ymm12
vbroadcastss 96(%rdx), %ymm2
vmovaps 1696(%rax), %ymm6
vaddps %ymm4, %ymm5, %ymm5
vaddps %ymm2, %ymm3, %ymm3
vfmadd231ps %ymm5, %ymm3, %ymm8
{vex3} vaddps %ymm0, %ymm6, %ymm3
vaddps %ymm4, %ymm7, %ymm5
vaddps %ymm6, %ymm2, %ymm6
vfmadd231ps %ymm5, %ymm6, %ymm9
{vex3} vmovaps 1728(%rax), %ymm5
vaddps %ymm2, %ymm5, %ymm6
vaddps %ymm7, %ymm1, %ymm7
vfmadd231ps %ymm7, %ymm3, %ymm13
{vex3} vmovaps 1600(%rax), %ymm3
vaddps %ymm3, %ymm4, %ymm7
vfmadd231ps %ymm6, %ymm7, %ymm10
vaddps %ymm0, %ymm5, %ymm5
vaddps %ymm3, %ymm1, %ymm3
vmovaps 1792(%rax), %ymm6
vbroadcastss 112(%rdx), %ymm7
vfmadd231ps %ymm3, %ymm5, %ymm14
vmovaps 1760(%rax), %ymm3
vmovaps 1952(%rax), %ymm5
{vex3} vaddps %ymm3, %ymm0, %ymm0
{vex3} vaddps %ymm2, %ymm3, %ymm2
vmovaps 1632(%rax), %ymm3
vaddps %ymm1, %ymm3, %ymm1
vfmadd231ps %ymm0, %ymm1, %ymm15
vbroadcastss 116(%rdx), %ymm0
vaddps %ymm4, %ymm3, %ymm3
vfmadd231ps %ymm2, %ymm3, %ymm11
vbroadcastss 120(%rdx), %ymm2
vmovaps 1920(%rax), %ymm3
vaddps %ymm7, %ymm3, %ymm4
{vex3} vaddps %ymm6, %ymm0, %ymm1
vfmadd231ps %ymm1, %ymm4, %ymm8
vbroadcastss 124(%rdx), %ymm1
{vex3} vaddps %ymm6, %ymm1, %ymm6
{vex3} vaddps %ymm3, %ymm2, %ymm3
{vex3} vmovaps 1824(%rax), %ymm4
vfmadd231ps %ymm3, %ymm6, %ymm12
vaddps %ymm4, %ymm0, %ymm3
{vex3} vaddps %ymm5, %ymm7, %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm9
vaddps %ymm4, %ymm1, %ymm4
{vex3} vaddps %ymm5, %ymm2, %ymm5
vfmadd231ps %ymm5, %ymm4, %ymm13
vbroadcastss 136(%rdx), %ymm4
{vex3} vmovaps 2144(%rax), %ymm5
vbroadcastss 128(%rdx), %ymm3
vmovaps 2112(%rax), %ymm6
vfmadd231ps %ymm5, %ymm4, %ymm15
vfmadd231ps %ymm4, %ymm6, %ymm14
vfmadd231ps %ymm5, %ymm3, %ymm11
{vex3} vmovaps 1856(%rax), %ymm5
vfmadd231ps %ymm3, %ymm6, %ymm10
{vex3} vmovaps 2048(%rax), %ymm6
vfmadd231ps %ymm3, %ymm6, %ymm8
vfmadd231ps %ymm4, %ymm6, %ymm12
vmovaps 2080(%rax), %ymm6
vfmadd231ps %ymm6, %ymm3, %ymm9
vfmadd231ps %ymm4, %ymm6, %ymm13
vmovaps 1984(%rax), %ymm4
vaddps %ymm5, %ymm0, %ymm6
{vex3} vaddps %ymm7, %ymm4, %ymm3
{vex3} vaddps %ymm5, %ymm1, %ymm5
vfmadd231ps %ymm6, %ymm3, %ymm10
{vex3} vmovaps 1888(%rax), %ymm3
{vex3} vmovaps 2016(%rax), %ymm6
vaddps %ymm2, %ymm4, %ymm4
{vex3} vaddps %ymm2, %ymm6, %ymm2
vfmadd231ps %ymm4, %ymm5, %ymm14
vmovaps 2208(%rax), %ymm4
vaddps %ymm1, %ymm3, %ymm1
vbroadcastsd 152(%rdx), %ymm5
vaddps %ymm0, %ymm3, %ymm0
vaddps %ymm6, %ymm7, %ymm6
vmovaps 2272(%rax), %ymm7
vbroadcastss 140(%rdx), %ymm3
vfmadd231ps %ymm1, %ymm2, %ymm15
vfmadd231ps %ymm0, %ymm6, %ymm11
vmovaps 2240(%rax), %ymm0
vbroadcastss 132(%rdx), %ymm6
vfmadd231ps %ymm4, %ymm3, %ymm13
{vex3} vmovaps 2176(%rax), %ymm1
vfmadd231ps %ymm1, %ymm3, %ymm12
vfmadd231ps %ymm7, %ymm3, %ymm15
vbroadcastss 144(%rdx), %ymm2
vfmadd231ps %ymm0, %ymm6, %ymm10
vfmadd231ps %ymm0, %ymm3, %ymm14
{vex3} vmovaps 2304(%rax), %ymm0
vfmadd231ps %ymm6, %ymm7, %ymm11
vfmadd231ps %ymm6, %ymm4, %ymm9
{vex3} vmovaps 2432(%rax), %ymm4
vfmadd231ps %ymm6, %ymm1, %ymm8
vbroadcastss 148(%rdx), %ymm1
vaddps %ymm1, %ymm0, %ymm6
vmovaps 2336(%rax), %ymm7
{vex3} vaddps %ymm4, %ymm2, %ymm3
vfmadd231ps %ymm6, %ymm3, %ymm8
vpermilps $177, %ymm5, %ymm3
vaddps %ymm3, %ymm0, %ymm0
vaddps %ymm4, %ymm5, %ymm4
{vex3} vmovaps 2464(%rax), %ymm6
vfmadd231ps %ymm4, %ymm0, %ymm12
vaddps %ymm6, %ymm2, %ymm0
{vex3} vaddps %ymm1, %ymm7, %ymm4
vfmadd231ps %ymm4, %ymm0, %ymm9
{vex3} vmovaps 2624(%rax), %ymm0
vbroadcastss 160(%rdx), %ymm4
vfmadd231ps %ymm0, %ymm4, %ymm10
vaddps %ymm6, %ymm5, %ymm6
{vex3} vaddps %ymm7, %ymm3, %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm13
vbroadcastss 168(%rdx), %ymm6
{vex3} vmovaps 2656(%rax), %ymm7
vfmadd231ps %ymm7, %ymm6, %ymm15
vfmadd231ps %ymm4, %ymm7, %ymm11
vmovaps 2560(%rax), %ymm7
vfmadd231ps %ymm6, %ymm7, %ymm12
vfmadd231ps %ymm7, %ymm4, %ymm8
vmovaps 2592(%rax), %ymm7
vfmadd231ps %ymm7, %ymm4, %ymm9
{vex3} vmovaps 2368(%rax), %ymm4
vfmadd231ps %ymm6, %ymm0, %ymm14
vmovaps 2496(%rax), %ymm0
vfmadd231ps %ymm6, %ymm7, %ymm13
{vex3} vaddps %ymm0, %ymm5, %ymm6
vaddps %ymm1, %ymm4, %ymm7
{vex3} vaddps %ymm2, %ymm0, %ymm0
{vex3} vaddps %ymm4, %ymm3, %ymm4
vfmadd231ps %ymm4, %ymm6, %ymm14
vmovaps 2400(%rax), %ymm4
vfmadd231ps %ymm7, %ymm0, %ymm10
vbroadcastss 172(%rdx), %ymm0
vaddps %ymm4, %ymm1, %ymm1
{vex3} vmovaps 2784(%rax), %ymm7
vmovaps 2528(%rax), %ymm6
vaddps %ymm2, %ymm6, %ymm2
vaddps %ymm6, %ymm5, %ymm5
vaddps %ymm3, %ymm4, %ymm3
vfmadd231ps %ymm1, %ymm2, %ymm11
vbroadcastss 184(%rdx), %ymm1
{vex3} vmovaps 2720(%rax), %ymm2
{vex3} vmovaps 2752(%rax), %ymm4
vbroadcastss 164(%rdx), %ymm6
vfmadd231ps %ymm3, %ymm5, %ymm15
vfmadd231ps %ymm6, %ymm2, %ymm9
vmovaps 2944(%rax), %ymm3
vmovaps 2688(%rax), %ymm5
vfmadd231ps %ymm4, %ymm6, %ymm10
vfmadd231ps %ymm0, %ymm5, %ymm12
vfmadd231ps %ymm0, %ymm4, %ymm14
vfmadd231ps %ymm0, %ymm2, %ymm13
vfmadd231ps %ymm6, %ymm7, %ymm11
vfmadd231ps %ymm0, %ymm7, %ymm15
vbroadcastss 188(%rdx), %ymm0
{vex3} vmovaps 2816(%rax), %ymm7
vbroadcastss 176(%rdx), %ymm2
vbroadcastss 180(%rdx), %ymm4
vfmadd231ps %ymm6, %ymm5, %ymm8
vaddps %ymm0, %ymm7, %ymm5
{vex3} vaddps %ymm3, %ymm2, %ymm6
{vex3} vaddps %ymm4, %ymm7, %ymm7
{vex3} vaddps %ymm1, %ymm3, %ymm3
vfmadd231ps %ymm6, %ymm7, %ymm8
vfmadd231ps %ymm5, %ymm3, %ymm12
{vex3} vmovaps 2848(%rax), %ymm3
vmovaps 2976(%rax), %ymm5
{vex3} vaddps %ymm5, %ymm2, %ymm6
{vex3} vaddps %ymm3, %ymm0, %ymm7
{vex3} vaddps %ymm3, %ymm4, %ymm3
vaddps %ymm5, %ymm1, %ymm5
vfmadd231ps %ymm6, %ymm3, %ymm9
vbroadcastss 192(%rdx), %ymm3
{vex3} vmovaps 3168(%rax), %ymm6
vfmadd231ps %ymm7, %ymm5, %ymm13
vbroadcastss 200(%rdx), %ymm5
{vex3} vmovaps 3136(%rax), %ymm7
vfmadd231ps %ymm5, %ymm6, %ymm15
vfmadd231ps %ymm5, %ymm7, %ymm14
vfmadd231ps %ymm3, %ymm7, %ymm10
{vex3} vmovaps 3072(%rax), %ymm7
vfmadd231ps %ymm3, %ymm6, %ymm11
vfmadd231ps %ymm7, %ymm5, %ymm12
vfmadd231ps %ymm7, %ymm3, %ymm8
vmovaps 3104(%rax), %ymm7
{vex3} vmovaps 2880(%rax), %ymm6
vfmadd231ps %ymm7, %ymm3, %ymm9
vfmadd231ps %ymm5, %ymm7, %ymm13
vmovaps 3008(%rax), %ymm5
vaddps %ymm1, %ymm5, %ymm7
{vex3} vaddps %ymm6, %ymm4, %ymm3
vaddps %ymm2, %ymm5, %ymm5
vfmadd231ps %ymm3, %ymm5, %ymm10
vmovaps 2912(%rax), %ymm3
vmovaps 3232(%rax), %ymm5
{vex3} vaddps %ymm0, %ymm6, %ymm6
vfmadd231ps %ymm6, %ymm7, %ymm14
vbroadcastss 204(%rdx), %ymm6
{vex3} vaddps %ymm3, %ymm4, %ymm4
vmovaps 3040(%rax), %ymm7
{vex3} vaddps %ymm3, %ymm0, %ymm0
vbroadcastsd 216(%rdx), %ymm3
{vex3} vaddps %ymm1, %ymm7, %ymm1
{vex3} vaddps %ymm7, %ymm2, %ymm2
vbroadcastss 196(%rdx), %ymm7
vfmadd231ps %ymm1, %ymm0, %ymm15
vmovaps 3200(%rax), %ymm0
vbroadcastss 208(%rdx), %ymm1
vfmadd231ps %ymm2, %ymm4, %ymm11
{vex3} vmovaps 3264(%rax), %ymm2
vfmadd231ps %ymm5, %ymm6, %ymm13
{vex3} vmovaps 3456(%rax), %ymm4
vfmadd231ps %ymm2, %ymm6, %ymm14
vfmadd231ps %ymm7, %ymm2, %ymm10
vmovaps 3296(%rax), %ymm2
vfmadd231ps %ymm7, %ymm5, %ymm9
vfmadd231ps %ymm7, %ymm2, %ymm11
vfmadd231ps %ymm2, %ymm6, %ymm15
vfmadd231ps %ymm0, %ymm7, %ymm8
vfmadd231ps %ymm6, %ymm0, %ymm12
vbroadcastss 212(%rdx), %ymm0
{vex3} vmovaps 3328(%rax), %ymm6
vpermilps $177, %ymm3, %ymm7
{vex3} vaddps %ymm4, %ymm3, %ymm2
{vex3} vaddps %ymm6, %ymm0, %ymm5
vaddps %ymm4, %ymm1, %ymm4
vaddps %ymm6, %ymm7, %ymm6
vfmadd231ps %ymm4, %ymm5, %ymm8
{vex3} vmovaps 3360(%rax), %ymm4
vmovaps 3488(%rax), %ymm5
vfmadd231ps %ymm2, %ymm6, %ymm12
{vex3} vaddps %ymm1, %ymm5, %ymm2
vaddps %ymm0, %ymm4, %ymm6
vfmadd231ps %ymm6, %ymm2, %ymm9
vbroadcastss 232(%rdx), %ymm2
vbroadcastss 224(%rdx), %ymm6
vaddps %ymm3, %ymm5, %ymm5
{vex3} vaddps %ymm4, %ymm7, %ymm4
vfmadd231ps %ymm4, %ymm5, %ymm13
{vex3} vmovaps 3648(%rax), %ymm4
vfmadd231ps %ymm2, %ymm4, %ymm14
vfmadd231ps %ymm6, %ymm4, %ymm10
{vex3} vmovaps 3616(%rax), %ymm4
vmovaps 3584(%rax), %ymm5
vfmadd231ps %ymm5, %ymm2, %ymm12
vfmadd231ps %ymm6, %ymm5, %ymm8
{vex3} vmovaps 3680(%rax), %ymm5
vfmadd231ps %ymm6, %ymm4, %ymm9
vfmadd231ps %ymm5, %ymm2, %ymm15
vfmadd231ps %ymm5, %ymm6, %ymm11
vfmadd231ps %ymm2, %ymm4, %ymm13
{vex3} vmovaps 3552(%rax), %ymm2
vmovaps 3520(%rax), %ymm4
{vex3} vaddps %ymm4, %ymm3, %ymm5
{vex3} vmovaps 3392(%rax), %ymm6
vaddps %ymm3, %ymm2, %ymm3
vaddps %ymm1, %ymm4, %ymm4
vaddps %ymm2, %ymm1, %ymm1
{vex3} vaddps %ymm0, %ymm6, %ymm2
{vex3} vaddps %ymm7, %ymm6, %ymm6
vfmadd231ps %ymm5, %ymm6, %ymm14
vmovaps 3424(%rax), %ymm5
vbroadcastss 228(%rdx), %ymm6
vfmadd231ps %ymm2, %ymm4, %ymm10
{vex3} vmovaps 3840(%rax), %ymm2
vmovaps 3744(%rax), %ymm4
{vex3} vaddps %ymm5, %ymm0, %ymm0
{vex3} vaddps %ymm7, %ymm5, %ymm5
{vex3} vmovaps 3808(%rax), %ymm7
vfmadd231ps %ymm1, %ymm0, %ymm11
vfmadd231ps %ymm5, %ymm3, %ymm15
{vex3} vmovaps 3776(%rax), %ymm3
vbroadcastss 236(%rdx), %ymm5
vfmadd231ps %ymm5, %ymm4, %ymm13
vbroadcastss 252(%rdx), %ymm0
{vex3} vmovaps 3872(%rax), %ymm1
vfmadd231ps %ymm5, %ymm3, %ymm14
vfmadd231ps %ymm6, %ymm3, %ymm10
vfmadd231ps %ymm4, %ymm6, %ymm9
vbroadcastss 248(%rdx), %ymm4
vbroadcastss 244(%rdx), %ymm3
vfmadd231ps %ymm7, %ymm5, %ymm15
vfmadd231ps %ymm7, %ymm6, %ymm11
{vex3} vmovaps 3712(%rax), %ymm7
vfmadd231ps %ymm5, %ymm7, %ymm12
vfmadd231ps %ymm6, %ymm7, %ymm8
vaddps %ymm2, %ymm0, %ymm6
{vex3} vmovaps 3968(%rax), %ymm7
{vex3} vaddps %ymm4, %ymm7, %ymm5
vfmadd231ps %ymm5, %ymm6, %ymm12
vbroadcastss 240(%rdx), %ymm5
vaddps %ymm7, %ymm5, %ymm7
vaddps %ymm1, %ymm0, %ymm6
{vex3} vaddps %ymm2, %ymm3, %ymm2
vfmadd231ps %ymm7, %ymm2, %ymm8
{vex3} vmovaps 4000(%rax), %ymm2
vaddps %ymm2, %ymm5, %ymm7
vaddps %ymm4, %ymm2, %ymm2
vaddps %ymm3, %ymm1, %ymm1
vfmadd231ps %ymm1, %ymm7, %ymm9
vfmadd231ps %ymm6, %ymm2, %ymm13
vmovaps 3904(%rax), %ymm2
vmovaps 4032(%rax), %ymm6
{vex3} vaddps %ymm2, %ymm3, %ymm1
vaddps %ymm5, %ymm6, %ymm7
vfmadd231ps %ymm7, %ymm1, %ymm10
{vex3} vmovaps 4064(%rax), %ymm1
vbroadcastss 260(%rdx), %ymm7  # next turn
vaddps %ymm1, %ymm5, %ymm5
{vex3} vaddps %ymm4, %ymm1, %ymm1
{vex3} vaddps %ymm2, %ymm0, %ymm2
{vex3} vaddps %ymm4, %ymm6, %ymm4
vmovaps 3936(%rax), %ymm6
vaddps %ymm6, %ymm3, %ymm3
vfmadd231ps %ymm3, %ymm5, %ymm11
vbroadcastss 264(%rdx), %ymm3  # next turn
vaddps %ymm6, %ymm0, %ymm0
vfmadd231ps %ymm0, %ymm1, %ymm15
vbroadcastss 268(%rdx), %ymm6  # next turn
vbroadcastss 256(%rdx), %ymm0  # next turn
vfmadd231ps %ymm4, %ymm2, %ymm14

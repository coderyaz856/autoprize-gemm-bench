# strides 128 2048
{vex3} vmovaps 32(%rax), %ymm3
vfmadd231ps %ymm4, %ymm2, %ymm15
vfmadd231ps %ymm7, %ymm0, %ymm8
vfmadd231ps %ymm4, %ymm0, %ymm12
vfmadd231ps %ymm4, %ymm6, %ymm14
{vex3} vmovaps 192(%rax), %ymm6
vfmadd231ps %ymm3, %ymm4, %ymm13
vmovaps 160(%rax), %ymm4
vmovaps 128(%rax), %ymm0
vbroadcastss 28(%rdx), %ymm2
vfmadd231ps %ymm0, %ymm5, %ymm12
vfmadd231ps %ymm3, %ymm7, %ymm9
vpermilps $177, %ymm7, %ymm7
{vex3} vmovaps 256(%rax), %ymm3
vfmadd231ps %ymm4, %ymm7, %ymm9
vfmadd231ps %ymm7, %ymm0, %ymm8
vfmadd231ps %ymm7, %ymm1, %ymm11
vfmadd231ps %ymm5, %ymm6, %ymm14
vfmadd231ps %ymm1, %ymm5, %ymm15
{vex3} vmovaps 384(%rax), %ymm1
vbroadcastss 16(%rdx), %ymm0
vfmadd231ps %ymm4, %ymm5, %ymm13
vbroadcastss 24(%rdx), %ymm4
{vex3} vaddps %ymm1, %ymm0, %ymm5
vfmadd231ps %ymm7, %ymm6, %ymm10
vaddps %ymm4, %ymm1, %ymm1
vaddps %ymm2, %ymm3, %ymm6
vfmadd231ps %ymm1, %ymm6, %ymm12
vbroadcastss 20(%rdx), %ymm1
{vex3} vaddps %ymm1, %ymm3, %ymm3
vmovaps 288(%rax), %ymm6
vaddps %ymm6, %ymm2, %ymm7
{vex3} vaddps %ymm1, %ymm6, %ymm6
vfmadd231ps %ymm3, %ymm5, %ymm8
vmovaps 416(%rax), %ymm3
vaddps %ymm3, %ymm4, %ymm5
vfmadd231ps %ymm5, %ymm7, %ymm13
{vex3} vmovaps 320(%rax), %ymm5
{vex3} vaddps %ymm0, %ymm3, %ymm3
vaddps %ymm5, %ymm2, %ymm7
vfmadd231ps %ymm6, %ymm3, %ymm9
{vex3} vmovaps 448(%rax), %ymm3
{vex3} vaddps %ymm4, %ymm3, %ymm6
vfmadd231ps %ymm6, %ymm7, %ymm14
vmovaps 480(%rax), %ymm6
{vex3} vmovaps 352(%rax), %ymm7
{vex3} vaddps %ymm1, %ymm5, %ymm5
{vex3} vaddps %ymm6, %ymm4, %ymm4
{vex3} vaddps %ymm6, %ymm0, %ymm6
{vex3} vaddps %ymm3, %ymm0, %ymm3
{vex3} vaddps %ymm1, %ymm7, %ymm1
vbroadcastsd 32(%rdx), %ymm0
{vex3} vaddps %ymm2, %ymm7, %ymm2
vfmadd231ps %ymm5, %ymm3, %ymm10
vfmadd231ps %ymm1, %ymm6, %ymm11
vfmadd231ps %ymm2, %ymm4, %ymm15
vmovaps 576(%rax), %ymm1
{vex3} vmovaps 544(%rax), %ymm2
vbroadcastsd 40(%rdx), %ymm3
vfmadd231ps %ymm2, %ymm3, %ymm13
vpermilps $177, %ymm0, %ymm4
vbroadcastss 48(%rdx), %ymm5
vmovaps 512(%rax), %ymm6
vfmadd231ps %ymm3, %ymm6, %ymm12
vfmadd231ps %ymm0, %ymm6, %ymm8
{vex3} vmovaps 672(%rax), %ymm6
vfmadd231ps %ymm1, %ymm0, %ymm10
vfmadd231ps %ymm2, %ymm0, %ymm9
vmovaps 608(%rax), %ymm2
vpermilps $177, %ymm3, %ymm7
vfmadd231ps %ymm1, %ymm3, %ymm14
vfmadd231ps %ymm2, %ymm3, %ymm15
vfmadd231ps %ymm0, %ymm2, %ymm11
vbroadcastss 60(%rdx), %ymm0
{vex3} vmovaps 640(%rax), %ymm2
vbroadcastss 56(%rdx), %ymm3
vfmadd231ps %ymm2, %ymm4, %ymm8
vfmadd231ps %ymm7, %ymm6, %ymm13
vmovaps 896(%rax), %ymm1
vfmadd231ps %ymm4, %ymm6, %ymm9
vfmadd231ps %ymm2, %ymm7, %ymm12
vmovaps 736(%rax), %ymm2
vmovaps 704(%rax), %ymm6
vfmadd231ps %ymm7, %ymm2, %ymm15
vfmadd231ps %ymm6, %ymm4, %ymm10
vfmadd231ps %ymm4, %ymm2, %ymm11
vfmadd231ps %ymm7, %ymm6, %ymm14
vmovaps 768(%rax), %ymm6
vaddps %ymm0, %ymm6, %ymm7
vaddps %ymm1, %ymm3, %ymm2
vbroadcastss 52(%rdx), %ymm4
vaddps %ymm4, %ymm6, %ymm6
vfmadd231ps %ymm7, %ymm2, %ymm12
{vex3} vmovaps 928(%rax), %ymm2
{vex3} vmovaps 800(%rax), %ymm7
{vex3} vaddps %ymm1, %ymm5, %ymm1
vfmadd231ps %ymm6, %ymm1, %ymm8
vaddps %ymm2, %ymm3, %ymm1
vaddps %ymm0, %ymm7, %ymm6
vfmadd231ps %ymm6, %ymm1, %ymm13
{vex3} vmovaps 960(%rax), %ymm1
vaddps %ymm7, %ymm4, %ymm7
vaddps %ymm2, %ymm5, %ymm2
vaddps %ymm1, %ymm5, %ymm6
vfmadd231ps %ymm7, %ymm2, %ymm9
{vex3} vmovaps 832(%rax), %ymm2
{vex3} vaddps %ymm2, %ymm4, %ymm7
vfmadd231ps %ymm6, %ymm7, %ymm10
{vex3} vmovaps 864(%rax), %ymm6
{vex3} vaddps %ymm6, %ymm4, %ymm4
{vex3} vaddps %ymm2, %ymm0, %ymm2
{vex3} vaddps %ymm0, %ymm6, %ymm0
{vex3} vmovaps 992(%rax), %ymm6
{vex3} vmovaps 1152(%rax), %ymm7
{vex3} vaddps %ymm6, %ymm5, %ymm5
vaddps %ymm3, %ymm1, %ymm1
{vex3} vaddps %ymm6, %ymm3, %ymm3
vbroadcastss 76(%rdx), %ymm6
vfmadd231ps %ymm5, %ymm4, %ymm11
vfmadd231ps %ymm1, %ymm2, %ymm14
vbroadcastss 64(%rdx), %ymm1
vbroadcastss 72(%rdx), %ymm2
vfmadd231ps %ymm3, %ymm0, %ymm15
{vex3} vmovaps 1024(%rax), %ymm0
{vex3} vaddps %ymm6, %ymm0, %ymm3
{vex3} vaddps %ymm7, %ymm1, %ymm4
vbroadcastss 68(%rdx), %ymm5
vaddps %ymm0, %ymm5, %ymm0
vfmadd231ps %ymm4, %ymm0, %ymm8
{vex3} vmovaps 1184(%rax), %ymm0
{vex3} vaddps %ymm0, %ymm1, %ymm4
vaddps %ymm7, %ymm2, %ymm7
{vex3} vaddps %ymm0, %ymm2, %ymm0
vfmadd231ps %ymm7, %ymm3, %ymm12
{vex3} vmovaps 1056(%rax), %ymm3
{vex3} vaddps %ymm6, %ymm3, %ymm7
{vex3} vaddps %ymm5, %ymm3, %ymm3
vfmadd231ps %ymm0, %ymm7, %ymm13
vmovaps 1088(%rax), %ymm0
vaddps %ymm6, %ymm0, %ymm7
vfmadd231ps %ymm3, %ymm4, %ymm9
{vex3} vmovaps 1216(%rax), %ymm3
{vex3} vaddps %ymm2, %ymm3, %ymm4
{vex3} vaddps %ymm3, %ymm1, %ymm3
vaddps %ymm0, %ymm5, %ymm0
vfmadd231ps %ymm0, %ymm3, %ymm10
{vex3} vmovaps 1120(%rax), %ymm0
vaddps %ymm0, %ymm6, %ymm6
vfmadd231ps %ymm4, %ymm7, %ymm14
vbroadcastsd 80(%rdx), %ymm4
{vex3} vmovaps 1248(%rax), %ymm7
{vex3} vaddps %ymm5, %ymm0, %ymm0
vbroadcastsd 88(%rdx), %ymm5
{vex3} vmovaps 1312(%rax), %ymm3
vfmadd231ps %ymm4, %ymm3, %ymm9
vfmadd231ps %ymm5, %ymm3, %ymm13
{vex3} vaddps %ymm2, %ymm7, %ymm2
vaddps %ymm1, %ymm7, %ymm1
vfmadd231ps %ymm2, %ymm6, %ymm15
vmovaps 1280(%rax), %ymm2
{vex3} vmovaps 1376(%rax), %ymm6
vfmadd231ps %ymm2, %ymm5, %ymm12
vpermilps $177, %ymm4, %ymm7
{vex3} vmovaps 1344(%rax), %ymm3
vfmadd231ps %ymm5, %ymm3, %ymm14
vfmadd231ps %ymm4, %ymm6, %ymm11
vfmadd231ps %ymm2, %ymm4, %ymm8
vfmadd231ps %ymm3, %ymm4, %ymm10
vfmadd231ps %ymm1, %ymm0, %ymm11
vbroadcastss 104(%rdx), %ymm0
vmovaps 1440(%rax), %ymm1
{vex3} vmovaps 1568(%rax), %ymm3
{vex3} vmovaps 1504(%rax), %ymm4
vfmadd231ps %ymm5, %ymm6, %ymm15
{vex3} vmovaps 1536(%rax), %ymm6
{vex3} vmovaps 1408(%rax), %ymm2
vfmadd231ps %ymm7, %ymm1, %ymm9
vpermilps $177, %ymm5, %ymm5
vfmadd231ps %ymm2, %ymm7, %ymm8
vfmadd231ps %ymm2, %ymm5, %ymm12
vbroadcastss 100(%rdx), %ymm2
vfmadd231ps %ymm1, %ymm5, %ymm13
vmovaps 1472(%rax), %ymm1
vfmadd231ps %ymm7, %ymm1, %ymm10
vfmadd231ps %ymm7, %ymm4, %ymm11
vfmadd231ps %ymm5, %ymm1, %ymm14
vaddps %ymm6, %ymm2, %ymm1
vbroadcastss 108(%rdx), %ymm7
vfmadd231ps %ymm4, %ymm5, %ymm15
vaddps %ymm6, %ymm7, %ymm6
vmovaps 1664(%rax), %ymm4
vaddps %ymm4, %ymm0, %ymm5
vfmadd231ps %ymm6, %ymm5, %ymm12
vbroadcastss 96(%rdx), %ymm5
{vex3} vaddps %ymm5, %ymm4, %ymm4
vaddps %ymm3, %ymm2, %ymm6
vfmadd231ps %ymm4, %ymm1, %ymm8
{vex3} vmovaps 1696(%rax), %ymm1
{vex3} vaddps %ymm0, %ymm1, %ymm4
vaddps %ymm1, %ymm5, %ymm1
vaddps %ymm7, %ymm3, %ymm3
vfmadd231ps %ymm4, %ymm3, %ymm13
{vex3} vmovaps 1600(%rax), %ymm3
{vex3} vmovaps 1728(%rax), %ymm4
vfmadd231ps %ymm6, %ymm1, %ymm9
vaddps %ymm4, %ymm5, %ymm1
vaddps %ymm0, %ymm4, %ymm4
vaddps %ymm3, %ymm2, %ymm6
vfmadd231ps %ymm1, %ymm6, %ymm10
vmovaps 1760(%rax), %ymm1
vaddps %ymm7, %ymm3, %ymm3
vbroadcastss 120(%rdx), %ymm6
{vex3} vaddps %ymm5, %ymm1, %ymm5
vfmadd231ps %ymm4, %ymm3, %ymm14
vmovaps 1632(%rax), %ymm3
vmovaps 1792(%rax), %ymm4
{vex3} vaddps %ymm2, %ymm3, %ymm2
vfmadd231ps %ymm2, %ymm5, %ymm11
vbroadcastss 124(%rdx), %ymm2
vaddps %ymm7, %ymm3, %ymm3
vmovaps 1920(%rax), %ymm7
vaddps %ymm0, %ymm1, %ymm0
vbroadcastss 112(%rdx), %ymm1
{vex3} vaddps %ymm4, %ymm2, %ymm5
vfmadd231ps %ymm3, %ymm0, %ymm15
{vex3} vaddps %ymm7, %ymm6, %ymm0
vfmadd231ps %ymm0, %ymm5, %ymm12
{vex3} vmovaps 1952(%rax), %ymm0
vaddps %ymm0, %ymm6, %ymm5
vbroadcastss 116(%rdx), %ymm3
{vex3} vaddps %ymm3, %ymm4, %ymm4
{vex3} vaddps %ymm1, %ymm7, %ymm7
vfmadd231ps %ymm7, %ymm4, %ymm8
{vex3} vmovaps 1824(%rax), %ymm4
{vex3} vaddps %ymm4, %ymm2, %ymm7
vaddps %ymm3, %ymm4, %ymm4
{vex3} vaddps %ymm0, %ymm1, %ymm0
vfmadd231ps %ymm4, %ymm0, %ymm9
vmovaps 1984(%rax), %ymm0
{vex3} vaddps %ymm0, %ymm6, %ymm4
vfmadd231ps %ymm7, %ymm5, %ymm13
{vex3} vmovaps 1856(%rax), %ymm5
vaddps %ymm5, %ymm2, %ymm7
{vex3} vaddps %ymm5, %ymm3, %ymm5
vfmadd231ps %ymm4, %ymm7, %ymm14
vmovaps 2016(%rax), %ymm4
vaddps %ymm0, %ymm1, %ymm0
{vex3} vaddps %ymm4, %ymm6, %ymm6
vbroadcastsd 128(%rdx), %ymm7  # next turn
vfmadd231ps %ymm0, %ymm5, %ymm10
{vex3} vmovaps 1888(%rax), %ymm0
vaddps %ymm3, %ymm0, %ymm3
{vex3} vaddps %ymm2, %ymm0, %ymm0
vmovaps 2144(%rax), %ymm2  # next turn
vaddps %ymm1, %ymm4, %ymm1
vbroadcastsd 136(%rdx), %ymm4  # next turn
vpermilps $177, %ymm4, %ymm5
vfmadd231ps %ymm0, %ymm6, %ymm15
{vex3} vmovaps 2048(%rax), %ymm0  # next turn
vmovaps 2112(%rax), %ymm6  # next turn
vfmadd231ps %ymm6, %ymm7, %ymm10
vfmadd231ps %ymm7, %ymm2, %ymm11
vfmadd231ps %ymm1, %ymm3, %ymm11
{vex3} vmovaps 2272(%rax), %ymm1  # next turn

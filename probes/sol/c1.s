# strides 128 2048
{vex3} vaddps %ymm1, %ymm6, %ymm2
vaddps %ymm5, %ymm1, %ymm1
{vex3} vaddps %ymm0, %ymm7, %ymm4
{vex3} vaddps %ymm0, %ymm3, %ymm0
vfmadd231ps %ymm2, %ymm0, %ymm9
{vex3} vmovaps 448(%rax), %ymm0
vaddps %ymm0, %ymm5, %ymm2
vfmadd231ps %ymm1, %ymm4, %ymm13
{vex3} vmovaps 320(%rax), %ymm1
vaddps %ymm3, %ymm1, %ymm4
vaddps %ymm0, %ymm6, %ymm0
vfmadd231ps %ymm4, %ymm0, %ymm10
vaddps %ymm7, %ymm1, %ymm1
vbroadcastss 44(%rdx), %ymm0
vmovaps 352(%rax), %ymm4
vfmadd231ps %ymm1, %ymm2, %ymm14
vmovaps 480(%rax), %ymm1
{vex3} vaddps %ymm4, %ymm3, %ymm3
{vex3} vmovaps 640(%rax), %ymm2
vaddps %ymm1, %ymm5, %ymm5
{vex3} vaddps %ymm6, %ymm1, %ymm1
{vex3} vmovaps 512(%rax), %ymm6
vfmadd231ps %ymm1, %ymm3, %ymm11
vbroadcastss 40(%rdx), %ymm1
vaddps %ymm4, %ymm7, %ymm4
vaddps %ymm2, %ymm1, %ymm7
vfmadd231ps %ymm4, %ymm5, %ymm15
vbroadcastss 32(%rdx), %ymm4
vaddps %ymm4, %ymm2, %ymm2
{vex3} vaddps %ymm0, %ymm6, %ymm5
vbroadcastss 36(%rdx), %ymm3
vaddps %ymm3, %ymm6, %ymm6
vfmadd231ps %ymm6, %ymm2, %ymm8
vfmadd231ps %ymm7, %ymm5, %ymm12
{vex3} vmovaps 672(%rax), %ymm5
vmovaps 544(%rax), %ymm7
vaddps %ymm7, %ymm3, %ymm2
vaddps %ymm4, %ymm5, %ymm6
vaddps %ymm7, %ymm0, %ymm7
{vex3} vaddps %ymm1, %ymm5, %ymm5
vfmadd231ps %ymm7, %ymm5, %ymm13
vfmadd231ps %ymm2, %ymm6, %ymm9
vmovaps 704(%rax), %ymm2
{vex3} vmovaps 576(%rax), %ymm6
vaddps %ymm4, %ymm2, %ymm5
vaddps %ymm3, %ymm6, %ymm7
vfmadd231ps %ymm7, %ymm5, %ymm10
{vex3} vmovaps 608(%rax), %ymm5
vaddps %ymm0, %ymm5, %ymm7
vaddps %ymm0, %ymm6, %ymm0
{vex3} vaddps %ymm2, %ymm1, %ymm2
vmovaps 736(%rax), %ymm6
{vex3} vaddps %ymm4, %ymm6, %ymm4
vaddps %ymm5, %ymm3, %ymm3
vbroadcastsd 48(%rdx), %ymm5
vaddps %ymm1, %ymm6, %ymm1
vfmadd231ps %ymm3, %ymm4, %ymm11
{vex3} vmovaps 864(%rax), %ymm3
vbroadcastsd 56(%rdx), %ymm4
vfmadd231ps %ymm4, %ymm3, %ymm15
vfmadd231ps %ymm7, %ymm1, %ymm15
{vex3} vmovaps 832(%rax), %ymm1
vmovaps 768(%rax), %ymm7
vmovaps 800(%rax), %ymm6
vfmadd231ps %ymm0, %ymm2, %ymm14
vfmadd231ps %ymm6, %ymm4, %ymm13
vfmadd231ps %ymm4, %ymm1, %ymm14
vfmadd231ps %ymm4, %ymm7, %ymm12
vmovaps 896(%rax), %ymm0
vfmadd231ps %ymm5, %ymm6, %ymm9
vfmadd231ps %ymm5, %ymm7, %ymm8
vmovaps 928(%rax), %ymm7
{vex3} vmovaps 992(%rax), %ymm6
vpermilps $177, %ymm4, %ymm4
vfmadd231ps %ymm4, %ymm6, %ymm15
vfmadd231ps %ymm5, %ymm3, %ymm11
vbroadcastss 68(%rdx), %ymm3
vfmadd231ps %ymm5, %ymm1, %ymm10
vpermilps $177, %ymm5, %ymm5
{vex3} vmovaps 1152(%rax), %ymm1
vfmadd231ps %ymm0, %ymm4, %ymm12
vfmadd231ps %ymm5, %ymm0, %ymm8
vbroadcastss 72(%rdx), %ymm0
{vex3} vmovaps 960(%rax), %ymm2
vfmadd231ps %ymm5, %ymm2, %ymm10
vfmadd231ps %ymm5, %ymm7, %ymm9
vfmadd231ps %ymm4, %ymm7, %ymm13
vbroadcastss 64(%rdx), %ymm7
vfmadd231ps %ymm2, %ymm4, %ymm14
{vex3} vaddps %ymm0, %ymm1, %ymm2
{vex3} vmovaps 1024(%rax), %ymm4
vfmadd231ps %ymm6, %ymm5, %ymm11
vaddps %ymm4, %ymm3, %ymm5
vaddps %ymm1, %ymm7, %ymm1
vfmadd231ps %ymm5, %ymm1, %ymm8
{vex3} vmovaps 1184(%rax), %ymm1
vbroadcastss 76(%rdx), %ymm5
{vex3} vaddps %ymm4, %ymm5, %ymm4
vmovaps 1056(%rax), %ymm6
vfmadd231ps %ymm4, %ymm2, %ymm12
vaddps %ymm6, %ymm3, %ymm2
{vex3} vaddps %ymm1, %ymm7, %ymm4
{vex3} vaddps %ymm0, %ymm1, %ymm1
vfmadd231ps %ymm4, %ymm2, %ymm9
vaddps %ymm5, %ymm6, %ymm6
{vex3} vmovaps 1088(%rax), %ymm2
{vex3} vmovaps 1216(%rax), %ymm4
vfmadd231ps %ymm6, %ymm1, %ymm13
vaddps %ymm2, %ymm3, %ymm1
vaddps %ymm7, %ymm4, %ymm6
vfmadd231ps %ymm6, %ymm1, %ymm10
vmovaps 1120(%rax), %ymm1
{vex3} vmovaps 1248(%rax), %ymm6
vaddps %ymm4, %ymm0, %ymm4
{vex3} vaddps %ymm7, %ymm6, %ymm7
vaddps %ymm1, %ymm3, %ymm3
vaddps %ymm6, %ymm0, %ymm6
vfmadd231ps %ymm3, %ymm7, %ymm11
vbroadcastss 80(%rdx), %ymm0
{vex3} vaddps %ymm5, %ymm1, %ymm1
vfmadd231ps %ymm1, %ymm6, %ymm15
vmovaps 1280(%rax), %ymm1
{vex3} vaddps %ymm2, %ymm5, %ymm5
vbroadcastss 92(%rdx), %ymm2
vfmadd231ps %ymm4, %ymm5, %ymm14
vbroadcastss 88(%rdx), %ymm3
vbroadcastss 84(%rdx), %ymm4
{vex3} vaddps %ymm2, %ymm1, %ymm5
vmovaps 1408(%rax), %ymm6
{vex3} vaddps %ymm0, %ymm6, %ymm7
{vex3} vaddps %ymm3, %ymm6, %ymm6
vfmadd231ps %ymm5, %ymm6, %ymm12
{vex3} vmovaps 1312(%rax), %ymm5
vaddps %ymm1, %ymm4, %ymm1
{vex3} vmovaps 1440(%rax), %ymm6
vfmadd231ps %ymm7, %ymm1, %ymm8
{vex3} vaddps %ymm5, %ymm2, %ymm1
vaddps %ymm6, %ymm3, %ymm7
vfmadd231ps %ymm7, %ymm1, %ymm13
vaddps %ymm5, %ymm4, %ymm5
{vex3} vaddps %ymm6, %ymm0, %ymm6
{vex3} vmovaps 1344(%rax), %ymm1
vfmadd231ps %ymm6, %ymm5, %ymm9
{vex3} vmovaps 1472(%rax), %ymm5
{vex3} vaddps %ymm5, %ymm0, %ymm6
{vex3} vaddps %ymm2, %ymm1, %ymm7
{vex3} vaddps %ymm1, %ymm4, %ymm1
vfmadd231ps %ymm6, %ymm1, %ymm10
{vex3} vmovaps 1376(%rax), %ymm1
vaddps %ymm5, %ymm3, %ymm5
vfmadd231ps %ymm5, %ymm7, %ymm14
vmovaps 1504(%rax), %ymm5
vaddps %ymm1, %ymm4, %ymm4
vbroadcastsd 96(%rdx), %ymm7
vaddps %ymm0, %ymm5, %ymm0
vfmadd231ps %ymm4, %ymm0, %ymm11
{vex3} vmovaps 1568(%rax), %ymm0
vaddps %ymm1, %ymm2, %ymm1
vfmadd231ps %ymm7, %ymm0, %ymm9
vmovaps 1632(%rax), %ymm2
vbroadcastsd 104(%rdx), %ymm4
vaddps %ymm3, %ymm5, %ymm3
{vex3} vmovaps 1536(%rax), %ymm5
vfmadd231ps %ymm4, %ymm2, %ymm15
vfmadd231ps %ymm5, %ymm7, %ymm8
vfmadd231ps %ymm4, %ymm0, %ymm13
vfmadd231ps %ymm3, %ymm1, %ymm15
vmovaps 1600(%rax), %ymm1
vfmadd231ps %ymm4, %ymm1, %ymm14
vpermilps $177, %ymm4, %ymm3
vfmadd231ps %ymm7, %ymm2, %ymm11
vmovaps 1760(%rax), %ymm2
vfmadd231ps %ymm5, %ymm4, %ymm12
vmovaps 1696(%rax), %ymm4
{vex3} vmovaps 1728(%rax), %ymm5
vpermilps $177, %ymm7, %ymm0
vfmadd231ps %ymm3, %ymm4, %ymm13
vfmadd231ps %ymm0, %ymm5, %ymm10
{vex3} vmovaps 1664(%rax), %ymm6
vfmadd231ps %ymm2, %ymm3, %ymm15
vfmadd231ps %ymm1, %ymm7, %ymm10
vfmadd231ps %ymm6, %ymm3, %ymm12
vbroadcastss 112(%rdx), %ymm1
vfmadd231ps %ymm6, %ymm0, %ymm8
vmovaps 1920(%rax), %ymm6
vfmadd231ps %ymm0, %ymm2, %ymm11
vbroadcastss 120(%rdx), %ymm2
vfmadd231ps %ymm4, %ymm0, %ymm9
vbroadcastss 124(%rdx), %ymm0
{vex3} vmovaps 1792(%rax), %ymm4
vaddps %ymm6, %ymm1, %ymm7
{vex3} vaddps %ymm2, %ymm6, %ymm6
vfmadd231ps %ymm5, %ymm3, %ymm14
vaddps %ymm4, %ymm0, %ymm3
vfmadd231ps %ymm3, %ymm6, %ymm12
vbroadcastss 116(%rdx), %ymm3
{vex3} vaddps %ymm4, %ymm3, %ymm4
vfmadd231ps %ymm7, %ymm4, %ymm8
vmovaps 1952(%rax), %ymm4
{vex3} vaddps %ymm1, %ymm4, %ymm7
vmovaps 1824(%rax), %ymm6
vaddps %ymm4, %ymm2, %ymm4
{vex3} vaddps %ymm6, %ymm3, %ymm5
vaddps %ymm0, %ymm6, %ymm6
vfmadd231ps %ymm5, %ymm7, %ymm9
vfmadd231ps %ymm4, %ymm6, %ymm13
{vex3} vmovaps 1984(%rax), %ymm4
vmovaps 1856(%rax), %ymm6
vaddps %ymm2, %ymm4, %ymm5
vaddps %ymm0, %ymm6, %ymm7
{vex3} vaddps %ymm6, %ymm3, %ymm6
vfmadd231ps %ymm7, %ymm5, %ymm14
{vex3} vmovaps 2016(%rax), %ymm5
{vex3} vaddps %ymm4, %ymm1, %ymm4
vfmadd231ps %ymm4, %ymm6, %ymm10
{vex3} vmovaps 1888(%rax), %ymm4
{vex3} vaddps %ymm3, %ymm4, %ymm3
{vex3} vaddps %ymm5, %ymm1, %ymm1
vaddps %ymm0, %ymm4, %ymm0
vbroadcastsd 128(%rdx), %ymm4  # next turn
{vex3} vmovaps 2176(%rax), %ymm6  # next turn
{vex3} vmovaps 2144(%rax), %ymm7  # next turn
{vex3} vaddps %ymm5, %ymm2, %ymm2
{vex3} vmovaps 2208(%rax), %ymm5  # next turn
vfmadd231ps %ymm3, %ymm1, %ymm11
vfmadd231ps %ymm2, %ymm0, %ymm15
vmovaps 2080(%rax), %ymm0  # next turn
{vex3} vmovaps 2048(%rax), %ymm2  # next turn
vfmadd231ps %ymm4, %ymm2, %ymm8
vfmadd231ps %ymm4, %ymm7, %ymm11
{vex3} vmovaps 2112(%rax), %ymm1  # next turn
vbroadcastsd 136(%rdx), %ymm3  # next turn
vfmadd231ps %ymm3, %ymm7, %ymm15
vfmadd231ps %ymm3, %ymm1, %ymm14
vfmadd231ps %ymm4, %ymm1, %ymm10
vfmadd231ps %ymm2, %ymm3, %ymm12
vfmadd231ps %ymm3, %ymm0, %ymm13
{vex3} vmovaps 2432(%rax), %ymm2  # next turn
vpermilps $177, %ymm3, %ymm3
vpermilps $177, %ymm4, %ymm1
vfmadd231ps %ymm6, %ymm3, %ymm12
vfmadd231ps %ymm6, %ymm1, %ymm8
vbroadcastss 144(%rdx), %ymm6  # next turn
vfmadd231ps %ymm1, %ymm5, %ymm9
vfmadd231ps %ymm0, %ymm4, %ymm9
vmovaps 2240(%rax), %ymm0  # next turn
vmovaps 2304(%rax), %ymm4  # next turn
vfmadd231ps %ymm5, %ymm3, %ymm13
{vex3} vmovaps 2272(%rax), %ymm5  # next turn
vfmadd231ps %ymm0, %ymm1, %ymm10
vfmadd231ps %ymm0, %ymm3, %ymm14
vfmadd231ps %ymm3, %ymm5, %ymm15
vbroadcastss 148(%rdx), %ymm3  # next turn
vmovaps 2336(%rax), %ymm0  # next turn
vfmadd231ps %ymm1, %ymm5, %ymm11
vaddps %ymm2, %ymm6, %ymm1
vaddps %ymm3, %ymm4, %ymm5
vbroadcastss 156(%rdx), %ymm7  # next turn
vaddps %ymm7, %ymm4, %ymm4
vfmadd231ps %ymm1, %ymm5, %ymm8
{vex3} vmovaps 2464(%rax), %ymm1  # next turn
vbroadcastss 152(%rdx), %ymm5  # next turn
{vex3} vaddps %ymm2, %ymm5, %ymm2
vfmadd231ps %ymm4, %ymm2, %ymm12

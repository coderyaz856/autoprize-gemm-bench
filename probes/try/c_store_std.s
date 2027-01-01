# strides 128 2048
vmovaps 0(%rax), %ymm101
vmovaps 128(%rax), %ymm102
vaddps %ymm258, %ymm102, %ymm103
vaddps %ymm252, %ymm101, %ymm104
vaddps %ymm260, %ymm101, %ymm105
vaddps %ymm259, %ymm102, %ymm106
vfmadd231ps %ymm103, %ymm104, %ymm12
vmovaps 32(%rax), %ymm107
vmovaps 160(%rax), %ymm108
vfmadd231ps %ymm106, %ymm105, %ymm8
vaddps %ymm259, %ymm108, %ymm109
vaddps %ymm260, %ymm107, %ymm110
vfmadd231ps %ymm109, %ymm110, %ymm9
vaddps %ymm258, %ymm108, %ymm111
vbroadcastss 16(%rdx), %ymm112
vbroadcastss 24(%rdx), %ymm113
vaddps %ymm252, %ymm107, %ymm114
vfmadd231ps %ymm111, %ymm114, %ymm13
vmovaps 320(%rax), %ymm115
vfmadd231ps %ymm112, %ymm115, %ymm10
vfmadd231ps %ymm113, %ymm115, %ymm14
vmovaps 352(%rax), %ymm116
vfmadd231ps %ymm112, %ymm116, %ymm11
vfmadd231ps %ymm113, %ymm116, %ymm15
vmovaps 256(%rax), %ymm117
vfmadd231ps %ymm112, %ymm117, %ymm8
vfmadd231ps %ymm113, %ymm117, %ymm12
vmovaps 288(%rax), %ymm118
vfmadd231ps %ymm112, %ymm118, %ymm9
vfmadd231ps %ymm113, %ymm118, %ymm13
vmovaps 64(%rax), %ymm119
vaddps %ymm252, %ymm119, %ymm120
vaddps %ymm260, %ymm119, %ymm121
vmovaps 192(%rax), %ymm122
vaddps %ymm258, %ymm122, %ymm123
vaddps %ymm259, %ymm122, %ymm124
vfmadd231ps %ymm123, %ymm120, %ymm14
vmovaps 96(%rax), %ymm125
vmovaps 224(%rax), %ymm126
vaddps %ymm259, %ymm126, %ymm127
vaddps %ymm258, %ymm126, %ymm128
vfmadd231ps %ymm124, %ymm121, %ymm10
vbroadcastss 20(%rdx), %ymm129
vaddps %ymm252, %ymm125, %ymm130
vaddps %ymm260, %ymm125, %ymm131
vbroadcastss 44(%rdx), %ymm132
vfmadd231ps %ymm127, %ymm131, %ymm11
vfmadd231ps %ymm128, %ymm130, %ymm15
vmovaps 384(%rax), %ymm133
vbroadcastss 28(%rdx), %ymm134
vmovaps 448(%rax), %ymm135
vmovaps 480(%rax), %ymm136
vmovaps 416(%rax), %ymm137
vfmadd231ps %ymm134, %ymm133, %ymm12
vfmadd231ps %ymm129, %ymm133, %ymm8
vfmadd231ps %ymm129, %ymm137, %ymm9
vfmadd231ps %ymm134, %ymm137, %ymm13
vbroadcastss 40(%rdx), %ymm138
vfmadd231ps %ymm129, %ymm135, %ymm10
vfmadd231ps %ymm134, %ymm135, %ymm14
vbroadcastss 32(%rdx), %ymm139
vfmadd231ps %ymm129, %ymm136, %ymm11
vfmadd231ps %ymm134, %ymm136, %ymm15
vbroadcastss 36(%rdx), %ymm140
vmovaps 512(%rax), %ymm141
vmovaps 640(%rax), %ymm142
vaddps %ymm138, %ymm142, %ymm143
vaddps %ymm132, %ymm141, %ymm144
vaddps %ymm140, %ymm141, %ymm145
vaddps %ymm139, %ymm142, %ymm146
vfmadd231ps %ymm143, %ymm144, %ymm12
vmovaps 544(%rax), %ymm147
vmovaps 672(%rax), %ymm148
vfmadd231ps %ymm146, %ymm145, %ymm8
vaddps %ymm139, %ymm148, %ymm149
vaddps %ymm140, %ymm147, %ymm150
vfmadd231ps %ymm149, %ymm150, %ymm9
vaddps %ymm138, %ymm148, %ymm151
vbroadcastss 48(%rdx), %ymm152
vbroadcastss 56(%rdx), %ymm153
vaddps %ymm132, %ymm147, %ymm154
vfmadd231ps %ymm151, %ymm154, %ymm13
vmovaps 832(%rax), %ymm155
vfmadd231ps %ymm152, %ymm155, %ymm10
vfmadd231ps %ymm153, %ymm155, %ymm14
vmovaps 864(%rax), %ymm156
vfmadd231ps %ymm152, %ymm156, %ymm11
vfmadd231ps %ymm153, %ymm156, %ymm15
vmovaps 768(%rax), %ymm157
vfmadd231ps %ymm152, %ymm157, %ymm8
vfmadd231ps %ymm153, %ymm157, %ymm12
vmovaps 800(%rax), %ymm158
vfmadd231ps %ymm152, %ymm158, %ymm9
vfmadd231ps %ymm153, %ymm158, %ymm13
vmovaps 576(%rax), %ymm159
vaddps %ymm132, %ymm159, %ymm160
vaddps %ymm140, %ymm159, %ymm161
vmovaps 704(%rax), %ymm162
vaddps %ymm138, %ymm162, %ymm163
vaddps %ymm139, %ymm162, %ymm164
vfmadd231ps %ymm163, %ymm160, %ymm14
vmovaps 608(%rax), %ymm165
vmovaps 736(%rax), %ymm166
vaddps %ymm139, %ymm166, %ymm167
vaddps %ymm138, %ymm166, %ymm168
vfmadd231ps %ymm164, %ymm161, %ymm10
vbroadcastss 52(%rdx), %ymm169
vaddps %ymm132, %ymm165, %ymm170
vaddps %ymm140, %ymm165, %ymm171
vbroadcastss 76(%rdx), %ymm172
vfmadd231ps %ymm167, %ymm171, %ymm11
vfmadd231ps %ymm168, %ymm170, %ymm15
vmovaps 896(%rax), %ymm173
vbroadcastss 60(%rdx), %ymm174
vmovaps 960(%rax), %ymm175
vmovaps 992(%rax), %ymm176
vmovaps 928(%rax), %ymm177
vfmadd231ps %ymm174, %ymm173, %ymm12
vfmadd231ps %ymm169, %ymm173, %ymm8
vfmadd231ps %ymm169, %ymm177, %ymm9
vfmadd231ps %ymm174, %ymm177, %ymm13
vbroadcastss 72(%rdx), %ymm178
vfmadd231ps %ymm169, %ymm175, %ymm10
vfmadd231ps %ymm174, %ymm175, %ymm14
vbroadcastss 64(%rdx), %ymm179
vfmadd231ps %ymm169, %ymm176, %ymm11
vfmadd231ps %ymm174, %ymm176, %ymm15
vbroadcastss 68(%rdx), %ymm180
vmovaps 1024(%rax), %ymm181
vmovaps 1152(%rax), %ymm182
vaddps %ymm178, %ymm182, %ymm183
vaddps %ymm172, %ymm181, %ymm184
vaddps %ymm180, %ymm181, %ymm185
vaddps %ymm179, %ymm182, %ymm186
vfmadd231ps %ymm183, %ymm184, %ymm12
vmovaps 1056(%rax), %ymm187
vmovaps 1184(%rax), %ymm188
vfmadd231ps %ymm186, %ymm185, %ymm8
vaddps %ymm179, %ymm188, %ymm189
vaddps %ymm180, %ymm187, %ymm190
vfmadd231ps %ymm189, %ymm190, %ymm9
vaddps %ymm178, %ymm188, %ymm191
vbroadcastss 80(%rdx), %ymm192
vbroadcastss 88(%rdx), %ymm193
vaddps %ymm172, %ymm187, %ymm194
vfmadd231ps %ymm191, %ymm194, %ymm13
vmovaps 1344(%rax), %ymm195
vfmadd231ps %ymm192, %ymm195, %ymm10
vfmadd231ps %ymm193, %ymm195, %ymm14
vmovaps 1376(%rax), %ymm196
vfmadd231ps %ymm192, %ymm196, %ymm11
vfmadd231ps %ymm193, %ymm196, %ymm15
vmovaps 1280(%rax), %ymm197
vfmadd231ps %ymm192, %ymm197, %ymm8
vfmadd231ps %ymm193, %ymm197, %ymm12
vmovaps 1312(%rax), %ymm198
vfmadd231ps %ymm192, %ymm198, %ymm9
vfmadd231ps %ymm193, %ymm198, %ymm13
vmovaps 1088(%rax), %ymm199
vaddps %ymm172, %ymm199, %ymm200
vaddps %ymm180, %ymm199, %ymm201
vmovaps 1216(%rax), %ymm202
vaddps %ymm178, %ymm202, %ymm203
vaddps %ymm179, %ymm202, %ymm204
vfmadd231ps %ymm203, %ymm200, %ymm14
vmovaps 1120(%rax), %ymm205
vmovaps 1248(%rax), %ymm206
vaddps %ymm179, %ymm206, %ymm207
vaddps %ymm178, %ymm206, %ymm208
vfmadd231ps %ymm204, %ymm201, %ymm10
vbroadcastss 84(%rdx), %ymm209
vaddps %ymm172, %ymm205, %ymm210
vaddps %ymm180, %ymm205, %ymm211
vbroadcastss 108(%rdx), %ymm212
vfmadd231ps %ymm207, %ymm211, %ymm11
vfmadd231ps %ymm208, %ymm210, %ymm15
vmovaps 1408(%rax), %ymm213
vbroadcastss 92(%rdx), %ymm214
vmovaps 1472(%rax), %ymm215
vmovaps 1504(%rax), %ymm216
vmovaps 1440(%rax), %ymm217
vfmadd231ps %ymm214, %ymm213, %ymm12
vfmadd231ps %ymm209, %ymm213, %ymm8
vfmadd231ps %ymm209, %ymm217, %ymm9
vfmadd231ps %ymm214, %ymm217, %ymm13
vbroadcastss 104(%rdx), %ymm218
vfmadd231ps %ymm209, %ymm215, %ymm10
vfmadd231ps %ymm214, %ymm215, %ymm14
vbroadcastss 96(%rdx), %ymm219
vfmadd231ps %ymm209, %ymm216, %ymm11
vfmadd231ps %ymm214, %ymm216, %ymm15
vbroadcastss 100(%rdx), %ymm220
vmovaps 1536(%rax), %ymm221
vmovaps 1664(%rax), %ymm222
vaddps %ymm218, %ymm222, %ymm223
vaddps %ymm212, %ymm221, %ymm224
vaddps %ymm220, %ymm221, %ymm225
vaddps %ymm219, %ymm222, %ymm226
vfmadd231ps %ymm223, %ymm224, %ymm12
vmovaps 1568(%rax), %ymm227
vmovaps 1696(%rax), %ymm228
vfmadd231ps %ymm226, %ymm225, %ymm8
vaddps %ymm219, %ymm228, %ymm229
vaddps %ymm220, %ymm227, %ymm230
vfmadd231ps %ymm229, %ymm230, %ymm9
vaddps %ymm218, %ymm228, %ymm231
vbroadcastss 112(%rdx), %ymm232
vbroadcastss 120(%rdx), %ymm233
vaddps %ymm212, %ymm227, %ymm234
vfmadd231ps %ymm231, %ymm234, %ymm13
vmovaps 1856(%rax), %ymm235
vfmadd231ps %ymm232, %ymm235, %ymm10
vfmadd231ps %ymm233, %ymm235, %ymm14
vmovaps 1888(%rax), %ymm236
vfmadd231ps %ymm232, %ymm236, %ymm11
vfmadd231ps %ymm233, %ymm236, %ymm15
vmovaps 1792(%rax), %ymm237
vfmadd231ps %ymm232, %ymm237, %ymm8
vfmadd231ps %ymm233, %ymm237, %ymm12
vmovaps 1824(%rax), %ymm238
vfmadd231ps %ymm232, %ymm238, %ymm9
vfmadd231ps %ymm233, %ymm238, %ymm13
vmovaps 1600(%rax), %ymm239
vaddps %ymm212, %ymm239, %ymm240
vaddps %ymm220, %ymm239, %ymm241
vmovaps 1728(%rax), %ymm242
vaddps %ymm218, %ymm242, %ymm243
vaddps %ymm219, %ymm242, %ymm244
vfmadd231ps %ymm243, %ymm240, %ymm14
vmovaps 1632(%rax), %ymm245
vmovaps 1760(%rax), %ymm246
vaddps %ymm219, %ymm246, %ymm247
vaddps %ymm218, %ymm246, %ymm248
vfmadd231ps %ymm244, %ymm241, %ymm10
vbroadcastss 116(%rdx), %ymm249
vaddps %ymm212, %ymm245, %ymm250
vaddps %ymm220, %ymm245, %ymm251
vbroadcastss 140(%rdx), %ymm252
vfmadd231ps %ymm247, %ymm251, %ymm11
vfmadd231ps %ymm248, %ymm250, %ymm15
vmovaps 1920(%rax), %ymm253
vbroadcastss 124(%rdx), %ymm254
vmovaps 1984(%rax), %ymm255
vmovaps 2016(%rax), %ymm256
vmovaps 1952(%rax), %ymm257
vfmadd231ps %ymm254, %ymm253, %ymm12
vfmadd231ps %ymm249, %ymm253, %ymm8
vfmadd231ps %ymm249, %ymm257, %ymm9
vfmadd231ps %ymm254, %ymm257, %ymm13
vbroadcastss 136(%rdx), %ymm258
vfmadd231ps %ymm249, %ymm255, %ymm10
vfmadd231ps %ymm254, %ymm255, %ymm14
vbroadcastss 128(%rdx), %ymm259
vfmadd231ps %ymm249, %ymm256, %ymm11
vfmadd231ps %ymm254, %ymm256, %ymm15
vbroadcastss 132(%rdx), %ymm260

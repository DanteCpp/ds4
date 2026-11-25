get_sr r0, sr80
device_load 0, i32, xy, r2_r3, u0_u1, 0, unsigned
device_load 0, i32, xy, r4_r5, u0_u1, 2, unsigned
device_load 0, i32, x, r6, u0_u1, 40, unsigned
wait 0
imadd r7, r6, 4, 0
imadd r9, r0, 4, 0
mov_imm r8, 0, 0
mov_imm r1, 0, 0
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r14_r15_r16_r17, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r18_r19_r20_r21, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r22_r23_r24_r25, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r26_r27_r28_r29, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r30_r31_r32_r33, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r34_r35_r36_r37, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 0, i32, xyzw, r38_r39_r40_r41, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
device_load 1, i32, xyzw, r42_r43_r44_r45, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r46_r47_r48_r49, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r50_r51_r52_r53, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r54_r55_r56_r57, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r58_r59_r60_r61, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r62_r63_r64_r65, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r66_r67_r68_r69, r4_r5, r9, unsigned
iadd r9, r9, r7
device_load 1, i32, xyzw, r70_r71_r72_r73, r4_r5, r9, unsigned
iadd r9, r9, r7
wait 0
fadd32 r8, r8, r10
fadd32 r8, r8, r11
fadd32 r8, r8, r12
fadd32 r8, r8, r13
fadd32 r8, r8, r14
fadd32 r8, r8, r15
fadd32 r8, r8, r16
fadd32 r8, r8, r17
fadd32 r8, r8, r18
fadd32 r8, r8, r19
fadd32 r8, r8, r20
fadd32 r8, r8, r21
fadd32 r8, r8, r22
fadd32 r8, r8, r23
fadd32 r8, r8, r24
fadd32 r8, r8, r25
fadd32 r8, r8, r26
fadd32 r8, r8, r27
fadd32 r8, r8, r28
fadd32 r8, r8, r29
fadd32 r8, r8, r30
fadd32 r8, r8, r31
fadd32 r8, r8, r32
fadd32 r8, r8, r33
fadd32 r8, r8, r34
fadd32 r8, r8, r35
fadd32 r8, r8, r36
fadd32 r8, r8, r37
fadd32 r8, r8, r38
fadd32 r8, r8, r39
fadd32 r8, r8, r40
fadd32 r8, r8, r41
wait 1
fadd32 r1, r1, r42
fadd32 r1, r1, r43
fadd32 r1, r1, r44
fadd32 r1, r1, r45
fadd32 r1, r1, r46
fadd32 r1, r1, r47
fadd32 r1, r1, r48
fadd32 r1, r1, r49
fadd32 r1, r1, r50
fadd32 r1, r1, r51
fadd32 r1, r1, r52
fadd32 r1, r1, r53
fadd32 r1, r1, r54
fadd32 r1, r1, r55
fadd32 r1, r1, r56
fadd32 r1, r1, r57
fadd32 r1, r1, r58
fadd32 r1, r1, r59
fadd32 r1, r1, r60
fadd32 r1, r1, r61
fadd32 r1, r1, r62
fadd32 r1, r1, r63
fadd32 r1, r1, r64
fadd32 r1, r1, r65
fadd32 r1, r1, r66
fadd32 r1, r1, r67
fadd32 r1, r1, r68
fadd32 r1, r1, r69
fadd32 r1, r1, r70
fadd32 r1, r1, r71
fadd32 r1, r1, r72
fadd32 r1, r1, r73
fadd32 r8, r8, r1
device_store 0, i32, x, r8, r2_r3, r0, unsigned, lsl 0, 0
wait 0
stop

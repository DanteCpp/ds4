; Lower-bound AGX sketches (applegpu mnemonics). Not assembled; counting aid only.
; ---------------- IQ2_XXS, one row, one 32-weight sub-block, one matrix -------
; LDS: grid as fp16 (256 x 8 x 2 B = 4 KB), sign masks as packed fp16 sign bits
; (128 x 8 x 2 B = 2 KB). x[0..31] already in r8..r39 (fp32, shared by 4 rows x gate/up).
  device_load  i16, xyzw, q0l_q0h_q1l_q1h, wptr, 0        ; 8 B qs (66-B blocks => 2-B aligned)
  device_load  i16, x,    dh, dptr, 0                       ; block scale d (once per 8 parts)
  wait 0                                                    ; ONE wait for 4 rows x 2 mats in flight
; per 8-weight group k=0..3  (18 insns / 8 weights)
  bfeil  gi, q0, 8*k, mask 0xff        ; grid index
  iadd   ga, u_grid, gi, lsl 4
  threadgroup_load i32, xyzw, g0_g1_g2_g3, ga, 0             ; 8 fp16 grid values
  bfeil  si, q1, 7*k, mask 0x7f        ; sign index
  iadd   sa, u_sign, si, lsl 4
  threadgroup_load i32, xyzw, m0_m1_m2_m3, sa, 0             ; 8 fp16 sign masks
  xor g0,g0,m0 ; xor g1,g1,m1 ; xor g2,g2,m2 ; xor g3,g3,m3  ; 2 weights per xor
  fmadd32 s, g0l, x0, s ; fmadd32 s, g0h, x1, s ; ... (8x, fp16 src converted free)
; scale: (aux>>28)+0.5, *d, acc += s*scale    (~5 insns per 32 weights)
  bfeil t, q1, 28, mask 0xf ; convert u32_to_f t,t ; fadd32 t,t,0.5 ; fmul32 t,t,dh ; fmadd32 acc,s,t,acc
; total ~ 2 + 4*18 + 5 + 1 ptr = ~80 insns / 32 weights = 2.5/weight
; compiler (pinned disasm fp_moe_gate 0x464-0x14c0): 564 insns / 64 weights + 78/4 x-load share = ~9.1/weight
; ---------------- Q2_K, one row, one lane (32 weights = 4 planes x 8) ----------
  device_load i16, xyzw, q0l_q0h_q1l_q1h, w16, 0   ; 4 ushort qs
  device_load i32, xy,   sc0_sc1, w, 0             ; sc[0..7] (84-B blocks => 4-B aligned)
  device_load i16, xy,   d_m, w80, 0
  wait 0
; per pair of weights (option A, needs fp16-denormal source support verified):
  and   t, q01, 0x00030003            ; two 2-bit fields as fp16 denormals q*2^-24
  fmadd32 a0, tl, xA, a0 ; fmadd32 a0, th, xB, a0  ; 2^-24 folded into scale
;   => 1.5 insns/weight ; option B (safe): bfeil/and + convert u32_to_f + fmadd = 3/weight
; scales/min combine ~24 insns; x + sy (32 loads-worth + 28 fadd) shared by 4 rows => ~9/row
; total ~86 (A) .. ~134 (B) insns / 32 weights vs compiler 279 (fp_moe_down 0x102-0x866)

get_sr r0, sr80
device_load 0, i32, x, r1, u0_u1, r0, unsigned
wait 0
device_store 0, i32, x, r1, u2_u3, r0, unsigned, lsl 0, 0
wait 0
stop

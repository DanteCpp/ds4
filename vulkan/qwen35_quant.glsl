layout(buffer_reference,std430,buffer_reference_align=1) readonly buffer Bytes { uint8_t b[]; };
layout(buffer_reference,std430,buffer_reference_align=4) buffer F { float v[]; };
layout(buffer_reference,std430,buffer_reference_align=16) buffer V { vec4 v[]; };
layout(buffer_reference,std430,buffer_reference_align=2) readonly buffer Packed { u8vec4 b[]; };
layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer Tokens { uint id[]; };
layout(push_constant) uniform Args {
    uint64_t weights, input_data, result;
    uint cols, rows, count, add;
    uint64_t ids;
} p;

uint byteAt(Bytes w, uint i) { return uint(w.b[i]); }
float halfAt(Bytes w, uint i) {
    return unpackHalf2x16(byteAt(w,i) | (byteAt(w,i+1)<<8)).x;
}
// Q4_K and Q5_K have a 16-byte aligned header. Load it in one vector
// and unpack two adjacent scales and minimums together.
layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer Header { uvec4 data; };
vec4 scales(uvec4 header, uint group) {
    uvec3 words=header.yzw >> (16*(group&1));
    uvec2 pair=words.xy & 0x3f3fu;
    if(group>=2) {
        uvec2 lo=uvec2(words.z,words.z>>4) & 0x0f0fu;
        pair=lo | ((words.xy>>2) & 0x3030u);
    }
    return vec4(pair & 255u,(pair>>8) & 255u);
}
// Consecutive lanes cover 32 columns of a quantization group. The high
// nibble covers the next 32. Q6_K stores the two groups 32 bytes apart.
void unpack8(uint64_t ptr,uint group,uint lane,out vec4 low,out vec4 high) {
    Bytes w=Bytes(ptr);
    Packed packed=Packed(ptr);
    if(TYPE==8) {
        // Eight Q8_0 blocks form the same 256-column tile as a K block.
        uint64_t base=ptr+68ul*group;
        low=vec4(ivec4(uvec4(Packed(base+2ul).b[lane])^128u)-128)*halfAt(Bytes(base),0);
        high=vec4(ivec4(uvec4(Packed(base+36ul).b[lane])^128u)-128)*halfAt(Bytes(base),34);
    } else if(TYPE==14) {
        uint off=group>>1, part=group&1;
        uvec4 hi=uvec4(packed.b[32+off*8+lane])>>(4*part);
        uint lo=off*16+lane;
        uvec4 a=((uvec4(packed.b[lo])>>(4*part))&15) | ((hi&3)<<4);
        uvec4 b=((uvec4(packed.b[lo+8])>>(4*part))&15) | (((hi>>2)&3)<<4);
        uint s=192+4*group+lane/4;
        float d=halfAt(w,208);
        low=(vec4(a)-32.0)*(float(int(byteAt(w,s)^128u)-128)*d);
        high=(vec4(b)-32.0)*(float(int(byteAt(w,s+2)^128u)-128)*d);
    } else {
        uvec4 q=uvec4(packed.b[(TYPE==13 ? 12u : 4u)+8*group+lane]);
        uvec4 a=q&15, b=q>>4;
        if(TYPE==13) {
            uvec4 hi=uvec4(packed.b[4+lane])>>(2*group);
            a|=(hi&1)<<4;
            b|=((hi>>1)&1)<<4;
        }
        uvec4 header=Header(ptr).data;
        vec4 sm=scales(header,group)*unpackHalf2x16(header.x).xyxy;
        low=vec4(a)*sm.x-sm.y;
        high=vec4(b)*sm.z-sm.w;
    }
}

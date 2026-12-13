#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(buffer_reference,std430,buffer_reference_align=1) readonly buffer Bytes { uint8_t b[]; };
layout(buffer_reference,std430,buffer_reference_align=2) readonly buffer U16 { uint16_t v[]; };
layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer U32 { uint v[]; };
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
    uvec3 words=header.yzw >> (16u*(group&1u));
    uvec2 lo_pair=words.xy & 0x3f3fu;
    uvec2 hi_pair=(uvec2(words.z,words.z>>4u) & 0x0f0fu) | ((words.xy>>2u) & 0x3030u);
    uvec2 pair=(group>=2u) ? hi_pair : lo_pair;
    return vec4(pair & 255u,(pair>>8u) & 255u);
}
// Consecutive lanes cover 32 columns of a quantization group. The high
// nibble covers the next 32. Q6_K stores the two groups 32 bytes apart.
void unpack8(uint64_t ptr,uint group,uint lane,out vec4 low,out vec4 high) {
    if(TYPE==8) {
        // Eight Q8_0 blocks form the same 256-column tile as a K block.
        uint64_t base=ptr+68ul*group;
        U16 u0=U16(base), u1=U16(base+34ul);
        uint w0=uint(u0.v[1u+2u*lane])|(uint(u0.v[2u+2u*lane])<<16u);
        uint w1=uint(u1.v[1u+2u*lane])|(uint(u1.v[2u+2u*lane])<<16u);
        low=vec4(bitfieldExtract(int(w0),0,8),bitfieldExtract(int(w0),8,8),
                 bitfieldExtract(int(w0),16,8),bitfieldExtract(int(w0),24,8))*unpackHalf2x16(uint(u0.v[0])).x;
        high=vec4(bitfieldExtract(int(w1),0,8),bitfieldExtract(int(w1),8,8),
                  bitfieldExtract(int(w1),16,8),bitfieldExtract(int(w1),24,8))*unpackHalf2x16(uint(u1.v[0])).x;
    } else if(TYPE==14) {
        U16 u16=U16(ptr);
        uint off=group>>1u, part=group&1u, sh=4u*part;
        uint hi_i=(32u+off*8u+lane)*2u;
        uint lo_i=(off*16u+lane)*2u;
        uint hw=(uint(u16.v[hi_i])|(uint(u16.v[hi_i+1u])<<16u))>>sh;
        uint l0=(uint(u16.v[lo_i])|(uint(u16.v[lo_i+1u])<<16u))>>sh;
        uint l1=(uint(u16.v[lo_i+16u])|(uint(u16.v[lo_i+17u])<<16u))>>sh;
        uvec4 a=(uvec4(l0,l0>>8u,l0>>16u,l0>>24u)&15u)|((uvec4(hw,hw>>8u,hw>>16u,hw>>24u)&3u)<<4u);
        uvec4 b=(uvec4(l1,l1>>8u,l1>>16u,l1>>24u)&15u)|((uvec4(hw>>2u,hw>>10u,hw>>18u,hw>>26u)&3u)<<4u);
        int sbit=int((lane>>2u)*8u);
        int sc0=bitfieldExtract(int(uint(u16.v[96u+2u*group])),sbit,8);
        int sc1=bitfieldExtract(int(uint(u16.v[97u+2u*group])),sbit,8);
        float d=unpackHalf2x16(uint(u16.v[104u])).x;
        low=(vec4(a)-32.0)*(float(sc0)*d);
        high=(vec4(b)-32.0)*(float(sc1)*d);
    } else if(TYPE==15) {
        // 224-byte 16-byte-aligned Q6_K (same 210 bytes padded by 14 bytes on resident upload).
        U32 u32=U32(ptr);
        uint off=group>>1u, part=group&1u, sh=4u*part;
        uint hw=u32.v[32u+off*8u+lane]>>sh;
        uint lo=off*16u+lane;
        uint l0=u32.v[lo]>>sh, l1=u32.v[lo+8u]>>sh;
        uvec4 a=(uvec4(l0,l0>>8u,l0>>16u,l0>>24u)&15u)|((uvec4(hw,hw>>8u,hw>>16u,hw>>24u)&3u)<<4u);
        uvec4 b=(uvec4(l1,l1>>8u,l1>>16u,l1>>24u)&15u)|((uvec4(hw>>2u,hw>>10u,hw>>18u,hw>>26u)&3u)<<4u);
        uint sw=u32.v[48u+group];
        int sbit=int((lane>>2u)*8u);
        int sc0=bitfieldExtract(int(sw),sbit,8);
        int sc1=bitfieldExtract(int(sw),sbit+16,8);
        float d=unpackHalf2x16(uint(U16(ptr).v[104u])).x;
        low=(vec4(a)-32.0)*(float(sc0)*d);
        high=(vec4(b)-32.0)*(float(sc1)*d);
    } else {
        U32 u32=U32(ptr);
        uint qw=u32.v[(TYPE==13 ? 12u : 4u)+8u*group+lane];
        uvec4 a=uvec4(qw,qw>>8u,qw>>16u,qw>>24u)&15u;
        uvec4 b=uvec4(qw>>4u,qw>>12u,qw>>20u,qw>>28u)&15u;
        if(TYPE==13) {
            uint hw=u32.v[4u+lane]>>(2u*group);
            a|=(uvec4(hw,hw>>8u,hw>>16u,hw>>24u)&1u)<<4u;
            b|=(uvec4(hw>>1u,hw>>9u,hw>>17u,hw>>25u)&1u)<<4u;
        }
        uvec4 header=Header(ptr).data;
        vec4 sm=scales(header,group)*unpackHalf2x16(header.x).xyxy;
        low=vec4(a)*sm.x-sm.y;
        high=vec4(b)*sm.z-sm.w;
    }
}

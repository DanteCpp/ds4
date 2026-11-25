/* Native compute kernels; OpenCL C is only the offline source language. */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#pragma OPENCL FP_CONTRACT ON
#define KERNEL __attribute__((reqd_work_group_size(32,1,1))) kernel void
typedef struct { ulong p[20]; uint n[12]; float f[8]; uint map[32*3]; } Args;
#define P(i) ((global float *)a->p[i])
#define H(i) ((global half *)a->p[i])
#define I(i) ((global int *)a->p[i])
#define U(i) ((global uint *)a->p[i])
#define ID ((uint)get_global_id(0))
#define GROUP_KERNEL(n) __attribute__((reqd_work_group_size(n,1,1))) kernel void

/* Storage-format rounding is part of the attention/KV contract. Mesa may
 * fold a register-only f32->f16->f32 cast under its default math policy.
 * Integer rounding keeps this boundary explicit without marking all ALU exact. */
static float storage_half(float x) {
    uint u=as_uint(x),v=u&0x7fffffffu,e=v>>23,sign=u&0x80000000u;
    if(e>=143)return as_float(sign|0x7f800000u|((e==255&&(v&0x7fffffu))?0x400000u:0));
    if(e>=113) {
        v=(v+0xfffu+((v>>13)&1u))&0xffffe000u;
        return as_float(sign|(v>=0x47800000u?0x7f800000u:v));
    }
    if(e<102)return as_float(sign);
    uint shift=126-e,m=(v&0x7fffffu)|0x800000u;
    uint rounded=(m+((1u<<(shift-1))-1u)+((m>>shift)&1u))>>shift;
    return copysign((float)rounded*0x1p-24f,x);
}
static float4 storage_half4(float4 x) {
    return (float4)(storage_half(x.x),storage_half(x.y),storage_half(x.z),storage_half(x.w));
}

static float precise_rcp(float x) {
    float r=1.0f/x;
    return fma(r,fma(-x,r,1.0f),r);
}
static float precise_div(float x,float y) {
    float r=precise_rcp(y),q=x*r;
    return fma(fma(-q,y,x),r,q);
}
static float precise_sqrt(float x) {
    float r=sqrt(x);
    return fma(fma(-r,r,x),0.5f*precise_rcp(r),r);
}
/* Match the default Metal math policy for inference transcendental ops. */
static float model_exp(float x) { return exp(x); }

KERNEL fill(global Args *a) { uint i=ID;if(i<a->n[0])P(0)[i]=a->f[0]; }
KERNEL copy(global Args *a) { uint i=ID;if(i<a->n[0])P(0)[i]=P(1)[i]; }
KERNEL add(global Args *a) { uint i=ID;if(i<a->n[0])P(0)[i]+=P(1)[i]; }
KERNEL embed(global Args *a) { uint i=ID;if(i<16384)P(0)[i]=convert_float(H(1)[i%4096]); }
/* Match Metal's min(n/4,1024) virtual lanes on 256 physical threads,
 * including the 32-partial reduction tree for the HC projections. */
#define RMS_KERNEL __attribute__((reqd_work_group_size(256,1,1))) kernel void
static float metal_rms_inv(global float *x,uint n,float eps,local float *sh) {
    uint tid=get_local_id(0),lane=tid%32,sg=tid/32;
    uint threads=min(n/4,1024u),groups=(threads+31)/32;
    if(!sg)sh[lane]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint slice=0;slice<(threads+255)/256;slice++) {
        uint vt=tid+slice*256;float sum=0;
        for(uint j=vt*4;vt<threads&&j<n;j+=threads*4){float4 v=vload4(0,x+j);sum+=dot(v,v);}
        sum=sub_group_reduce_add(sum);
        if(!lane&&sg+slice*8<groups)sh[sg+slice*8]=sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum=sub_group_reduce_add(sh[lane]);
    return 1.0f/sqrt(sum/(float)n+eps);
}
RMS_KERNEL rms(global Args *a) {
    local float sh[32];
    uint r=get_group_id(0),tid=get_local_id(0),n=a->n[0];
    global float *x=P(1)+r*n,*y=P(0)+r*n;
    float inv=metal_rms_inv(x,n,a->f[0],sh);
    for(uint j=tid*4;j<n;j+=256*4) {
        float4 v=vload4(0,x+j)*inv;
        if(a->p[2])v*=a->n[2]==1?convert_float4(vload4(0,H(2)+j)):vload4(0,P(2)+j);
        vstore4(v,0,y+j);
    }
}
static void quant_impl(global Args *a,bool packed) {
    uint b=ID/32,lane=ID%32,n=a->n[0];if(b>=a->n[1])return;
    global float *x=P(1)+b*n,*y=P(0)+b*n;
    float am=0;uint first=0xffffffffu;
    for(uint j=lane;j<n;j+=32)if(fabs(x[j])>am){am=fabs(x[j]);first=j;}
    float peak=sub_group_reduce_max(am);
    first=sub_group_reduce_min(am==peak?first:0xffffffffu);
    am=peak;float mx=first<n?x[first]:0;
    float kinv=am==0?0:precise_div(-127.0f,mx);
    float d=n==32?am*(1.0f/127.0f):mx*(-1.0f/127.0f);
    float inv=n==32?(am==0?0:precise_div(127.0f,am)):kinv;
    if(!lane)P(2)[b]=d;
    for(uint j=lane;j<n;j+=32) {
        int q=clamp(convert_int_rte(x[j]*inv),-128,127);
        if(packed)((global char*)a->p[0])[b*n+j]=(char)q;else y[j]=(float)q;
    }
}
KERNEL quant(global Args *a) {quant_impl(a,false);}
KERNEL quant_pack(global Args *a) {quant_impl(a,true);}
KERNEL mat_small(global Args *a) {
    /* A full SIMD group cooperatively loads each row, preserving all eight
     * reference FMA chains. Small HC projections now occupy 24 groups instead
     * of six, and every load fetches contiguous weight/activation values. */
    uint lane=ID%32,r=ID/32,n=a->n[0];if(r>=a->n[1])return;
    float s=0;
    for(uint j=0;j<n;j+=32) {
        float w=a->n[2]==1?convert_float(H(1)[(ulong)r*n+j+lane]):P(1)[(ulong)r*n+j+lane];
        float x=P(2)[j+lane];
        for(uint k=0;k<4;k++)s=fma(sub_group_shuffle(w,(lane&7)+k*8),sub_group_shuffle(x,(lane&7)+k*8),s);
    }
    s+=sub_group_shuffle_xor(s,4);s+=sub_group_shuffle_xor(s,1);s+=sub_group_shuffle_xor(s,2);
    if(!lane)P(0)[r]=s;
}
static void hc_sinkhorn(global float *s,global float *m,global float *scale,global float *base) {
    for(uint j=0;j<4;j++){s[j]=1.0f/(1.0f+model_exp(-(m[j]*scale[0]+base[j])))+1e-6f;s[4+j]=2.0f/(1.0f+model_exp(-(m[4+j]*scale[1]+base[4+j])));}
    for(uint dst=0;dst<4;dst++) {
        float mx=-1e30f,sum=0;
        for(uint src=0;src<4;src++){uint j=8+dst*4+src;s[j]=m[j]*scale[2]+base[j];mx=fmax(mx,s[j]);}
        for(uint src=0;src<4;src++){uint j=8+dst*4+src;s[j]=model_exp(s[j]-mx);sum+=s[j];}
        for(uint src=0;src<4;src++)s[8+dst*4+src]=s[8+dst*4+src]/sum+1e-6f;
    }
    for(uint iter=0;iter<20;iter++) {
        if(iter)for(uint dst=0;dst<4;dst++){float sum=0;for(uint src=0;src<4;src++)sum+=s[8+dst*4+src];for(uint src=0;src<4;src++)s[8+dst*4+src]/=(sum+1e-6f);}
        for(uint src=0;src<4;src++){float sum=0;for(uint dst=0;dst<4;dst++)sum+=s[8+dst*4+src];for(uint dst=0;dst<4;dst++)s[8+dst*4+src]/=(sum+1e-6f);}
    }
}
KERNEL hc_split(global Args *a) {if(!ID)hc_sinkhorn(P(0),P(1),P(2),P(3));}
KERNEL hc_pre(global Args *a) { uint j=ID;if(j>=4096)return;float v=0;for(uint h=0;h<4;h++)v=fma(P(1)[h*4096+j],P(2)[h],v);P(0)[j]=v; }
KERNEL hc_post(global Args *a) {
    uint i=ID;if(i>=16384)return;uint dst=i/4096,j=i%4096;
    float v=P(1)[j]*P(3)[4+dst];
    for(uint src=0;src<4;src++)v=fma(P(3)[8+dst+src*4],P(2)[src*4096+j],v);
    P(0)[i]=v;
}
KERNEL moe_hc_post(global Args *a) {
    uint i=ID;if(i>=16384)return;uint dst=i/4096,j=i%4096;
    float sum=0;for(uint e=0;e<6;e++)sum+=P(1)[e*4096+j];sum+=P(4)[j];
    if(!dst)P(5)[j]=sum;
    float v=sum*P(3)[4+dst];
    for(uint src=0;src<4;src++)v=fma(P(3)[8+dst+src*4],P(2)[src*4096+j],v);
    P(0)[i]=v;
}
KERNEL hc_head(global Args *a) {
    uint j=ID;if(j>=4096)return;float v=0;
    for(uint h=0;h<4;h++){float z=P(2)[h]*P(3)[0]+P(4)[h];float g=1.0f/(1.0f+model_exp(-z))+a->f[0];v=fma(P(1)[h*4096+j],g,v);}
    P(0)[j]=v;
}
KERNEL swiglu(global Args *a) {
    uint j=ID;if(j>=a->n[0])return;float g=P(1)[j],u=P(2)[j],c=a->f[0];
    if(c>1e-6f){g=fmin(g,c);u=clamp(u,-c,c);}
    float e=model_exp(g>=0?-g:g),sig=g>=0?1.0f/(1.0f+e):e/(1.0f+e);
    P(0)[j]=(g*u)*(a->p[3]?P(3)[a->n[1]]:1.0f)*sig;
}
/* Four output rows per SIMD group. Lane partitions retain the CPU/native
 * reference FMA chains while removing all global partial-product traffic.
 * The paired form shares activation loads and fuses SwiGLU and route weight. */
static float eight_sum_q8(float x) {
    x+=sub_group_shuffle_xor(x,4);
    x+=sub_group_shuffle_xor(x,1);
    return x+sub_group_shuffle_xor(x,2);
}
static float eight_iq2_sum(float x) {
    uint base=(ID%32)&~7u;
    float even=sub_group_shuffle(x,base)+sub_group_shuffle(x,base+2);
    even+=sub_group_shuffle(x,base+4);even+=sub_group_shuffle(x,base+6);
    float odd=sub_group_shuffle(x,base+1)+sub_group_shuffle(x,base+3);
    odd+=sub_group_shuffle(x,base+5);odd+=sub_group_shuffle(x,base+7);
    return even+odd;
}
static float pair_activation(float g,float u,global Args *a) {
    float c=a->f[0];if(c>1e-6f){g=fmin(g,c);u=clamp(u,-c,c);}
    float e=model_exp(g>=0?-g:g),sig=g>=0?1.0f/(1.0f+e):e/(1.0f+e);
    return (g*u)*(a->p[7]?P(7)[a->n[2]]:1.0f)*sig;
}
static int dot_i4(int4 a,int4 b) {
    int4 p=a*b;return(p.x+p.y)+(p.z+p.w);
}
static void mat_q8_impl(global Args *a,bool pair,bool grouped) {
    uint r=ID/8,lane=ID%8,n=a->n[0],nb=n/32;
    uint group=grouped?r/a->n[1]:0,row=grouped?r%a->n[1]:r,rows=a->n[1]*(grouped?a->n[2]:1);
    global char *x=(global char*)a->p[2]+group*n;
    global float *scales=P(3)+group*nb;
    global uchar *g=(global uchar*)(grouped?a->p[4+group]:a->p[1])+(ulong)row*nb*34;
    global uchar *u=(global uchar*)a->p[6]+(ulong)r*nb*34;
    float sg=0,su=0;
    for(uint b=lane/4;r<rows&&b<nb;b+=2) {
        uint j=(lane%4)*4;
        int4 x0=convert_int4(vload4(0,x+b*32+j));
        int4 x1=convert_int4(vload4(0,x+b*32+j+16));
        int dg=dot_i4(convert_int4(vload4(0,(global char*)g+b*34+2+j)),x0)
              +dot_i4(convert_int4(vload4(0,(global char*)g+b*34+18+j)),x1);
        int du=0;
        if(pair)du=dot_i4(convert_int4(vload4(0,(global char*)u+b*34+2+j)),x0)
                  +dot_i4(convert_int4(vload4(0,(global char*)u+b*34+18+j)),x1);
        float scale=scales[b];
        sg=fma((float)dg,convert_float(*(global half*)(g+b*34))*scale,sg);
        if(pair)su=fma((float)du,convert_float(*(global half*)(u+b*34))*scale,su);
    }
    sg=eight_sum_q8(sg);if(pair)su=eight_sum_q8(su);
    if(!lane&&r<rows)P(0)[r]=pair?pair_activation(sg,su,a):sg;
}
KERNEL mat_q8(global Args *a) {mat_q8_impl(a,false,false);}
KERNEL pair_q8(global Args *a) {mat_q8_impl(a,true,false);}
KERNEL group_q8(global Args *a) {mat_q8_impl(a,false,true);}
static float iq2_part(global uchar *w,global char *x,global char *grid,uint lane) {
    global uchar *p=w+2+lane*8;
    uint aux=(uint)p[4]|((uint)p[5]<<8)|((uint)p[6]<<16)|((uint)p[7]<<24);
    int dot=0;
    for(uint k=0;k<4;k++) {
        /* A 256 KiB signed-grid table replaces per-value sign decoding. */
        global char *q=grid+((uint)p[k]*128+((aux>>(7*k))&127))*8;
        global char *v=x+lane*32+k*8;
        dot+=dot_i4(convert_int4(vload4(0,q)),convert_int4(vload4(0,v)));
        dot+=dot_i4(convert_int4(vload4(0,q+4)),convert_int4(vload4(0,v+4)));
    }
    return (float)dot*(0.5f+(float)(aux>>28));
}
static void mat_iq2_impl(global Args *a,bool pair) {
    uint r=ID/8,lane=ID%8,n=a->n[0],nb=n/256;
    global uchar *g=(global uchar*)a->p[1]+(ulong)r*nb*66;
    global uchar *u=(global uchar*)a->p[6]+(ulong)r*nb*66;
    global char *grid=(global char*)a->p[4];
    float sg=0,su=0;
    /* All lanes participate even in the final partially occupied row group. */
    for(uint b=0;b<nb;b++) {
        float dg=0,du=0;
        if(r<a->n[1]) {
            dg=iq2_part(g+b*66,(global char*)a->p[2]+b*256,grid,lane);
            if(pair)du=iq2_part(u+b*66,(global char*)a->p[2]+b*256,grid,lane);
        }
        dg=eight_iq2_sum(dg);if(pair)du=eight_iq2_sum(du);
        if(r<a->n[1]) {
            float scale=P(3)[b];
            sg=fma(dg,convert_float(*(global half*)(g+b*66))*scale,sg);
            if(pair)su=fma(du,convert_float(*(global half*)(u+b*66))*scale,su);
        }
    }
    if(!lane&&r<a->n[1])P(0)[r]=pair?pair_activation(sg*.25f,su*.25f,a):sg*.25f;
}
KERNEL mat_iq2(global Args *a) {mat_iq2_impl(a,false);}
KERNEL pair_iq2(global Args *a) {mat_iq2_impl(a,true);}
KERNEL mat_q2(global Args *a) {
    uint r=ID/8,lane=ID%8,n=a->n[0],nb=n/256;float sum=0;
    global uchar *w=(global uchar*)a->p[1]+(ulong)r*nb*84;
    for(uint b=0;b<nb;b++) {
        int dot=0,mins=0;
        if(r<a->n[1])for(uint part=0;part<2;part++) {
            uint sc=w[b*84+lane*2+part];
            global uchar *q=w+b*84+16+(lane/4)*32+part*16;
            global char *x=(global char*)a->p[2]+b*256+lane*32+part*16;
            for(uint k=0;k<16;k+=4) {
                int4 xv=convert_int4(vload4(0,x+k));
                int4 qv=convert_int4((vload4(0,q+k)>>((lane%4)*2))&(uchar4)(3));
                dot+=(int)(sc&15)*dot_i4(qv,xv);
                mins+=(int)(sc>>4)*((xv.x+xv.y)+(xv.z+xv.w));
            }
        }
        for(uint d=1;d<8;d*=2){dot+=sub_group_shuffle_xor(dot,d);mins+=sub_group_shuffle_xor(mins,d);}
        if(r<a->n[1]) {
            float d=convert_float(*(global half*)(w+b*84+80));
            float m=convert_float(*(global half*)(w+b*84+82));
            sum=fma(P(3)[b],fma(-m,(float)mins,d*(float)dot),sum);
        }
    }
    if(!lane&&r<a->n[1])P(0)[r]=sum;
}
KERNEL route(global Args *a) {
    uint lane=ID%32;global float *prob=P(1),*w=P(2);global int *ids=I(0);
    for(uint i=lane;i<256;i+=32){float z=prob[i];prob[i]=sqrt(z>20?z:z< -20?model_exp(z):log1p(model_exp(z)));}
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
    uint used=0;
    for(uint k=0;k<6;k++) {
        int best=-1;
        if(a->p[3])best=I(3)[k];
        else {
            float score=-1e30f;
            for(uint j=0;j<8;j++)if(!(used&(1u<<j))) {
                uint i=lane+32*j;float v=prob[i]+(a->p[4]?P(4)[i]:0);
                if(v>score){score=v;best=i;}
            }
            float peak=sub_group_reduce_max(score);
            best=sub_group_reduce_min(score==peak?best:0x7fffffff);
            if((uint)best%32==lane)used|=1u<<((uint)best/32);
        }
        if(!lane){ids[k]=best;w[k]=prob[best];}
    }
    if(lane)return;
    float sum=0;for(uint k=0;k<6;k++)sum+=w[k];sum=fmax(sum,0x1p-14f);
    for(uint k=0;k<6;k++)w[k]=w[k]/sum*a->f[0];
    /* Hash-routed layers sum their six experts in ID order. */
    if(a->p[3])for(uint i=1;i<6;i++)for(uint j=i;j>0&&ids[j]<ids[j-1];j--){int t=ids[j];ids[j]=ids[j-1];ids[j-1]=t;float f=w[j];w[j]=w[j-1];w[j-1]=f;}
}
/* Cody-Waite reduction avoids native_sin/cos losing phase at long positions.
 * The split pi/2 constants retain more than FP32 precision through FMA. */
static float2 sincos_reduced(float x) {
    int n=convert_int_rte(x*0.63661977236758134f);
    float r=fma(-(float)n,1.57079625129699707031f,x);
    r=fma(-(float)n,7.54978941586159635335e-8f,r);
    r=fma(-(float)n,5.39030252995776476554e-15f,r);
    float z=r*r;
    float sp=fma(z,-2.505210838544172e-8f,2.7557319223985893e-6f);
    sp=fma(z,sp,-1.9841269841269841e-4f);
    sp=fma(z,sp,8.3333333333333332e-3f);
    sp=fma(z,sp,-1.6666666666666666e-1f);
    float sn=fma(r*z,sp,r);
    float cp=fma(z,2.08767569878681e-9f,-2.755731922398589e-7f);
    cp=fma(z,cp,2.48015873015873e-5f);
    cp=fma(z,cp,-1.388888888888889e-3f);
    cp=fma(z,cp,4.1666666666666664e-2f);
    float cs=fma(z*z,cp,fma(-0.5f,z,1.0f));
    uint q=(uint)n&3;
    return q==0?(float2)(sn,cs):q==1?(float2)(cs,-sn):q==2?(float2)(-sn,-cs):(float2)(-cs,sn);
}
RMS_KERNEL rms_rope(global Args *a) {
    local float sh[32];
    uint lane=get_local_id(0),h=get_group_id(0),dim=a->n[0];
    global float *x=P(1)+h*dim,*y=P(0)+h*dim;
    float inv=metal_rms_inv(x,dim,a->f[0],sh);
    for(uint j=lane;j<dim-64;j+=256) {
        float w=a->p[2]?(a->n[3]==1?convert_float(H(2)[j]):P(2)[j]):1.0f;
        y[j]=(x[j]*inv)*w;
    }
    if(lane>=32)return;
    uint j=dim-64+lane*2;
    float w0=a->p[2]?(a->n[3]==1?convert_float(H(2)[j]):P(2)[j]):1.0f;
    float w1=a->p[2]?(a->n[3]==1?convert_float(H(2)[j+1]):P(2)[j+1]):1.0f;
    float x0=(x[j]*inv)*w0,x1=(x[j+1]*inv)*w1,theta=(float)a->n[2];
    for(uint k=0;k<lane;k++)theta*=a->f[1];
    float fs=a->f[2],angle=theta*fs;
    if(fs!=1.0f){float mix=1.0f-clamp(((float)lane-a->f[3])/fmax(0.001f,a->f[4]-a->f[3]),0.0f,1.0f);angle=angle*(1-mix)+theta*mix;}
    float2 sc=sincos_reduced(angle);
    y[j]=x0*sc.y-x1*sc.x;y[j+1]=x0*sc.x+x1*sc.y;
}
KERNEL rope(global Args *a) {
    uint h=ID;if(h>=a->n[0])return;uint dim=a->n[1];
    global float *x=P(0)+h*dim+dim-64;
    float step=a->f[0],fs=a->f[1],theta=(float)a->n[2];
    float low=a->f[2],high=a->f[3];
    for(uint j=0;j<32;j++) {
        float angle=theta*fs;
        if(fs!=1.0f){float mix=1.0f-clamp(((float)j-low)/fmax(0.001f,high-low),0.0f,1.0f);angle=angle*(1-mix)+theta*mix;}
        float2 sc=sincos_reduced(angle);
        float c=sc.y,s=sc.x*(a->n[3]?-1.0f:1.0f),x0=x[j*2],x1=x[j*2+1];
        x[j*2]=x0*c-x1*s;x[j*2+1]=x0*s+x1*c;theta*=step;
    }
}
static float ceil_power2(float x) {
    uint u=as_uint(x),e=(u>>23)&255,m=u&0x7fffff;
    if(e) return as_float((e+(m!=0))<<23);
    uint b=1;while(b<m)b<<=1;return as_float(b);
}
static float e4(uint c) { uint e=c>>3,m=c&7;return e?as_float((e+120u)<<23)*(1.0f+(float)m/8.0f):(float)m*0x1p-9f; }
KERNEL kv_quant(global Args *a) {
    uint b=ID/32,lane=ID%32;if(b>=7)return;global float *x=P(0)+b*64;
    float am=sub_group_reduce_max(fmax(1e-4f,fmax(fabs(x[lane]),fabs(x[lane+32]))));
    float scale=ceil_power2(am/448.0f);
    for(uint j=lane;j<64;j+=32) {
        float v=fmin(fabs(x[j]/scale),448.0f);uint lo=0,hi=126;
        while(lo<hi){uint m=(lo+hi+1)/2;if(e4(m)<=v)lo=m;else hi=m-1;}
        float d=fabs(v-e4(lo));if(lo<126){float nd=fabs(v-e4(lo+1));if(nd<d||(nd==d&&(lo&1)))lo++;}
        x[j]=copysign(e4(lo)*scale,x[j]);
    }
}
KERNEL kv_store(global Args *a) { uint j=ID;if(j<a->n[0])P(0)[j]=storage_half(P(1)[j]); }
static float e2(uint c) { return c<4?(float)c*.5f:c==4?2.0f:c==5?3.0f:c==6?4.0f:6.0f; }
/* One SIMD group per 128-value row: lane holds values 4*lane..4*lane+3.
 * Each butterfly computes the same u+v / u-v as the serial transform, and
 * the 32-value FP4 blocks are 8 lanes, so the result is bit-identical. */
KERNEL index_qat(global Args *a) {
    uint r=ID/32,lane=ID%32;if(r>=a->n[0])return;global float *x=P(0)+r*128;
    float4 v=vload4(lane,x);float e[4]={v.x,v.y,v.z,v.w};
    {float u=e[0],w=e[1];e[0]=u+w;e[1]=u-w;u=e[2];w=e[3];e[2]=u+w;e[3]=u-w;}
    {float u=e[0],w=e[2];e[0]=u+w;e[2]=u-w;u=e[1];w=e[3];e[1]=u+w;e[3]=u-w;}
    for(uint s=4;s<128;s*=2) {
        uint m=s/4;bool upper=(lane&m)!=0;
        for(uint j=0;j<4;j++){float p=sub_group_shuffle_xor(e[j],m);e[j]=upper?p-e[j]:e[j]+p;}
    }
    for(uint j=0;j<4;j++)e[j]*=0.08838834764831845f;
    float am=0x1.8p-124f;for(uint j=0;j<4;j++)am=fmax(am,fabs(e[j]));
    am=fmax(am,sub_group_shuffle_xor(am,1));am=fmax(am,sub_group_shuffle_xor(am,2));am=fmax(am,sub_group_shuffle_xor(am,4));
    float scale=ceil_power2(am/6.0f);
    for(uint j=0;j<4;j++) {
        float q=fmin(fabs(e[j]/scale),6.0f),d=q;uint best=0;
        for(uint k=1;k<8;k++){float nd=fabs(q-e2(k));if(nd<d||(nd==d&&!(k&1)&&(best&1))){d=nd;best=k;}}
        e[j]=copysign(e2(best)*scale,e[j]);
    }
    vstore4((float4)(e[0],e[1],e[2],e[3]),lane,x);
}
KERNEL comp_update(global Args *a) {
    uint j=ID,width=a->n[0];if(j>=width)return;uint row=a->n[1],mod=a->n[2];
    P(0)[row*width+j]=P(2)[j];P(1)[row*width+j]=P(3)[j]+(a->n[3]==1?convert_float(H(4)[mod*width+j]):P(4)[mod*width+j]);
}
KERNEL comp_pool(global Args *a) {
    uint j=ID,dim=a->n[0],ratio=a->n[1],width=dim*(ratio==4?2:1);if(j>=dim)return;
    float mx=-1e30f,den=0,sum=0;
    for(uint r=0;r<ratio;r++){mx=fmax(mx,P(2)[r*width+j]);if(ratio==4)mx=fmax(mx,P(2)[(ratio+r)*width+dim+j]);}
    for(uint r=0;r<ratio;r++){
        float w=model_exp(P(2)[r*width+j]-mx);
        if(ratio==4){float v=model_exp(P(2)[(ratio+r)*width+dim+j]-mx);den+=w+v;sum=fma(w,P(1)[r*width+j],sum);sum=fma(v,P(1)[(ratio+r)*width+dim+j],sum);}
        else {den+=w;sum=fma(w,P(1)[r*width+j],sum);}
    }
    P(0)[j]=den>0?sum/den:0;
}
KERNEL comp_roll(global Args *a) { uint j=ID;if(j<a->n[0]){P(0)[j]=P(0)[a->n[0]+j];P(1)[j]=P(1)[a->n[0]+j];} }
static float dot8(global float *x,global float *y,uint n) {
    uint lane=ID%32;float s=0;
    for(uint j=0;j<n;j+=32) {
        float xv=x[j+lane],yv=y[j+lane];
        for(uint k=0;k<4;k++)s=fma(sub_group_shuffle(xv,(lane&7)+k*8),sub_group_shuffle(yv,(lane&7)+k*8),s);
    }
    s+=sub_group_shuffle_xor(s,4);s+=sub_group_shuffle_xor(s,1);return s+sub_group_shuffle_xor(s,2);
}
KERNEL index_score(global Args *a) {
    uint c=ID/32;if(c>=a->n[0])return;float s=0;
    for(uint h=0;h<64;h++){float d=fmax(0.0f,dot8(P(1)+h*128,P(2)+c*128,128));s=fma(d,P(3)[h]*0.011048543456039806f,s);}
    if(!(ID%32))P(0)[c]=s;
}
/* Top-512 compressed rows by indexer score, ties to the lower row, never
 * choosing scores <= -1e30 or NaN; with fewer valid rows, row 0 is also set
 * (the result of the previous 512-pass serial selection). A radix search over
 * order-preserving keys finds the 512th score, then an index-ordered scan
 * resolves ties. */
static uint select_key(float v) {uint u=as_uint(v);return (u&0x80000000u)?~u:u|0x80000000u;}
static uint wg_sum1024(uint v,local uint *sh) {
    uint s=sub_group_reduce_add(v),lane=get_local_id(0)%32;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!lane)sh[get_local_id(0)/32]=s;
    barrier(CLK_LOCAL_MEM_FENCE);
    return sub_group_reduce_add(sh[lane]);
}
GROUP_KERNEL(1024) index_select(global Args *a) {
    local uint sh[32],scan[32];
    uint tid=get_local_id(0),lane=tid%32,sg=tid/32,n=a->n[0];
    global uint *mask=U(0);global float *score=P(1);
    if(n<=512){for(uint c=tid;c<n;c+=1024)mask[c]=1;return;}
    uint valid=0;
    for(uint c=tid;c<n;c+=1024)valid+=score[c]>-1e30f;
    valid=wg_sum1024(valid,sh);
    if(valid<=512) {
        for(uint c=tid;c<n;c+=1024)mask[c]=score[c]>-1e30f;
        barrier(CLK_GLOBAL_MEM_FENCE);
        if(valid<512&&!tid)mask[0]=1;
        return;
    }
    uint prefix=0;
    for(int bit=31;bit>=0;bit--) {
        uint cand=prefix|(1u<<bit),count=0;
        for(uint c=tid;c<n;c+=1024){float v=score[c];count+=v>-1e30f&&select_key(v)>=cand;}
        if(wg_sum1024(count,sh)>=512)prefix=cand;
    }
    uint greater=0;
    for(uint c=tid;c<n;c+=1024){float v=score[c];greater+=v>-1e30f&&select_key(v)>prefix;}
    uint need=512-wg_sum1024(greater,sh);
    uint chunk=(n+1023)/1024,begin=min(n,tid*chunk),end=min(n,begin+chunk),eq=0;
    for(uint c=begin;c<end;c++){float v=score[c];eq+=v>-1e30f&&select_key(v)==prefix;}
    /* Exclusive prefix sum of eq in thread (= index) order. */
    uint incl=eq;
    for(uint d=1;d<32;d*=2){uint o=sub_group_shuffle_up(incl,d);if(lane>=d)incl+=o;}
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane==31)scan[sg]=incl;
    barrier(CLK_LOCAL_MEM_FENCE);
    uint before=0;for(uint i=0;i<sg;i++)before+=scan[i];
    uint rank=before+incl-eq;
    for(uint c=begin;c<end;c++) {
        float v=score[c];uint k=select_key(v);bool ok=v>-1e30f;
        uint pick=ok&&k>prefix;
        if(ok&&k==prefix){pick=rank<need;rank++;}
        mask[c]=pick;
    }
}
KERNEL attn_score(global Args *a) {
    uint i=ID/32,n=a->n[0]+a->n[1];if(i>=64*n)return;uint h=i/n,r=i%n;
    global float *kv;
    if(r<a->n[0])kv=P(2)+((a->n[2]+r)%a->n[3])*512;
    else {uint c=r-a->n[0];if(a->p[4]&&!U(4)[c]){if(!(ID%32))P(0)[i]=-1e30f;return;}kv=P(3)+c*512;}
    float score=dot8(P(1)+h*512,kv,512)*0.04419417382415922f;
    if(!(ID%32))P(0)[i]=score;
}
KERNEL attn_softmax(global Args *a) {
    uint h=ID,n=a->n[0];if(h>=64)return;global float *s=P(0)+h*n;
    float mx=P(1)[h];for(uint i=0;i<n;i++)mx=fmax(mx,s[i]);float den=model_exp(P(1)[h]-mx);
    for(uint i=0;i<n;i++){s[i]=model_exp(s[i]-mx);den+=s[i];}
    P(2)[h]=1.0f/den;
}
KERNEL attn_value(global Args *a) {
    uint i=ID;if(i>=32768)return;uint h=i/512,d=i%512,n=a->n[0]+a->n[1];float v=0;
    for(uint r=0;r<a->n[0];r++)v=fma(P(1)[h*n+r],P(2)[((a->n[2]+r)%a->n[3])*512+d],v);
    for(uint c=0;c<a->n[1];c++)v=fma(P(1)[h*n+a->n[0]+c],P(3)[c*512+d],v);
    P(0)[i]=v*P(4)[h];
}

KERNEL argmax(global Args *a) {
    uint lane=ID%32,n=a->n[0],first=a->n[1]==1?1:0;
    if(first>=n){if(!lane)I(0)[0]=-1;return;}
    if(isnan(P(1)[first])){if(!lane)I(0)[0]=first;return;}
    int best=0x7fffffff;float value=-INFINITY;
    for(uint i=lane;i<n;i+=32)if(i+1!=a->n[1]) {
        float v=P(1)[i];if(!isnan(v)&&(best==0x7fffffff||v>value)){best=i;value=v;}
    }
    float peak=sub_group_reduce_max(value);
    best=sub_group_reduce_min(value==peak?best:0x7fffffff);
    if(!lane)I(0)[0]=best==0x7fffffff?-1:best;
}
KERNEL sample_init(global Args *a) {
    uint i=ID;if(i>=a->n[1])return;
    float v=i<a->n[0]?P(2)[i]:-INFINITY;
    P(0)[i]=isfinite(v)?v:-INFINITY;I(1)[i]=i;
}
KERNEL sample_sort(global Args *a) {
    uint tid=ID,j=a->n[1],k=a->n[2];if(tid>=a->n[0]/2)return;
    uint i=(tid&(j-1))|((tid&~(j-1))<<1),other=i+j;
    float x=P(0)[i],y=P(0)[other];int ix=I(1)[i],iy=I(1)[other];
    bool greater=x>y||(x==y&&ix<iy);
    if(((i&k)==0)!=greater){P(0)[i]=y;P(0)[other]=x;I(1)[i]=iy;I(1)[other]=ix;}
}
KERNEL sample_probs(global Args *a) {
    uint i=ID;if(i<a->n[0])P(0)[i]=model_exp((P(1)[i]-P(1)[0])/a->f[0]);
}
KERNEL sample_pick(global Args *a) {
    if(ID)return;uint n=a->n[0],filtered=0;float sum=0,mass=0;
    for(uint i=0;i<n;i++)sum+=P(1)[i];
    float minprob=(P(1)[0]/sum)*a->f[1];
    for(uint i=0;i<n;i++){
        if(i&&P(1)[i]/sum<minprob)break;
        mass+=P(1)[i];filtered++;if(mass/sum>=a->f[0])break;
    }
    global ulong *state=(global ulong*)a->p[3];ulong x=*state;
    if(!x)x=0x9e3779b97f4a7c15UL;
    x^=x>>12;x^=x<<25;x^=x>>27;*state=x;
    float r=convert_float((uint)((x*0x2545f4914f6cdd1dUL)>>40))*0x1p-24f*mass;
    int result=I(2)[0];
    for(uint i=0;i<filtered;i++){result=I(2)[i];r-=P(1)[i];if(r<=0)break;}
    I(0)[0]=result;
}

#include "metal_matvec.clh"
#include "moe_lut.clh"

#include "metal_attention.clh"

#include "parity_fusions.clh"

#include "prefill.clh"

/* Native parity regressions: weight-reusing matrices, fused dispatches and
 * dependent/independent work across command-arena rollover. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static void near(const float *x,const float *y,unsigned n,float tol) {
    double err=0,norm=0;float max=0;
    for(unsigned i=0;i<n;i++){assert(isfinite(x[i])&&isfinite(y[i]));float d=fabsf(x[i]-y[i]);max=fmaxf(max,d);err+=(double)d*d;norm+=(double)y[i]*y[i];}
    if(max>tol||sqrt(err/fmax(norm,1e-30))>1e-5){fprintf(stderr,"parity max=%g rel=%g n=%u\n",max,sqrt(err/fmax(norm,1e-30)),n);abort();}
}
static void run(ds4_asahi *a,enum ds4_asahi_op op,ds4_asahi_args arg,unsigned n) {
    if(!ds4_asahi_dispatch(a,op,&arg,n)){fprintf(stderr,"op=%d %s\n",op,ds4_asahi_error(a));abort();}
}
static void matrices(unsigned type,unsigned cols,unsigned rows) {
    unsigned rb=type==8?cols/32*34:cols*(type==1?2:4),bs=type==8?34:rb;
    size_t bytes=(size_t)rows*rb;unsigned char *w=malloc(bytes);assert(w);
    for(unsigned r=0;r<rows;r++)for(unsigned j=0;j<cols;j++) {
        float v=sinf((r*cols+j)*.037f)*.03f;
        if(type==8){unsigned char *p=w+(size_t)r*rb+(j/32)*bs;_Float16 d=.002f;memcpy(p,&d,2);p[2+j%32]=(int8_t)((r+j)%31-15);}
        else if(type==1)((_Float16*)w)[(size_t)r*cols+j]=v;
        else ((float*)w)[(size_t)r*cols+j]=v;
    }
    char path[]="asahi/parity-matrix-XXXXXX",err[256];int fd=mkstemp(path);assert(fd>=0);unlink(path);
    assert(write(fd,w,bytes)==(ssize_t)bytes);free(w);
    ds4_asahi *a=ds4_asahi_open(fd,bytes,32ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,8<<20));
    unsigned xs=cols+32,ys=rows+32;
    float *x=(float*)b.cpu,*out=(float*)(b.cpu+(2<<20)),*ref=(float*)(b.cpu+(4<<20));
    for(unsigned j=0;j<9*xs;j++)x[j]=cosf(j*.017f)*.7f;
    for(unsigned tokens=1;tokens<=8;tokens++) {
        for(unsigned j=0;j<9*ys;j++)out[j]=-999;
        assert(ds4_asahi_matmul_device(a,type,0,cols,rows,tokens,b.va,xs,b.va+(2<<20),ys));
        for(unsigned t=0;t<tokens;t++) {
            if(type==8)assert(ds4_asahi_matvec_device(a,8,0,cols,rows,b.va+t*xs*4ull,0,b.va+(4<<20)));
            else {
                uint64_t weight=ds4_asahi_weight(a,0,bytes);assert(weight);
                run(a,AG_FP_SMALL,(ds4_asahi_args){.p={b.va+(4<<20),weight,b.va+t*xs*4ull},.n={cols,rows,type}},rows);
            }
            near(out+t*ys,ref,rows,2e-4f);
            for(unsigned j=rows;j<ys;j++)assert(out[t*ys+j]==-999);
        }
        for(unsigned j=tokens*ys;j<9*ys;j++)assert(out[j]==-999);
    }
    memcpy(ref,out,rows*4);
    unsigned pair_rows[2]={rows,rows-2};uint64_t pair_offsets[2]={0,0},pair_out[2]={b.va+(2<<20),b.va+(6<<20)};
    float *ape=(float*)(b.cpu+(7<<20));for(unsigned j=0;j<rows;j++)ape[j]=j*.0001f;
    assert(ds4_asahi_project_pair_device(a,type,pair_offsets,cols,pair_rows,b.va,pair_out,type==8?0:b.va+(7<<20),0));
    near(out,ref,rows,2e-4f);
    for(unsigned j=0;j<rows-2;j++)ref[j]+=type==8?0:ape[j];
    near((float*)(b.cpu+(6<<20)),ref,rows-2,2e-4f);
    if (type == 1 && cols == 4096 && rows == 7) {
        /* Six even, aligned rows take the specialized compressor path.
         * Compare both projections bitwise to the ordinary vector kernel. */
        uint64_t weights = ds4_asahi_weight(a, 0, bytes);
        float *single = (float *)(b.cpu + (4<<20));
        run(a, AG_FP_SMALL, (ds4_asahi_args){.p={b.va+(4<<20),weights,b.va},
                                               .n={cols,rows,type}}, rows);
        unsigned widths[2] = {6,6};
        uint64_t offsets[2] = {0,rb};
        for (unsigned half_bias = 0; half_bias <= 1; half_bias++) {
            float expected[6];
            for (unsigned i = 0; i < 6; i++) {
                float bias = (i+1) * .00013f;
                if (half_bias) {
                    ((_Float16 *)ape)[i] = (_Float16)bias;
                    bias = (float)((_Float16 *)ape)[i];
                } else ape[i] = bias;
                expected[i] = single[i+1] + bias;
            }
            assert(ds4_asahi_project_pair_device(a,1,offsets,cols,widths,b.va,pair_out,
                                                 b.va+(7<<20),half_bias));
            assert(!memcmp(out, single, sizeof(expected)));
            assert(!memcmp(b.cpu+(6<<20), expected, sizeof(expected)));
        }
    }
    if(type==8) {
        float *residual=(float*)(b.cpu+(6<<20)),*split=(float*)(b.cpu+(7<<20));
        for(unsigned j=0;j<4*rows;j++)residual[j]=cosf(j*.017f);
        for(unsigned j=0;j<24;j++)split[j]=sinf(j*.031f);
        for(unsigned h=0;h<4;h++)for(unsigned r=0;r<rows;r++) {
            float v=out[r]*split[4+h];for(unsigned k=0;k<4;k++)v=fmaf(split[8+h+k*4],residual[k*rows+r],v);
            ref[h*rows+r]=v;
        }
        assert(ds4_asahi_matvec_hc_device(a,0,cols,rows,b.va,b.va+(6<<20),b.va+(7<<20),b.va+(3<<20)));
        near((float*)(b.cpu+(3<<20)),ref,4*rows,2e-4f);
    } else {
        run(a,AG_RMS,(ds4_asahi_args){.p={b.va+(7<<20),b.va},.n={cols,1},.f={1e-6f}},1);
        uint64_t weight=ds4_asahi_weight(a,0,bytes);assert(weight);
        run(a,AG_FP_SMALL,(ds4_asahi_args){.p={b.va+(4<<20),weight,b.va+(7<<20)},.n={cols,rows,type}},rows);
        run(a,AG_HC_MIX,(ds4_asahi_args){.p={b.va+(6<<20),weight,b.va},.n={cols,rows,type},.f={1e-6f}},rows);
        near((float*)(b.cpu+(6<<20)),ref,rows,2e-4f);
    }
    ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
    printf("PASS vector matrix type=%u cols=%u rows=%u token tails 1..8\n",type,cols,rows);
}
static void fusions(void) {
    char err[256];int fd=open("/dev/zero",O_RDONLY);assert(fd>=0);
    ds4_asahi *a=ds4_asahi_open(fd,1<<20,16ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,4<<20));
#define F(off) ((float*)(b.cpu+(off)))
#define V(off) (b.va+(off))
    /* Preserve explicit FP16 storage with ordinary compiler math, including
     * signed zero, subnormals, overflow, ties and every finite half value. */
    unsigned hn=65536;
    for(unsigned i=0;i<hn;i++){uint16_t bits=i;_Float16 h;memcpy(&h,&bits,2);F(0)[i]=(float)h;}
    float edges[]={0x1p-25f,nextafterf(0x1p-25f,INFINITY),-0x1p-25f,
        nextafterf(-0x1p-25f,-INFINITY),65520.0f,nextafterf(65520.0f,0),
        -65520.0f,nextafterf(-65520.0f,0),1.00048828125f,1.00146484375f};
    for(unsigned i=0;i<sizeof(edges)/sizeof(edges[0]);i++)F(0)[hn++]=edges[i];
    run(a,AG_KV_STORE,(ds4_asahi_args){.p={V(1000000),V(0)},.n={hn}},hn);
    for(unsigned i=0;i<hn;i++) {
        float expected=(float)(_Float16)F(0)[i];
        if(isnan(expected))assert(isnan(F(1000000)[i]));
        else assert(!memcmp(&expected,F(1000000)+i,4));
    }
    /* HC weighted sum and normalization, including FP16 coefficients. */
    for(unsigned j=0;j<16384;j++)F(0)[j]=sinf(j*.01f);
    for(unsigned j=0;j<4;j++)F(70000)[j]=.1f+j*.13f;
    for(unsigned wt=0;wt<2;wt++) {
        for(unsigned j=0;j<4096;j++)if(wt)((_Float16*)F(80000))[j]=.5f+j*.0001f;else F(80000)[j]=.5f+j*.0001f;
        run(a,AG_HC_PRE,(ds4_asahi_args){.p={V(100000),V(0),V(70000)}},4096);
        run(a,AG_RMS,(ds4_asahi_args){.p={V(120000),V(100000),V(80000)},.n={4096,1,wt},.f={1e-6f}},1);
        run(a,AG_HC_PRE_NORM,(ds4_asahi_args){.p={V(140000),V(0),V(70000),V(160000),V(80000)},.n={wt},.f={1e-6f}},1);
        near(F(140000),F(120000),4096,5e-6f);
    }
    for(unsigned j=0;j<24;j++){F(180000)[j]=sinf(j*.17f);F(180200)[j]=cosf(j*.23f);}
    for(unsigned j=0;j<3;j++)F(180100)[j]=.2f+j*.3f;
    run(a,AG_HC_SPLIT,(ds4_asahi_args){.p={V(70000),V(180000),V(180100),V(180200)}},1);
    memcpy(F(190000),F(70000),24*4);
    run(a,AG_HC_PRE,(ds4_asahi_args){.p={V(100000),V(0),V(70000)}},4096);
    run(a,AG_RMS,(ds4_asahi_args){.p={V(120000),V(100000),V(80000)},.n={4096,1,1},.f={1e-6f}},1);
    run(a,AG_HC_PRE_NORM,(ds4_asahi_args){.p={V(140000),V(0),V(70000),V(160000),V(80000),V(180000),V(180100),V(180200)},.n={1},.f={1e-6f}},1);
    near(F(140000),F(120000),4096,5e-6f);near(F(70000),F(190000),24,5e-6f);
    for(unsigned wt=0;wt<2;wt++) {
        for(unsigned j=0;j<1024;j++) {
            F(0)[j]=sinf(j*.017f);F(10000)[j]=cosf(j*.037f);
            if(wt){((_Float16*)F(20000))[j]=.7f+j*.0001f;((_Float16*)F(30000))[j]=.9f+j*.0001f;}
            else{F(20000)[j]=.7f+j*.0001f;F(30000)[j]=.9f+j*.0001f;}
        }
        run(a,AG_RMS,(ds4_asahi_args){.p={V(40000),V(0),V(20000)},.n={1024,1,wt},.f={1e-6f}},1);
        run(a,AG_RMS,(ds4_asahi_args){.p={V(50000),V(10000),V(30000)},.n={512,1,wt},.f={1e-6f}},1);
        run(a,AG_QR_KV_NORM,(ds4_asahi_args){.p={V(0),V(10000),V(20000),V(30000)},.n={wt,wt},.f={1e-6f}},2);
        near(F(0),F(40000),1024,5e-6f);near(F(10000),F(50000),512,5e-6f);
    }
    for(unsigned pos=0;pos<=65536;pos=pos?pos*16:1)for(unsigned wt=0;wt<2;wt++) {
        for(unsigned j=0;j<32768;j++)F(0)[j]=cosf(j*.017f)*.7f;
        for(unsigned j=0;j<512;j++)F(140000)[j]=sinf(j*.031f);
        for(unsigned j=0;j<512;j++)if(wt)((_Float16*)F(150000))[j]=.7f+j*.0001f;else F(150000)[j]=.7f+j*.0001f;
        memcpy(F(200000),F(0),32768*4);memcpy(F(340000),F(140000),512*4);
        float step=powf(10000,-1.0f/32);
        run(a,AG_RMS_ROPE,(ds4_asahi_args){.p={V(200000),V(200000)},.n={512,64,pos,0},.f={1e-6f,step,.03125f,4,16}},64);
        run(a,AG_RMS_ROPE,(ds4_asahi_args){.p={V(340000),V(340000),V(150000)},.n={512,1,pos,wt},.f={1e-6f,step,.03125f,4,16}},1);
        run(a,AG_KV_QUANT,(ds4_asahi_args){.p={V(340000)}},7);
        run(a,AG_KV_STORE,(ds4_asahi_args){.p={V(350000),V(340000)},.n={512}},512);
        run(a,AG_Q_KV_NORM,(ds4_asahi_args){.p={V(0),V(140000),V(150000),V(360000)},.n={pos,wt},.f={1e-6f,step,.03125f,4,16}},65);
        near(F(0),F(200000),32768,5e-6f);near(F(140000),F(340000),512,5e-6f);
        assert(!memcmp(F(350000),F(360000),512*4));
    }
    for(unsigned dim=128;dim<=512;dim*=4)for(unsigned ratio=4;ratio<=128;ratio*=32) {
        if(dim==128&&ratio!=4)continue;
        unsigned width=dim*(ratio==4?2:1),n=(ratio==4?8:ratio)*width;
        for(unsigned j=0;j<n;j++){F(0)[j]=sinf(j*.017f);F(300000)[j]=cosf(j*.023f)*3;}
        memcpy(F(700000),F(0),n*4);memcpy(F(1000000),F(300000),n*4);
        for(unsigned j=0;j<dim;j++)F(1300000)[j]=.7f+j*.0001f;
        float step=powf(10000,-1.0f/32);
        run(a,AG_COMP_POOL,(ds4_asahi_args){.p={V(600000),V(0),V(300000)},.n={dim,ratio}},dim);
        run(a,AG_RMS_ROPE,(ds4_asahi_args){.p={V(600000),V(600000),V(1300000)},.n={dim,1,4096,0},.f={1e-6f,step,.03125f,4,16}},1);
        run(a,dim==128?AG_INDEX_QAT:AG_KV_QUANT,(ds4_asahi_args){.p={V(600000)},.n={1}},dim==128?1:7);
        run(a,AG_KV_STORE,(ds4_asahi_args){.p={V(610000),V(600000)},.n={dim}},dim);
        if(ratio==4)run(a,AG_COMP_ROLL,(ds4_asahi_args){.p={V(0),V(300000)},.n={4*width}},4*width);
        run(a,AG_COMP_FINISH,(ds4_asahi_args){.p={V(620000),V(700000),V(1000000),V(1300000),V(630000)},.n={dim,ratio,4096,0},.f={1e-6f,step,.03125f,4,16}},1);
        near(F(600000),F(630000),dim,5e-6f);assert(!memcmp(F(610000),F(620000),dim*4));
        assert(!memcmp(F(0),F(700000),n*4));assert(!memcmp(F(300000),F(1000000),n*4));
    }
    /* Hundreds of independent outputs, a producer/consumer chain and a
     * write-after-read hazard. Repeats cross all four command arenas. */
    assert(ds4_asahi_batch_begin(a));
    for(unsigned i=0;i<2200;i++) {
        unsigned off=(i%600)*128;
        run(a,AG_FILL,(ds4_asahi_args){.p={V(off)},.n={32},.f={(float)i}},32);
        run(a,AG_COPY,(ds4_asahi_args){.p={V(100000+off),V(off)},.n={32}},32);
        run(a,AG_FILL,(ds4_asahi_args){.p={V(off)},.n={32},.f={-1}},32);
    }
    assert(ds4_asahi_batch_end(a));
    for(unsigned i=1600;i<2200;i++)for(unsigned j=0;j<32;j++) {
        unsigned off=(i%600)*128;assert(F(off)[j]==-1);assert(F(100000+off)[j]==(float)i);
    }
    ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
    puts("PASS HC/QKV fusions and dependency barriers across four arenas");
}
int main(void) {
    for(unsigned t=0;t<3;t++)for(unsigned c=0;c<3;c++)matrices(t==2?8:t,(unsigned[]){256,4096,32768}[c],7);
    matrices(8,256,5001);fusions();return 0;
}

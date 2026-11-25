/* Cooperative/fused kernels must preserve the established quantized math.
 * Compare against the independent native assembler implementation, including
 * partial SIMD groups and the largest supported projection width. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static unsigned rng=17;
static unsigned random_u32(void){rng=rng*1664525u+1013904223u;return rng;}
static void check(const float *a,const float *b,unsigned n,const char *name,unsigned type,unsigned cols){
    for(unsigned i=0;i<n;i++)if(a[i]!=b[i]||!isfinite(b[i])){
        fprintf(stderr,"%s type=%u cols=%u row=%u legacy=%.9g cooperative=%.9g\n",name,type,cols,i,a[i],b[i]);exit(1);
    }
}
int main(void){
    const unsigned types[]={8,10,16},widths[]={256,2048,4096,8192,32768},rows=67;
    for(unsigned ti=0;ti<3;ti++)for(unsigned ci=0;ci<5;ci++){
        unsigned type=types[ti],cols=widths[ci],block=type==8?32:256,bs=type==8?34:type==10?84:66;
        size_t bytes=(size_t)rows*(cols/block)*bs;
        unsigned char *w=malloc(bytes*2);assert(w);
        for(size_t i=0;i<bytes*2;i++)w[i]=random_u32()>>24;
        for(size_t i=0;i<bytes*2;i+=bs){
            unsigned off=type==10?80:0;unsigned short d=0x21ab;
            memcpy(w+i+off,&d,2);if(type==10){d=0x1623;memcpy(w+i+82,&d,2);}
        }
        char path[]="asahi/runtime-test-XXXXXX",err[256];int fd=mkstemp(path);assert(fd>=0);unlink(path);
        assert(write(fd,w,bytes*2)==(ssize_t)(bytes*2));free(w);
        ds4_asahi *a=ds4_asahi_open(fd,bytes*2,16ull<<20,err,sizeof(err));assert(a);
        ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,1<<20));
        float *x=(float*)b.cpu,*sc=(float*)(b.cpu+131072),g[67],u[67];
        for(unsigned i=0;i<cols;i++)x[i]=(int)(random_u32()>>24)-128;
        for(unsigned i=0;i<cols/block;i++)sc[i]=(float)(1+i%17)/211.0f;
        assert(ds4_asahi_matvec_quantized(a,type,0,cols,rows,x,sc,g));
        assert(ds4_asahi_matvec_quantized(a,type,bytes,cols,rows,x,sc,u));
        for(unsigned j=0;j<cols;j++)((int8_t*)(b.cpu+200000))[j]=(int8_t)x[j];
        assert(ds4_asahi_batch_begin(a));
        assert(ds4_asahi_matvec_device(a,type,0,cols,rows,b.va+200000,b.va+131072,b.va+140000));
        assert(ds4_asahi_matvec_device(a,type,bytes,cols,rows,b.va+200000,b.va+131072,b.va+141000));
        assert(ds4_asahi_batch_end(a));
        check(g,(float*)(b.cpu+140000),rows,"gate",type,cols);
        check(u,(float*)(b.cpu+141000),rows,"up",type,cols);
        if(type==8) {
            memcpy(b.cpu+200000+cols,b.cpu+200000,cols);
            memcpy(b.cpu+300000,sc,(cols/32)*4);
            memcpy(b.cpu+300000+(cols/32)*4,sc,(cols/32)*4);
            assert(ds4_asahi_matvec_grouped_device(a,0,cols,rows,2,b.va+200000,b.va+300000,b.va+320000));
            check(g,(float*)(b.cpu+320000),rows,"group0",type,cols);
            check(u,(float*)(b.cpu+320000)+rows,rows,"group1",type,cols);
        }
        if(type!=10){
            *(float*)(b.cpu+145000)=0.75f;
            ds4_asahi_args args={.p={b.va+142000,b.va+140000,b.va+141000,b.va+145000},.n={rows,0},.f={10}};
            assert(ds4_asahi_dispatch(a,AG_SWIGLU,&args,rows));
            assert(ds4_asahi_matvec_pair_device(a,type,0,bytes,cols,rows,b.va+200000,b.va+131072,b.va+143000,10,b.va+145000,0));
            check((float*)(b.cpu+142000),(float*)(b.cpu+143000),rows,"fused",type,cols);
        }
        ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
    }
    puts("PASS cooperative Q8/Q2/IQ2 and fused gate/up/SwiGLU: bit-exact to native reference");return 0;
}

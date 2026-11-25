/* Native GPU Q8_0 correctness, signed conversion, cache hits and tiled rows. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    const unsigned cols=4096, rows=4129, blocks=cols/32;
    const size_t bytes=(size_t)rows*blocks*34;
    unsigned char *w=calloc(1,bytes);
    float *x=malloc(cols*sizeof(float)), *out=malloc(rows*sizeof(float));
    assert(w&&x&&out);
    for(unsigned i=0;i<cols;i++)x[i]=sinf(i*0.073f);
    for(size_t b=0;b<(size_t)rows*blocks;b++) {
        w[b*34]=0;w[b*34+1]=0x20; /* FP16 1/128 */
        for(unsigned j=0;j<32;j++)w[b*34+2+j]=(unsigned char)((b*13+j*7)%256);
    }
    char path[]="asahi/runtime-test-XXXXXX";
    int fd=mkstemp(path);assert(fd>=0);unlink(path);
    assert(write(fd,w,bytes)==(ssize_t)bytes);
    char err[256]={0};
    double maxerr=0;
    float scales[128];
    for(unsigned i=0;i<blocks;i++)scales[i]=1.0f/128;
    for(unsigned budget=32;budget>=16;budget/=2) {
    ds4_asahi *a=ds4_asahi_open(fd,bytes,(uint64_t)budget<<20,err,sizeof(err));
    if(!a){fprintf(stderr,"%s\n",err);return 1;}
    for(unsigned i=0;i<cols;i++)x[i]=sinf(i*0.073f);
    for(int rep=0;rep<2;rep++) {
        if(rep)for(unsigned i=0;i<cols;i++)x[i]=(int)(sinf(i*0.073f)*127);
        bool ok=rep?ds4_asahi_matvec_quantized(a,8,0,cols,rows,x,scales,out):
                    ds4_asahi_matvec(a,8,0,cols,rows,x,out);
        if(!ok) {
            fprintf(stderr,"%s\n",ds4_asahi_error(a));return 1;
        }
        for(unsigned r=0;r<rows;r++) {
            double ref=0;
            for(unsigned c=0;c<cols;c++)ref+=(signed char)w[((size_t)r*blocks+c/32)*34+2+c%32]*(1.0/128)*x[c]*(rep?scales[c/32]:1.0);
            double e=fabs(out[r]-ref);if(e>maxerr)maxerr=e;
            if(!isfinite(out[r])||e>0.0001+fabs(ref)*0.0001) {
                fprintf(stderr,"row %u: GPU %.9g reference %.9g\n",r,out[r],ref);return 1;
            }
        }
        if(rep) {
            ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,1<<20));
            for(unsigned c=0;c<cols;c++)((int8_t*)b.cpu)[c]=(int8_t)x[c];
            memcpy(b.cpu+65536,scales,sizeof(scales));
            assert(ds4_asahi_batch_begin(a));
            for(unsigned j=0;j<3;j++)assert(ds4_asahi_matvec_device(a,8,0,cols,rows,b.va,b.va+65536,b.va+131072+j*32768));
            assert(ds4_asahi_batch_end(a));
            for(unsigned j=0;j<3;j++)for(unsigned r=0;r<rows;r++)assert(((float*)(b.cpu+131072+j*32768))[r]==out[r]);
            assert(ds4_asahi_batch_begin(a));
            for(unsigned j=0;j<24;j++)assert(ds4_asahi_matvec_device(a,8,(uint64_t)(j%8)*512*blocks*34,
                cols,512,b.va,b.va+65536,b.va+262144+j*2048));
            assert(ds4_asahi_batch_end(a));
            for(unsigned j=0;j<24;j++)for(unsigned r=0;r<512;r++)assert(((float*)(b.cpu+262144+j*2048))[r]==out[(j%8)*512+r]);
            ds4_asahi_buffer_free(a,&b);
        }
    }
    assert(!ds4_asahi_matvec(a,8,bytes-1,cols,rows,x,out));
    ds4_asahi_close(a);
    }
    /* Startup preload must admit complete groups, match matvec tile keys,
     * and keep subrange views valid across streaming eviction. */
    ds4_asahi *a=ds4_asahi_open(fd,bytes,16ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_seed matrix={.offset=0,.type=8,.cols=cols,.rows=rows};bool loaded=true;
    assert(ds4_asahi_preload(a,&matrix,1,false,&loaded)&&!loaded);
    uint64_t allocated,budget;unsigned slots;
    ds4_asahi_cache_usage(a,&allocated,&budget,&slots);assert(!allocated);
    ds4_asahi_close(a);
    a=ds4_asahi_open(fd,bytes,96ull<<20,err,sizeof(err));assert(a);
    assert(ds4_asahi_preload(a,&matrix,1,true,&loaded)&&loaded);
    assert(ds4_asahi_preload_finish(a));
    ds4_asahi_cache_usage(a,&allocated,&budget,&slots);uint64_t seeded=allocated;
    uint64_t view=ds4_asahi_weight(a,16384,4096);assert(view);
    ds4_asahi_cache_usage(a,&allocated,&budget,&slots);assert(allocated==seeded);
    for(unsigned i=0;i<120;i++)assert(ds4_asahi_prefetch_range(a,(uint64_t)i*16384,1<<20));
    assert(ds4_asahi_preload_finish(a));
    assert(ds4_asahi_weight(a,16384,4096)==view);
    ds4_asahi_buffer copied={0};assert(ds4_asahi_buffer_alloc(a,&copied,16384));
    ds4_asahi_args copy={.p={copied.va,view},.n={1024}};
    assert(ds4_asahi_dispatch(a,AG_COPY,&copy,1024));assert(!memcmp(copied.cpu,w+16384,4096));
    ds4_asahi_buffer_free(a,&copied);ds4_asahi_close(a);
    close(fd);free(w);free(x);free(out);
    printf("PASS native Q8_0: %u x %u, float/quantized inputs, cache reuse/eviction/range rejection, atomic preload, resident subranges, max error %.9g\n",rows,cols,maxerr);
    return 0;
}

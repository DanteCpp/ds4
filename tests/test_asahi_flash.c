/* FP64 softmax oracle over the FP16 Q/K/V contract of Metal's vector path. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(void){
    char err[256];int fd=open("/dev/zero",O_RDONLY);assert(fd>=0);
    ds4_asahi *a=ds4_asahi_open(fd,1<<20,16ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,32<<20));
    uint64_t q=b.va,raw=b.va+131072,comp=b.va+400000,mask=b.va+5000000,sinks=b.va+5020000,partial=b.va+5100000,out=b.va+9500000;
#define F(addr) ((float*)(b.cpu+(addr)-b.va))
    float *plain=malloc(32768*4);assert(plain);
    unsigned cases[]={0,1,65,513,2051,4100};double *scores=malloc(4300*sizeof(double));assert(scores);
    for(unsigned c=0;c<6;c++){
        unsigned nr=c?128:1,nc=cases[c],start=nr>1?93:0;
        /* The largest case fits the 32 MiB buffer with a separate KV region. */
        if(c==5)comp=b.va+10000000;
        for(unsigned h=0;h<64;h++)for(unsigned j=0;j<512;j++)F(q)[h*512+j]=sinf((h*512+j)*.013f)*(c==4?30:.2f);
        for(unsigned j=0;j<128*512;j++)F(raw)[j]=cosf(j*.019f);
        for(unsigned j=0;j<nc*512;j++)F(comp)[j]=sinf(j*.023f);
        for(unsigned j=0;j<nc;j++)((unsigned*)F(mask))[j]=c==2?0:(j%7!=0);
        for(unsigned h=0;h<64;h++)F(sinks)[h]=h*.01f;
        ds4_asahi_args arg={.p={partial,q,raw,comp,mask,sinks},.n={nr,nc,start,128}};
        assert(ds4_asahi_batch_begin(a));assert(ds4_asahi_dispatch(a,AG_FLASH_ATTN,&arg,64*32));
        arg=(ds4_asahi_args){.p={out,partial}};assert(ds4_asahi_dispatch(a,AG_FLASH_MERGE,&arg,64));assert(ds4_asahi_batch_end(a));
        double max=0,err2=0,norm=0;
        for(unsigned h=0;h<64;h++){
            double mx=F(sinks)[h];
            for(unsigned r=0;r<nr+nc;r++){
                scores[r]=-INFINITY;if(r>=nr&&!((unsigned*)F(mask))[r-nr])continue;
                float *kv=r<nr?F(raw)+((start+r)%128)*512:F(comp)+(r-nr)*512;
                double dot=0;for(unsigned j=0;j<512;j++)dot+=(double)(_Float16)F(q)[h*512+j]*(double)(_Float16)kv[j];
                scores[r]=dot/sqrt(512);mx=fmax(mx,scores[r]);
            }
            double sum=exp(F(sinks)[h]-mx);for(unsigned r=0;r<nr+nc;r++){scores[r]=exp(scores[r]-mx);sum+=scores[r];}
            for(unsigned j=0;j<512;j++){
                double ref=0;for(unsigned r=0;r<nr+nc;r++){
                    float *kv=r<nr?F(raw)+((start+r)%128)*512:F(comp)+(r-nr)*512;
                    ref+=scores[r]*(double)(_Float16)kv[j];
                }
                ref/=sum;assert(isfinite(F(out)[h*512+j]));double d=F(out)[h*512+j]-ref;max=fmax(max,fabs(d));err2+=d*d;norm+=ref*ref;
            }
        }
        for(unsigned j=0;j<32768;j++)plain[j]=F(out)[j];
        float step=powf(10000,-1.0f/32);
        arg=(ds4_asahi_args){.p={out},.n={64,512,4096,1},.f={step,1}};
        assert(ds4_asahi_dispatch(a,AG_ROPE,&arg,64));
        for(unsigned j=0;j<32768;j++)plain[j]=F(out)[j];
        arg=(ds4_asahi_args){.p={out,partial},.n={4096,1},.f={step,1}};
        assert(ds4_asahi_dispatch(a,AG_FLASH_MERGE,&arg,64));
        for(unsigned j=0;j<32768;j++)assert(fabsf(F(out)[j]-plain[j])<5e-6f);
        printf("flash nr=%u nc=%u max_abs=%g relative_L2=%g\n",nr,nc,max,sqrt(err2/norm));fflush(stdout);assert(max<5e-6&&sqrt(err2/norm)<5e-6);
    }
    free(plain);free(scores);ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
    puts("PASS split-K flash attention, FP16 inputs, masks, sinks, ring wrap, tails and 1/2/4 SIMD groups");return 0;
}

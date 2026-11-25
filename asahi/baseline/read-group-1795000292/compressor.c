#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(void){
    int fd=open("/dev/zero",O_RDONLY);char err[256]={0};
    ds4_asahi *a=ds4_asahi_open(fd,32<<20,64ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,24<<20));
    for(unsigned i=0;i<20u*1024*1024/2;i++)((_Float16*)b.cpu)[i]=((int)(i%31)-15)*.01f;
    for(unsigned i=0;i<4096;i++)((float*)(b.cpu+(20<<20)))[i]=((int)(i%17)-8)*.003f;
    for(unsigned block=0;block<9;block++)for(unsigned slot=0;slot<2;slot++){
        unsigned quad=(block+slot)%2;
        ds4_asahi_profile_begin(a);
        assert(ds4_asahi_batch_begin(a));
        for(unsigned k=0;k<64;k++)for(unsigned pair=0;pair<=quad;pair++){
            unsigned width=quad?(pair?256:1024):512;
            uint64_t base=b.va+(pair?(16<<20):0);
            uint64_t output=b.va+(21<<20)+pair*8192;
            ds4_asahi_args args={.p={output,base,b.va+(20<<20),0,0,output+4096,base+width*8192ull,b.va+(22<<20)},.n={4096,width,1,0,width,0,1}};
            assert(ds4_asahi_dispatch(a,AG_FP_SMALL_DUAL,&args,width*2));
        }
        assert(ds4_asahi_batch_end(a));
        fprintf(stderr,"compressor block=%u quad=%u repetitions=64\n",block,quad);
        ds4_asahi_profile_end(a,block);
    }
    ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
}

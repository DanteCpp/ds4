/* Route hotness counts misses, evicts whole triples, and decays. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(void){
    enum {COLS=32768,ROWS=32};
    uint64_t bytes=(uint64_t)COLS/32*34*ROWS;
    uint64_t bases[]={0,256*bytes,512*bytes},sizes[]={bytes,bytes,bytes};
    char path[]="asahi/cache-test-XXXXXX",err[256];int fd=mkstemp(path);assert(fd>=0);unlink(path);
    assert(!ftruncate(fd,768*bytes));
    ds4_asahi *a=ds4_asahi_open(fd,768*bytes,16ull<<20,err,sizeof(err));assert(a);
    assert(ds4_asahi_expert_layout(a,0,bases,sizes));
    for(unsigned e=0;e<5;e++){
        ds4_asahi_seed ranges[3];
        for(unsigned t=0;t<3;t++)ranges[t]=(ds4_asahi_seed){.offset=bases[t]+e*bytes,.type=8,.cols=COLS,.rows=ROWS};
        bool loaded=false;assert(ds4_asahi_preload(a,ranges,3,false,&loaded)&&loaded);
    }
    assert(ds4_asahi_preload_finish(a));
    int ids[]={0,-1,-1,-1,-1,-1};
    for(unsigned i=0;i<4;i++)ds4_asahi_note_routes(a,0,ids);
    for(unsigned t=0;t<3;t++)assert(ds4_asahi_prefetch(a,8,bases[t]+5*bytes,COLS,ROWS));
    assert(ds4_asahi_preload_finish(a));
    for(unsigned t=0;t<3;t++){
        assert(ds4_asahi_cached(a,8,bases[t],COLS,ROWS));
        assert(!ds4_asahi_cached(a,8,bases[t]+bytes,COLS,ROWS));
        assert(ds4_asahi_cached(a,8,bases[t]+5*bytes,COLS,ROWS));
    }
    uint64_t allocated,budget;unsigned slots;ds4_asahi_cache_usage(a,&allocated,&budget,&slots);assert(allocated<=budget);
    /* Unselected historical routes eventually stop protecting an old triple. */
    ids[0]=-1;for(unsigned i=0;i<64;i++)ds4_asahi_note_routes(a,0,ids);
    for(unsigned t=0;t<3;t++)assert(ds4_asahi_prefetch(a,8,bases[t]+6*bytes,COLS,ROWS));
    assert(ds4_asahi_preload_finish(a));
    for(unsigned t=0;t<3;t++)assert(!ds4_asahi_cached(a,8,bases[t],COLS,ROWS));
    /* Six new triples exceed the entire cache. The group must submit staged
     * requests before waiting for reusable slots in the middle of admission. */
    int incoming[] = {7,8,9,10,11,12};
    assert(ds4_asahi_prefetch_selected(a,0,incoming));
    assert(ds4_asahi_preload_finish(a));
    for(unsigned t=0;t<3;t++)assert(ds4_asahi_cached(a,8,bases[t]+12*bytes,COLS,ROWS));
    assert(!ds4_asahi_prefetch_selected(a,0,ids));
    ds4_asahi_close(a);close(fd);
    puts("PASS route-hotness retention, whole-expert eviction, GEM reuse and 16-token decay");return 0;
}

/* SPDX-License-Identifier: MIT
 * Native Asahi matrix-vector execution. Packet encoding follows Mesa 26.2.5:
 * Copyright 2021-2025 Alyssa Rosenzweig
 * Copyright 2023-2025 Valve Corporation
 *
 * The native graph owns GPU activations/KV. This runtime owns its buffers and
 * a bounded weight cache, reading selected ranges asynchronously from GGUF.
 * Never register a GEM mmap as an io_uring fixed buffer: G13's mapping rejects
 * that pinning path. Ordinary buffered reads into GEM are supported.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ds4_asahi.h"
#include "asahi/kernels.h"
#include "asahi/graph_kernels.h"
#include <drm/asahi_drm.h>
#include <xf86drm.h>
#include <liburing.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define SLOT_BYTES (16ull << 20)
#define SLOTS 16384u
#define HASH_SIZE 32768u
#define BATCH_SLOTS 512u
#define ARGS_OFF 0x40000u
#define SCRATCH_BYTES (32ull << 20)
#define INPUT_OFF (1u << 20)
#define OUTPUT_OFF (2u << 20)
#define PARTIAL_OFF (4u << 20)
#define CODE_BYTES (16u << 20)
#define KERNEL_STRIDE (256u << 10)
#define PIPELINE_OFF (15u << 20)
#define SCALE_OFF (1536u << 10)

typedef ds4_asahi_buffer asahi_bo;
typedef struct {
    asahi_bo bo;
    uint64_t offset, bytes, used;
    bool valid, pending;
    unsigned hash_next;
    unsigned holds;
    uint64_t pinned;
} asahi_weight;
struct ds4_asahi {
    int fd, model_fd;
    uint32_t vm, queue, sync;
    uint32_t timestamp_handle;
    uint64_t timestamp_hz, device_ns, profile_device_start;
    uint64_t shader_base, cache_base, model_bytes, budget, allocated, clock;
    asahi_bo code, scratch, graph_code;
    uint64_t buffer_next, buffer_end;
    asahi_weight *weights;
    unsigned weight_hash[HASH_SIZE];
    bool batch_mode, in_flight, profile_ops;
    unsigned batch_slots, batch_words, batch_category;
    uint64_t batch_seq, reused, cache_allocs;
    struct io_uring ring;
    bool ring_ready;
    unsigned pending;
    pthread_mutex_t mutex, graph_mutex;
    char error[256];
    uint64_t calls, matvec_tiles, hits, misses, evictions, read_bytes, gpu_ns, io_ns;
    bool profile;
    uint64_t profile_start, profile_reads, profile_misses, profile_submits;
    uint64_t profile_cache_ns, profile_read_ns;
    uint64_t profile_ns[AG_OP_COUNT+4], profile_calls[AG_OP_COUNT+4];
    uint64_t profile_device_ns[AG_OP_COUNT+4];
};
static bool batch_kick(ds4_asahi *a);
static bool batch_wait(ds4_asahi *a);
static bool batch_flush(ds4_asahi *a);
static bool graph_dispatch_locked(ds4_asahi *a,enum ds4_asahi_op op,
                                  const ds4_asahi_args *args,uint32_t threads);
static uint64_t now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;
}
static bool fail(ds4_asahi *a, const char *what, int error) {
    snprintf(a->error,sizeof(a->error),"%s: %s",what,strerror(error)); return false;
}
const char *ds4_asahi_error(const ds4_asahi *a) { return a->error; }
static bool call(ds4_asahi *a, unsigned long request, void *arg, const char *name) {
    int r;do {r=ioctl(a->fd,request,arg);}while(r<0 && errno==EINTR);
    return r==0 || fail(a,name,errno);
}
static void bo_free(ds4_asahi *a, asahi_bo *bo) {
    if (!bo->handle) return;
    struct drm_asahi_gem_bind_op op={.flags=DRM_ASAHI_BIND_UNBIND,.addr=bo->va,.range=bo->bytes};
    struct drm_asahi_vm_bind bind={.vm_id=a->vm,.num_binds=1,.stride=sizeof(op),.userptr=(uintptr_t)&op};
    ioctl(a->fd,DRM_IOCTL_ASAHI_VM_BIND,&bind);
    if(bo->cpu)munmap(bo->cpu,bo->bytes);
    struct drm_gem_close close={.handle=bo->handle};ioctl(a->fd,DRM_IOCTL_GEM_CLOSE,&close);
    memset(bo,0,sizeof(*bo));
}
static bool bo_alloc(ds4_asahi *a, asahi_bo *bo, uint64_t bytes, uint64_t va) {
    bytes=(bytes+16383)&~16383ull;
    struct drm_asahi_gem_create c={.size=bytes,.flags=DRM_ASAHI_GEM_WRITEBACK};
    if(!call(a,DRM_IOCTL_ASAHI_GEM_CREATE,&c,"GEM create"))return false;
    *bo=(asahi_bo){.handle=c.handle,.bytes=bytes,.va=va};
    struct drm_asahi_gem_mmap_offset m={.handle=c.handle};
    if(!call(a,DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET,&m,"GEM mmap offset"))return false;
    void *p=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,a->fd,m.offset);
    if(p==MAP_FAILED)return fail(a,"GEM mmap",errno);
    bo->cpu=p;
    struct drm_asahi_gem_bind_op op={.handle=c.handle,.addr=va,.range=bytes,
        .flags=DRM_ASAHI_BIND_READ|DRM_ASAHI_BIND_WRITE};
    struct drm_asahi_vm_bind b={.vm_id=a->vm,.num_binds=1,.stride=sizeof(op),.userptr=(uintptr_t)&op};
    return call(a,DRM_IOCTL_ASAHI_VM_BIND,&b,"VM bind");
}
static bool complete_read_impl(ds4_asahi *a) {
    struct io_uring_cqe *cqe=NULL;struct __kernel_timespec t={.tv_sec=30};
    int r=io_uring_wait_cqe_timeout(&a->ring,&cqe,&t);
    if(r<0)return fail(a,"SSD read wait",-r);
    asahi_weight *w=io_uring_cqe_get_data(cqe);int res=cqe->res;
    io_uring_cqe_seen(&a->ring,cqe);w->pending=false;a->pending--;
    if(res<0)return fail(a,"SSD read",-res);
    size_t done=(size_t)res;
    while(done<w->bytes) {
        ssize_t n=pread(a->model_fd,w->bo.cpu+done,w->bytes-done,w->offset+done);
        if(n<0 && errno==EINTR)continue;
        if(n<=0)return fail(a,"short SSD read",n<0?errno:EIO);
        done+=n;
    }
    w->valid=true;
    /* Release file-cache duplicates; the GPU allocation remains resident. */
    posix_fadvise(a->model_fd,w->offset,w->bytes,POSIX_FADV_DONTNEED);
    return true;
}
static bool complete_read(ds4_asahi *a) {
    /* Run preceding GPU work while waiting for a missing weight. Its command
     * arguments and referenced cache buffers remain immutable until wait. */
    if(a->batch_slots&&!a->in_flight&&!batch_kick(a))return false;
    uint64_t t=a->profile?now_ns():0;
    bool ok=complete_read_impl(a);
    if(a->profile)a->profile_read_ns+=now_ns()-t;
    return ok;
}
static bool drain(ds4_asahi *a) {
    while(a->pending)if(!complete_read(a))return false;
    return true;
}
static unsigned weight_bucket(uint64_t offset,uint64_t bytes) {
    uint64_t h=(offset>>4)^(bytes*0x9e3779b97f4a7c15ull);
    h^=h>>33;h*=0xff51afd7ed558ccdull;h^=h>>33;
    return h&(HASH_SIZE-1);
}
static void weight_unlink(ds4_asahi *a,asahi_weight *w) {
    unsigned *link=&a->weight_hash[weight_bucket(w->offset,w->bytes)];
    while(*link && &a->weights[*link-1]!=w)link=&a->weights[*link-1].hash_next;
    if(*link)*link=w->hash_next;
}
static asahi_weight *weight_get_impl(ds4_asahi *a,uint64_t offset,uint64_t bytes) {
    if(!bytes||bytes>SLOT_BYTES || offset>a->model_bytes || bytes>a->model_bytes-offset) {
        fail(a,"weight range",EINVAL);return NULL;
    }
    unsigned bucket=weight_bucket(offset,bytes);
    for(unsigned slot=a->weight_hash[bucket];slot;slot=a->weights[slot-1].hash_next) {
        asahi_weight *w=&a->weights[slot-1];
        if(w->offset==offset&&w->bytes==bytes){w->used=++a->clock;a->hits++;return w;}
    }
    asahi_weight *free_slot=NULL;
    for(unsigned i=0;i<SLOTS;i++) {
        asahi_weight *w=&a->weights[i];
        if(!w->bo.handle){free_slot=w;break;}
    }
    uint64_t alloc=(bytes+16383)&~16383ull;
    /* Submit work before doing host allocation/binding and read submission. */
    if(a->batch_slots&&!a->in_flight&&!batch_kick(a))return NULL;
    while(a->allocated+alloc>a->budget || !free_slot) {
        asahi_weight *old=NULL,*reuse=NULL;
        for(unsigned i=0;i<SLOTS;i++) {
            asahi_weight *w=&a->weights[i];
            if(!w->bo.handle||w->pending||w->holds||w->pinned==a->batch_seq)continue;
            if(!old||w->used<old->used)old=w;
            if(w->bo.bytes==alloc&&(!reuse||w->used<reuse->used))reuse=w;
        }
        /* Reuse an equally sized GEM allocation without unbinding or
         * remapping it. Pending reads and queued GPU users are excluded. */
        if(reuse)old=reuse;
        if(!old) {
            if(a->batch_slots){if(!batch_flush(a))return NULL;continue;}
            if(a->pending&&complete_read(a))continue;
            fail(a,"weight cache has no available slot",ENOMEM);return NULL;
        }
        weight_unlink(a,old);
        a->evictions++;
        if(old->bo.bytes==alloc) {
            asahi_bo bo=old->bo;memset(old,0,sizeof(*old));old->bo=bo;
            free_slot=old;a->reused++;break;
        }
        a->allocated-=old->bo.bytes;bo_free(a,&old->bo);
        memset(old,0,sizeof(*old));free_slot=old;
    }
    uint64_t slot=(uint64_t)(free_slot-a->weights);
    if(!free_slot->bo.handle) {
        if(!bo_alloc(a,&free_slot->bo,alloc,a->cache_base+slot*SLOT_BYTES))return NULL;
        a->allocated+=alloc;a->cache_allocs++;
    }
    free_slot->offset=offset;free_slot->bytes=bytes;free_slot->used=++a->clock;
    if(a->pending>=240&&!complete_read(a))return NULL;
    struct io_uring_sqe *sqe=io_uring_get_sqe(&a->ring);
    if(!sqe) {fail(a,"SSD submission queue full",EBUSY);return NULL;}
    io_uring_prep_read(sqe,a->model_fd,free_slot->bo.cpu,bytes,offset);
    /* Buffered reads can otherwise perform the entire cache-to-GEM copy in
     * io_uring_submit(), serializing CPU scheduling with GPU work. */
    sqe->flags|=IOSQE_ASYNC;
    io_uring_sqe_set_data(sqe,free_slot);
    int r=io_uring_submit(&a->ring);
    if(r!=1) {fail(a,"SSD read submit",r<0?-r:EIO);return NULL;}
    free_slot->pending=true;a->pending++;a->misses++;a->read_bytes+=bytes;
    free_slot->hash_next=a->weight_hash[bucket];a->weight_hash[bucket]=(unsigned)slot+1;
    return free_slot;
}
static asahi_weight *weight_get(ds4_asahi *a,uint64_t offset,uint64_t bytes) {
    uint64_t t=a->profile?now_ns():0, reads=a->profile_read_ns,gpu=a->gpu_ns;
    asahi_weight *w=weight_get_impl(a,offset,bytes);
    /* Read completion is timed separately, including waits inside eviction. */
    if(a->profile)a->profile_cache_ns+=now_ns()-t-(a->profile_read_ns-reads)-(a->gpu_ns-gpu);
    return w;
}
static void put(void *p,uint64_t value,unsigned size) {memcpy(p,&value,size);}
static void pipeline(ds4_asahi *a,unsigned slot,unsigned kernel,uint64_t args) {
    uint8_t *p=a->code.cpu+PIPELINE_OFF+slot*64;
    put(p,0x1dull|(32ull<<20)|((args>>2)<<26),8);p+=8;
    put(p,0x4dull|(0x24ull<<10),4);p+=4;
    put(p,0x0dull|(3ull<<10)|((uint64_t)(kernel*KERNEL_STRIDE)<<16),6);p+=6;
    /* Register count is in groups of eight 16-bit registers. Quantized Q8
     * reduction uses r27, so reserve 64 half-registers (32 full registers). */
    put(p,0x8dull|(8ull<<8),4);p+=4;put(p,0x88,2);
}
static uint32_t *dispatch(uint32_t *s,unsigned pipeline,unsigned count) {
    *s++=2;*s++=PIPELINE_OFF+pipeline*64;
    *s++=count;*s++=1;*s++=1;*s++=32;*s++=1;*s++=1;
    *s++=0x600fffff;return s;
}
static void profile_submit(ds4_asahi *a,uint64_t ns) {
    a->gpu_ns+=ns;
    if(a->profile)a->profile_ns[a->batch_category]+=ns;
}
static bool batch_kick(ds4_asahi *a) {
    if(a->in_flight||!a->batch_slots)return true;
    uint8_t *m=a->scratch.cpu; uint64_t va=a->scratch.va;
    uint32_t *s=(uint32_t *)(m+0x20000)+a->batch_words;
    *s++=0x40000000;*s++=0;
    struct {struct drm_asahi_cmd_header h;struct drm_asahi_cmd_compute c;} cmd={
        .h={.cmd_type=DRM_ASAHI_CMD_COMPUTE,.size=sizeof(struct drm_asahi_cmd_compute),
            .vdm_barrier=DRM_ASAHI_BARRIER_NONE,.cdm_barrier=0},
        .c={.cdm_ctrl_stream_base=va+0x20000,.cdm_ctrl_stream_end=va+((uint8_t *)s-m)}};
    if(a->timestamp_handle) {
        memset(m+0x14000,0,16);
        cmd.c.ts.start=(struct drm_asahi_timestamp){.handle=a->timestamp_handle,.offset=0};
        cmd.c.ts.end=(struct drm_asahi_timestamp){.handle=a->timestamp_handle,.offset=8};
    }
    struct drm_asahi_sync signal={.sync_type=DRM_ASAHI_SYNC_SYNCOBJ,.handle=a->sync};
    struct drm_asahi_submit sub={.syncs=(uintptr_t)&signal,.out_sync_count=1,
        .queue_id=a->queue,.cmdbuf=(uintptr_t)&cmd,.cmdbuf_size=sizeof(cmd)};
    if(drmSyncobjReset(a->fd,&a->sync,1))return fail(a,"sync reset",errno);
    __sync_synchronize();uint64_t t=now_ns();
    if(!call(a,DRM_IOCTL_ASAHI_SUBMIT,&sub,"compute submit"))return false;
    a->batch_category=a->batch_mode?AG_OP_COUNT+3:a->batch_category;
    if(a->profile&&a->batch_mode)a->profile_calls[AG_OP_COUNT+3]++;
    profile_submit(a,now_ns()-t);a->calls++;a->in_flight=true;
    return true;
}
static bool batch_wait(ds4_asahi *a) {
    if(!a->in_flight)return true;
    uint64_t t=now_ns();
    if(drmSyncobjWait(a->fd,&a->sync,1,now_ns()+5000000000ull,
        DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,NULL))return fail(a,"compute wait",errno);
    profile_submit(a,now_ns()-t);__sync_synchronize();
    if(a->timestamp_handle) {
        uint64_t ticks[2];memcpy(ticks,a->scratch.cpu+0x14000,16);
        if(ticks[1]>=ticks[0]) {
            uint64_t ns=(uint64_t)((long double)(ticks[1]-ticks[0])*1e9L/a->timestamp_hz);
            a->device_ns+=ns;a->profile_device_ns[a->batch_category]+=ns;
        }
    }
    a->in_flight=false;a->batch_slots=a->batch_words=0;a->batch_seq++;
    return true;
}
static bool batch_flush(ds4_asahi *a) {return batch_kick(a)&&batch_wait(a);}
static bool batch_reserve(ds4_asahi *a,unsigned slots) {
    if(!batch_wait(a))return false;
    return a->batch_slots+slots<=BATCH_SLOTS || batch_flush(a);
}
static bool batch_finish_op(ds4_asahi *a,unsigned category) {
    a->batch_category=category;
    if(a->profile)a->profile_calls[category]++;
    return a->batch_mode || batch_flush(a);
}
bool ds4_asahi_batch_begin(ds4_asahi *a) {
    pthread_mutex_lock(&a->mutex);
    bool ok=!a->batch_mode&&!a->batch_slots;
    if(ok)a->batch_mode=!a->profile_ops;
    pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_flush(ds4_asahi *a) {
    pthread_mutex_lock(&a->mutex);bool ok=batch_flush(a);
    pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_batch_end(ds4_asahi *a) {
    pthread_mutex_lock(&a->mutex);bool ok=batch_flush(a);a->batch_mode=false;
    pthread_mutex_unlock(&a->mutex);return ok;
}
static bool execute(ds4_asahi *a,asahi_weight *w,uint32_t type,unsigned cols,unsigned rows,const float *x,const float *scales,float *out, uint64_t dx, uint64_t ds, uint64_t dy) {
    uint64_t t=now_ns();
    while(w->pending)if(!complete_read(a))return false;
    a->io_ns+=now_ns()-t;
    if(dx&&ds) {
        ds4_asahi_args args={.p={dy,w->bo.va,dx,ds,a->scratch.va+0x80000,0},.n={cols,rows}};
        bool ok=graph_dispatch_locked(a,type==8?AG_MAT_Q8:type==10?AG_MAT_Q2:AG_MAT_IQ2,&args,rows);
        if(ok)a->matvec_tiles++;
        return ok;
    }
    if(!batch_reserve(a,2))return false;
    unsigned slot=a->batch_slots;uint64_t va=a->scratch.va;
    uint8_t *m=a->scratch.cpu+ARGS_OFF+slot*256;
    if (!dx) memcpy(a->scratch.cpu+INPUT_OFF,x,cols*sizeof(float));
    put(m,w->bo.va,8);put(m+8,va+PARTIAL_OFF,8);put(m+16,dx?dx:va+INPUT_OFF,8);
    put(m+24,va+0x10000,8);put(m+32,va+0x11000,8);put(m+40,dy?dy:va+OUTPUT_OFF,8);
    put(m+48,cols/32-1,4);
    put(m+56,ds?ds:va+SCALE_OFF,8);
    unsigned bits=0;while((1u<<bits)!=cols)bits++;
    unsigned kernel=type==8?0:type==10?1:2;
    unsigned reduce=3+bits-5;
    if(scales || ds) {
        if(!ds) memcpy(a->scratch.cpu+SCALE_OFF,scales,(cols/(type==8?32:256))*sizeof(float));
        kernel+=14;
        reduce=type==8?17+bits-5:type==10?28+bits-8:36+bits-8;
    }
    uint64_t args=va+ARGS_OFF+slot*256;
    pipeline(a,slot,kernel,args);pipeline(a,slot+1,reduce,args);
    uint32_t *base=(uint32_t *)(a->scratch.cpu+0x20000),*s=base+a->batch_words;
    s=dispatch(s,slot,rows*(cols/32));s=dispatch(s,slot+1,rows);
    a->batch_words=s-base;a->batch_slots+=2;w->pinned=a->batch_seq;
    if(!batch_finish_op(a,AG_OP_COUNT+(type==8?0:type==10?1:2)))return false;
    a->matvec_tiles++;
    if(!dy) {if(!batch_flush(a))return false;memcpy(out,a->scratch.cpu+OUTPUT_OFF,rows*sizeof(float));}
    return true;
}
static uint64_t row_bytes(unsigned type,unsigned cols) {
    return type==8?(uint64_t)cols/32*34:type==10?(uint64_t)cols/256*84:
           type==16?(uint64_t)cols/256*66:0;
}
static bool shape(ds4_asahi *a,unsigned type,unsigned cols,unsigned rows) {
    if(!rows||cols<32||cols>32768||(cols&(cols-1))||!row_bytes(type,cols)||
       (type!=8&&cols%256))return fail(a,"unsupported Asahi matrix shape/type",EINVAL);
    return true;
}
static unsigned tile_rows(uint64_t rb,unsigned cols) {
    uint64_t n=SLOT_BYTES/rb;
    uint64_t scratch_rows=(SCRATCH_BYTES-PARTIAL_OFF)/(cols/32*16);
    if(n>scratch_rows)n=scratch_rows;
    if(n>4096)n=4096;
    return n&~31u;
}
bool ds4_asahi_prefetch(ds4_asahi *a,uint32_t type,uint64_t offset,uint32_t cols,uint32_t rows) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    if(a->error[0]||!shape(a,type,cols,rows))goto done;
    uint64_t rb=row_bytes(type,cols);unsigned tile=tile_rows(rb,cols);
    for(unsigned row=0;row<rows;) {
        unsigned n=rows-row;if(n>tile)n=tile;
        if(!weight_get(a,offset+row*rb,n*rb))goto done;
        row+=n;
    }
    ok=true;
done: pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_prefetch_range(ds4_asahi *a,uint64_t offset,uint64_t bytes) {
    pthread_mutex_lock(&a->mutex);bool ok=weight_get(a,offset,bytes)!=NULL;
    pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_cached(ds4_asahi *a,uint32_t type,uint64_t offset,uint32_t cols,uint32_t rows) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    uint64_t rb=row_bytes(type,cols);if(!rb)goto done;
    unsigned tile=tile_rows(rb,cols);if(!tile)goto done;
    for(unsigned row=0;row<rows;) {
        unsigned n=rows-row;if(n>tile)n=tile;
        uint64_t off=offset+row*rb,bytes=n*rb;bool found=false;
        for(unsigned slot=a->weight_hash[weight_bucket(off,bytes)];slot;slot=a->weights[slot-1].hash_next) {
            asahi_weight *w=&a->weights[slot-1];
            if(w->offset==off&&w->bytes==bytes){found=w->valid;break;}
        }
        if(!found)goto done;
        row+=n;
    }
    ok=true;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
static bool matvec(ds4_asahi *a,uint32_t type,uint64_t offset,uint32_t cols,uint32_t rows,const float *x,const float *scales,float *out) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    if(a->error[0]||!shape(a,type,cols,rows))goto done;
    uint64_t rb=row_bytes(type,cols);unsigned tile=tile_rows(rb,cols);
    for(unsigned row=0;row<rows;) {
        unsigned n=rows-row;if(n>tile)n=tile;
        asahi_weight *w=weight_get(a,offset+(uint64_t)row*rb,(uint64_t)n*rb);
        if(!w||!execute(a,w,type,cols,n,x,scales,out+row,0,0,0))goto done;
        row+=n;
    }
    ok=true;
done: pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_matvec(ds4_asahi *a,uint32_t type,uint64_t offset,uint32_t cols,uint32_t rows,const float *x,float *out) {
    return matvec(a,type,offset,cols,rows,x,NULL,out);
}
bool ds4_asahi_matvec_quantized(ds4_asahi *a,uint32_t type,uint64_t offset,uint32_t cols,uint32_t rows,const float *x,const float *scales,float *out) {
    return matvec(a,type,offset,cols,rows,x,scales,out);
}
void ds4_asahi_stats(ds4_asahi *a) {
    fprintf(stderr,"ds4: asahi: GPU submissions=%" PRIu64 " matvec tiles=%" PRIu64 " cache hits=%" PRIu64
        " misses=%" PRIu64 " evictions=%" PRIu64 " weight reads=%.3f GiB GPU+wait=%.3fs IO wait=%.3fs cache=%.2f/%.2f GiB reused=%" PRIu64 " allocations=%" PRIu64 "\n",
        a->calls,a->matvec_tiles,a->hits,a->misses,a->evictions,a->read_bytes/1073741824.0,a->gpu_ns/1e9,a->io_ns/1e9,
        a->allocated/1073741824.0,a->budget/1073741824.0,a->reused,a->cache_allocs);
}
void ds4_asahi_graph_lock(ds4_asahi *a) {pthread_mutex_lock(&a->graph_mutex);}
void ds4_asahi_graph_unlock(ds4_asahi *a) {pthread_mutex_unlock(&a->graph_mutex);}
void ds4_asahi_profile_begin(ds4_asahi *a) {
    if(!a->profile)return;
    memset(a->profile_ns,0,sizeof(a->profile_ns));
    memset(a->profile_calls,0,sizeof(a->profile_calls));
    memset(a->profile_device_ns,0,sizeof(a->profile_device_ns));
    a->profile_cache_ns=a->profile_read_ns=0;
    a->profile_reads=a->read_bytes;a->profile_misses=a->misses;
    a->profile_submits=a->calls;
    a->profile_device_start=a->device_ns;
    a->profile_start=now_ns();
}
void ds4_asahi_profile_end(ds4_asahi *a,unsigned pos) {
    if(!a->profile)return;
    uint64_t elapsed=now_ns()-a->profile_start,total=0;
    static const char *names[AG_OP_COUNT+4]={
        "fill","copy","add","embed","rms","quant","mat-small",
        "hc-split","hc-pre","hc-post","hc-head","swiglu","route",
        "rope","kv-quant","kv-store","index-qat","comp-update",
        "comp-pool","comp-roll","index-score","index-select",
        "attn-score","attn-softmax","attn-value","argmax","sample-init",
        "sample-sort","sample-probs","sample-pick","mat-q8","mat-q2","mat-iq2","pair-q8","pair-iq2","rms-rope","moe-hc-post","quant-pack","group-q8",
        "asm-q8","asm-q2","asm-iq2","batch"};
    for(unsigned i=0;i<AG_OP_COUNT+4;i++)total+=a->profile_ns[i];
    fprintf(stderr,"ds4: asahi profile pos=%u wall_ms=%.3f submit_wait_ms=%.3f cache_ms=%.3f read_completion_ms=%.3f other_ms=%.3f submissions=%" PRIu64 " read_MiB=%.3f misses=%" PRIu64 " device_ms=%.3f\n",
        pos,elapsed/1e6,total/1e6,a->profile_cache_ns/1e6,a->profile_read_ns/1e6,
        ((double)elapsed-total-a->profile_cache_ns-a->profile_read_ns)/1e6,
        a->calls-a->profile_submits,(a->read_bytes-a->profile_reads)/1048576.0,a->misses-a->profile_misses,
        (a->device_ns-a->profile_device_start)/1e6);
    for(unsigned i=0;i<AG_OP_COUNT+4;i++)if(a->profile_calls[i])
        fprintf(stderr,"ds4: asahi profile op=%s calls=%" PRIu64 " submit_wait_ms=%.3f device_ms=%.3f\n",
            names[i],a->profile_calls[i],a->profile_ns[i]/1e6,a->profile_device_ns[i]/1e6);
}
bool ds4_asahi_buffer_alloc(ds4_asahi *a, ds4_asahi_buffer *b, uint64_t bytes) {
    pthread_mutex_lock(&a->mutex);
    bytes=(bytes+16383)&~16383ull;
    bool ok=bytes && bytes<=a->buffer_end-a->buffer_next;
    if(ok)ok=bo_alloc(a,b,bytes,a->buffer_next);
    else fail(a,"graph GPU address space",ENOMEM);
    if(ok)a->buffer_next+=bytes;
    pthread_mutex_unlock(&a->mutex);return ok;
}
void ds4_asahi_buffer_free(ds4_asahi *a, ds4_asahi_buffer *b) {
    pthread_mutex_lock(&a->mutex);
    (void)batch_flush(a);
    if(b->handle && b->va+b->bytes==a->buffer_next)a->buffer_next=b->va;
    bo_free(a,b);pthread_mutex_unlock(&a->mutex);
}
uint64_t ds4_asahi_weight(ds4_asahi *a, uint64_t offset, uint64_t bytes) {
    pthread_mutex_lock(&a->mutex);uint64_t va=0;
    asahi_weight *w=weight_get(a,offset,bytes);
    if(w){while(w->pending)if(!complete_read(a))goto done;
        /* Finish any submitted work before handing its scratch storage back
         * to the command encoder. Dispatch itself pins the returned range. */
        if(!batch_wait(a))goto done;
        va=w->bo.va;}
done: pthread_mutex_unlock(&a->mutex);return va;
}
static bool graph_dispatch_locked(ds4_asahi *a,enum ds4_asahi_op op,
                                  const ds4_asahi_args *args,uint32_t threads) {
    if(a->error[0] || (unsigned)op>=AG_OP_COUNT || !threads)return false;
    if(op==AG_RMS||op==AG_RMS_ROPE||op==AG_QUANT||op==AG_QUANT_PACK||op==AG_ROUTE||op==AG_KV_QUANT||op==AG_MAT_SMALL||op==AG_ARGMAX)threads*=32;
    else if(op==AG_MAT_Q8||op==AG_MAT_Q2||op==AG_MAT_IQ2||op==AG_PAIR_Q8||op==AG_PAIR_IQ2||op==AG_GROUP_Q8)threads*=8;
    if(!batch_reserve(a,1))return false;
    for(unsigned i=0;i<12;i++)if(args->p[i]>=a->cache_base&&args->p[i]<a->cache_base+SLOTS*SLOT_BYTES) {
        asahi_weight *w=&a->weights[(args->p[i]-a->cache_base)/SLOT_BYTES];
        w->pinned=a->batch_seq;
    }
    unsigned slot=a->batch_slots;uint64_t uniform=a->scratch.va+ARGS_OFF+slot*256;
    uint8_t *m=a->scratch.cpu+ARGS_OFF+slot*256;
    memcpy(m+16,args,sizeof(*args));put(m,uniform+16,8);
    uint8_t *p=a->code.cpu+PIPELINE_OFF+slot*64;
    put(p,0x1dull|(4ull<<20)|((uniform>>2)<<26),8);p+=8;
    put(p,0x4dull|(0x24ull<<10),4);p+=4;
    uint64_t pc=(32u<<20)+graph_kernels[op].offset+graph_kernels[op].main_offset;
    put(p,0x0dull|(3ull<<10)|(pc<<16),6);p+=6;
    put(p,0x8dull|((uint64_t)((graph_kernels[op].regs+7)/8)<<8),4);p+=4;
    put(p,0x88,2);
    uint32_t *base=(uint32_t *)(a->scratch.cpu+0x20000);
    uint32_t *s=dispatch(base+a->batch_words,slot,threads);
    a->batch_words=s-base;a->batch_slots++;
    return batch_finish_op(a,op);
}
bool ds4_asahi_dispatch(ds4_asahi *a,enum ds4_asahi_op op,
                       const ds4_asahi_args *args,uint32_t threads) {
    pthread_mutex_lock(&a->mutex);bool ok=graph_dispatch_locked(a,op,args,threads);
    pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_matvec_device(ds4_asahi *a,uint32_t type,uint64_t offset,
                            uint32_t cols,uint32_t rows,uint64_t x,
                            uint64_t scales,uint64_t out) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    if(a->error[0]||!shape(a,type,cols,rows))goto done;
    uint64_t rb=row_bytes(type,cols);unsigned tile=tile_rows(rb,cols);
    for(unsigned row=0;row<rows;) {
        unsigned n=rows-row;if(n>tile)n=tile;
        asahi_weight *w=weight_get(a,offset+(uint64_t)row*rb,(uint64_t)n*rb);
        if(!w||!execute(a,w,type,cols,n,NULL,NULL,NULL,x,scales,out+4ull*row))goto done;
        row+=n;
    }
    ok=true;
done: pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_matvec_pair_device(ds4_asahi *a,uint32_t type,
                            uint64_t gate_offset,uint64_t up_offset,
                            uint32_t cols,uint32_t rows,uint64_t x,
                            uint64_t scales,uint64_t out,float clamp,
                            uint64_t route_weights,unsigned expert) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    if(a->error[0]||!shape(a,type,cols,rows)||(type!=8&&type!=16))goto done;
    uint64_t rb=row_bytes(type,cols);unsigned tile=tile_rows(rb,cols);
    uint64_t pair_limit=(a->budget/2/rb)&~31ull;
    if(tile>pair_limit)tile=pair_limit;
    if(!tile){fail(a,"weight cache cannot hold a matrix pair",ENOMEM);goto done;}
    for(unsigned row=0;row<rows;) {
        unsigned n=rows-row;if(n>tile)n=tile;
        asahi_weight *g=weight_get(a,gate_offset+row*rb,n*rb);
        if(!g)goto done;
        g->holds++;
        asahi_weight *u=weight_get(a,up_offset+row*rb,n*rb);
        if(!u){g->holds--;goto done;}
        u->holds++;
        while(g->pending||u->pending)if(!complete_read(a)){g->holds--;u->holds--;goto done;}
        ds4_asahi_args args={.p={out+row*4ull,g->bo.va,x,scales,a->scratch.va+0x80000,
            0,u->bo.va,route_weights},.n={cols,n,expert},.f={clamp}};
        bool dispatched=graph_dispatch_locked(a,type==8?AG_PAIR_Q8:AG_PAIR_IQ2,&args,n);
        g->holds--;u->holds--;
        if(!dispatched)goto done;
        a->matvec_tiles++;row+=n;
    }
    ok=true;
done: pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_matvec_grouped_device(ds4_asahi *a,uint64_t offset,
                            uint32_t cols,uint32_t rows,unsigned groups,
                            uint64_t x,uint64_t scales,uint64_t out) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    uint64_t bytes=row_bytes(8,cols)*rows,allocation=(bytes+16383)&~16383ull;
    if(a->error[0]||!shape(a,8,cols,rows)||!groups||groups>8||bytes>SLOT_BYTES)goto done;
    unsigned cap=a->budget/allocation;if(cap>8)cap=8;
    if(!cap){fail(a,"grouped matrix exceeds weight cache",ENOMEM);goto done;}
    for(unsigned first=0;first<groups;) {
        unsigned n=groups-first;if(n>cap)n=cap;
        asahi_weight *w[8]={0};bool ready=true;
        ds4_asahi_args args={.p={out+(uint64_t)first*rows*4,0,x+(uint64_t)first*cols,
            scales+(uint64_t)first*(cols/32)*4},.n={cols,rows,n}};
        for(unsigned i=0;i<n;i++) {
            w[i]=weight_get(a,offset+(first+i)*bytes,bytes);
            if(!w[i]){ready=false;break;}
            w[i]->holds++;args.p[4+i]=w[i]->bo.va;
        }
        for(unsigned i=0;ready&&i<n;i++)while(w[i]->pending)if(!complete_read(a)){ready=false;break;}
        if(ready)ready=graph_dispatch_locked(a,AG_GROUP_Q8,&args,n*rows);
        for(unsigned i=0;i<n;i++)if(w[i])w[i]->holds--;
        if(!ready)goto done;
        a->matvec_tiles+=n;first+=n;
    }
    ok=true;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
void ds4_asahi_close(ds4_asahi *a) {
    if(!a)return;
    (void)batch_flush(a);
    if(a->ring_ready) {
        (void)drain(a);io_uring_queue_exit(&a->ring);
    }
    if(a->calls)ds4_asahi_stats(a);
    if(a->queue) {struct drm_asahi_queue_destroy q={.queue_id=a->queue};ioctl(a->fd,DRM_IOCTL_ASAHI_QUEUE_DESTROY,&q);}
    if(a->sync)drmSyncobjDestroy(a->fd,a->sync);
    if(a->weights)for(unsigned i=0;i<SLOTS;i++)bo_free(a,&a->weights[i].bo);
    if(a->timestamp_handle) {
        struct drm_asahi_gem_bind_object o={.op=DRM_ASAHI_BIND_OBJECT_OP_UNBIND,.object_handle=a->timestamp_handle};
        ioctl(a->fd,DRM_IOCTL_ASAHI_GEM_BIND_OBJECT,&o);
    }
    bo_free(a,&a->graph_code);bo_free(a,&a->scratch);bo_free(a,&a->code);
    if(a->vm) {struct drm_asahi_vm_destroy vm={.vm_id=a->vm};ioctl(a->fd,DRM_IOCTL_ASAHI_VM_DESTROY,&vm);}
    if(a->fd>=0)close(a->fd);
    free(a->weights);pthread_mutex_destroy(&a->mutex);pthread_mutex_destroy(&a->graph_mutex);free(a);
}
#define __device__ static
#define __constant__
#include "ds4_iq2_tables_cuda.inc"
ds4_asahi *ds4_asahi_open(int model_fd,uint64_t model_bytes,uint64_t cache_bytes,char *err,size_t errlen) {
    ds4_asahi *a=calloc(1,sizeof(*a));
    if(!a){if(errlen)snprintf(err,errlen,"Asahi context: out of memory");return NULL;}
    a->fd=-1;a->model_fd=model_fd;a->model_bytes=model_bytes;a->batch_seq=1;
    const char *profile=getenv("DS4_ASAHI_PROFILE");
    a->profile=profile && strcmp(profile,"0")!=0;
    a->profile_ops=profile && !strcmp(profile,"ops");
    pthread_mutex_init(&a->mutex,NULL);pthread_mutex_init(&a->graph_mutex,NULL);
    a->budget=cache_bytes?cache_bytes:24ull<<30;
    if(a->budget<SLOT_BYTES) {fail(a,"Asahi cache requires at least 16 MiB",EINVAL);goto bad;}
    a->weights=calloc(SLOTS,sizeof(*a->weights));if(!a->weights){fail(a,"cache metadata",ENOMEM);goto bad;}
    /* Render node numbers are not stable; identify the actual Asahi driver. */
    for(int i=128;i<144;i++) {
        char path[64];snprintf(path,sizeof(path),"/dev/dri/renderD%d",i);
        int fd=open(path,O_RDWR|O_CLOEXEC);if(fd<0)continue;
        drmVersionPtr v=drmGetVersion(fd);bool found=v&&!strcmp(v->name,"asahi");
        if(v)drmFreeVersion(v);
        if(found){a->fd=fd;break;}close(fd);
    }
    if(a->fd<0){fail(a,"Asahi render node",ENODEV);goto bad;}
    struct drm_asahi_params_global p={0};
    struct drm_asahi_get_params gp={.pointer=(uintptr_t)&p,.size=sizeof(p)};
    if(!call(a,DRM_IOCTL_ASAHI_GET_PARAMS,&gp,"GPU parameters"))goto bad;
    if(p.gpu_generation!=13||p.gpu_variant=='G'){fail(a,"requires M1 Pro/Max/Ultra G13X",ENOTSUP);goto bad;}
    uint64_t kernel_size=p.vm_kernel_min_size;if(kernel_size<(32ull<<30))kernel_size=32ull<<30;
    struct drm_asahi_vm_create vm={.kernel_start=p.vm_end-kernel_size,.kernel_end=p.vm_end};
    if(!call(a,DRM_IOCTL_ASAHI_VM_CREATE,&vm,"VM create"))goto bad;
    a->vm=vm.vm_id;a->shader_base=(p.vm_start+0xffffffffull)&~0xffffffffull;
    if(a->shader_base<(1ull<<36))a->shader_base=1ull<<36;
    a->cache_base=a->shader_base+(4ull<<30)+(256ull<<20);
    if(a->cache_base+SLOTS*SLOT_BYTES+(1ull<<30)>vm.kernel_start){fail(a,"GPU VA window too small",ENOMEM);goto bad;}
    a->buffer_next=a->cache_base+SLOTS*SLOT_BYTES; a->buffer_end=vm.kernel_start;
    if(!bo_alloc(a,&a->graph_code,4u<<20,a->shader_base+(32u<<20))||
       !bo_alloc(a,&a->code,CODE_BYTES,a->shader_base)||
       !bo_alloc(a,&a->scratch,SCRATCH_BYTES,a->shader_base+(4ull<<30)))goto bad;
    if(a->profile&&p.command_timestamp_frequency_hz) {
        struct drm_asahi_gem_bind_object o={.op=DRM_ASAHI_BIND_OBJECT_OP_BIND,
            .flags=DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS,.handle=a->scratch.handle,
            .offset=0x14000,.range=16384};
        if(ioctl(a->fd,DRM_IOCTL_ASAHI_GEM_BIND_OBJECT,&o)==0) {
            a->timestamp_handle=o.object_handle;a->timestamp_hz=p.command_timestamp_frequency_hz;
        } else fprintf(stderr,"ds4: Asahi device timestamps unavailable: %s\n",strerror(errno));
    }
    for(unsigned i=0;i<sizeof(asahi_kernels)/sizeof(asahi_kernels[0]);i++)
        memcpy(a->code.cpu+i*KERNEL_STRIDE,asahi_kernels[i].data,asahi_kernels[i].bytes);
    for(unsigned i=0;i<AG_OP_COUNT;i++)
        memcpy(a->graph_code.cpu+graph_kernels[i].offset,graph_kernels[i].data,graph_kernels[i].bytes);
    memcpy(a->scratch.cpu+0x10000,cuda_iq2xxs_grid,sizeof(cuda_iq2xxs_grid));
    memcpy(a->scratch.cpu+0x11000,cuda_ksigns_iq2xs,sizeof(cuda_ksigns_iq2xs));
    for(unsigned g=0;g<256;g++)for(unsigned s=0;s<128;s++)for(unsigned j=0;j<8;j++) {
        int v=(cuda_iq2xxs_grid[g]>>(j*8))&255;
        if((cuda_ksigns_iq2xs[s]>>j)&1)v=-v;
        a->scratch.cpu[0x80000+(g*128+s)*8+j]=(int8_t)v;
    }
    struct drm_asahi_queue_create q={.vm_id=a->vm,.priority=DRM_ASAHI_PRIORITY_LOW,.usc_exec_base=a->shader_base};
    if(!call(a,DRM_IOCTL_ASAHI_QUEUE_CREATE,&q,"queue create"))goto bad;
    a->queue=q.queue_id;
    if(drmSyncobjCreate(a->fd,0,&a->sync)){fail(a,"sync create",errno);goto bad;}
    int r=io_uring_queue_init(256,&a->ring,0);if(r){fail(a,"io_uring init",-r);goto bad;}
    a->ring_ready=true;
    fprintf(stderr,"ds4: native Asahi G13%c: %.2f GiB bounded weight cache; SSD streaming; native graph compute\n",
            p.gpu_variant,a->budget/1073741824.0);
    return a;
bad:
    if(errlen)snprintf(err,errlen,"%s",a->error);
    ds4_asahi_close(a);return NULL;
}

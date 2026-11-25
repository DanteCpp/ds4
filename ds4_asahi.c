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
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define __device__ static
#define __constant__
#include "ds4_iq2_tables_cuda.inc"

#define SLOT_BYTES (16ull << 20)
#define SLOTS 16384u
#define HASH_SIZE 32768u
#define BATCH_SLOTS 512u
#define ARENAS 4u
#define READ_RING 4096u
#define PIPELINE_STRIDE 256u
#define GRAPH_ARGS_STRIDE 1024u
#define ARGS_OFF 0x100000u
#define SCRATCH_BYTES (32ull << 20)
#define INPUT_OFF (2u << 20)
#define OUTPUT_OFF (2560u << 10)
#define PARTIAL_OFF (4u << 20)
#define CODE_BYTES (16u << 20)
#define KERNEL_STRIDE (256u << 10)
#define PIPELINE_OFF (15u << 20)
#define SCALE_OFF (2432u << 10)

typedef ds4_asahi_buffer asahi_bo;
typedef struct {
    asahi_bo bo;
    uint64_t offset, bytes, used;
    bool valid, pending, resident;
    unsigned hash_next, pieces;
    unsigned holds, expert, part;
    uint64_t pinned;
} asahi_weight;
typedef struct {uint64_t begin,end,stride,width;bool write;} asahi_access;
struct ds4_asahi {
    int fd, model_fd;
    uint32_t vm, queue;
    struct {uint32_t sync; bool in_flight; uint64_t seq; unsigned category;} arena[ARENAS];
    unsigned active_arena;
    uint64_t done_seq;
    uint32_t timestamp_handle;
    uint64_t timestamp_hz, device_ns, profile_device_start;
    uint64_t shader_base, cache_base, model_bytes, budget, allocated, clock;
    asahi_bo code, scratch, graph_code, graph_args, lut_tables;
    uint64_t buffer_next, buffer_end;
    asahi_weight *weights;
    unsigned weight_hash[HASH_SIZE];
    struct {uint64_t offset[3],bytes[3];bool valid;} expert_layout[64];
    struct {unsigned slots[3];uint32_t hotness;uint64_t used;} expert[64*256];
    uint64_t route_tokens, hotness_decay, decode_tokens;
    unsigned resident_slots[SLOTS], resident_count;
    unsigned slot_end;  /* one past the highest cache slot that has held a GEM allocation */
    asahi_weight *layer_hold[2][256*3];  /* prefill next-layer prefetch, by layer parity */
    unsigned layer_hold_n[2];
    bool batch_mode, profile_ops, legacy_table_ready, manual_barriers;
    bool lut_gate, lut_down;
    unsigned batch_slots, batch_words, batch_category;
    asahi_access access[256];
    unsigned access_count;
    uint64_t batch_seq, reused, cache_allocs;
    struct io_uring ring;
    bool ring_ready, keep_file_cache;
    unsigned pending, staged_count;  /* pending counts outstanding read pieces */
    uint64_t read_chunk;
    asahi_weight *staged[18];  /* At most six selected gate/up/down triples. */
    bool grouping_reads;
    uint64_t read_submissions, profile_read_submissions;
    pthread_mutex_t mutex, graph_mutex;
    char error[256];
    uint64_t calls, matvec_tiles, hits, misses, evictions, read_bytes, gpu_ns, io_ns;
    bool profile;
    uint64_t profile_start, profile_reads, profile_misses, profile_submits;
    uint64_t profile_allocs, profile_reused, profile_evictions;
    uint64_t profile_cache_ns, profile_read_ns;
    unsigned profile_moe_splits, profile_moe_early_experts;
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
uint32_t ds4_asahi_payload_version(const ds4_asahi *a) {
    /* The FP32 lookup reductions change logits and the subsequent KV state. */
    return 0xa5000004u | (a->lut_gate ? 0x100u : 0u) | (a->lut_down ? 0x200u : 0u);
}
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
/* Each weight read is split into read_chunk pieces so that many requests
 * are in flight at once. On this storage stack (btrfs zstd + dm-crypt) one
 * request runs at ~0.6 GB/s, while 16 concurrent 1-2 MiB requests reach
 * 6-7 GB/s. user_data encodes the weight index and piece number. */
static bool finish_read(ds4_asahi *a,struct io_uring_cqe *cqe) {
    uint64_t data=cqe->user_data;int res=cqe->res;
    io_uring_cqe_seen(&a->ring,cqe);a->pending--;
    asahi_weight *w=&a->weights[data>>16];unsigned piece=data&0xffff;
    uint64_t begin=(uint64_t)piece*a->read_chunk,len=w->bytes-begin;
    if(len>a->read_chunk)len=a->read_chunk;
    bool last=--w->pieces==0;
    if(last)w->pending=false;
    if(res<0)return fail(a,"SSD read",-res);
    size_t done=(size_t)res;
    while(done<len) {
        ssize_t n=pread(a->model_fd,w->bo.cpu+begin+done,len-done,w->offset+begin+done);
        if(n<0 && errno==EINTR)continue;
        if(n<=0)return fail(a,"short SSD read",n<0?errno:EIO);
        done+=n;
    }
    if(!last)return true;
    w->valid=true;
    /* By default the page cache keeps the file pages as a second-level
     * cache, as the macOS unified buffer cache does for Metal. */
    if(!a->keep_file_cache)posix_fadvise(a->model_fd,w->offset,w->bytes,POSIX_FADV_DONTNEED);
    return true;
}
/* Refresh readiness without waiting for a missing expert. Completion records
 * may already be queued after the shared expert's work was submitted. */
static bool poll_reads(ds4_asahi *a) {
    uint64_t t=now_ns();bool ok=true;
    while(a->pending) {
        struct io_uring_cqe *cqe=NULL;
        int r=io_uring_peek_cqe(&a->ring,&cqe);
        if(r==-EAGAIN)break;
        if(r<0){ok=fail(a,"SSD read poll",-r);break;}
        if(!finish_read(a,cqe)){ok=false;break;}
    }
    uint64_t elapsed=now_ns()-t;a->io_ns+=elapsed;
    if(a->profile)a->profile_read_ns+=elapsed;
    return ok;
}
/* Pending cache entries protect the mappings as soon as they are staged.
 * Preserve cache lookup/eviction order but send gate/up before down. The
 * pending limit keeps every staged piece within the submission ring. */
static unsigned read_pieces(const ds4_asahi *a,uint64_t bytes) {
    return (unsigned)((bytes+a->read_chunk-1)/a->read_chunk);
}
static bool submit_staged_reads(ds4_asahi *a) {
    unsigned count = a->staged_count, sqes = 0;
    if (!count) return true;
    for (unsigned i = 0; i < count; i++) sqes += a->staged[i]->pieces;
    if (io_uring_sq_space_left(&a->ring) < sqes) {
        for (unsigned i = 0; i < count; i++) a->staged[i]->pending = false;
        a->pending -= sqes;
        a->staged_count = 0;
        return fail(a, "SSD submission queue full", EBUSY);
    }
    for (unsigned phase = 0; phase < 2; phase++) {
        for (unsigned i = 0; i < count; i++) {
            asahi_weight *w = a->staged[i];
            if ((w->part == 2) != phase) continue;
            uint64_t index = (uint64_t)(w - a->weights);
            for (unsigned piece = 0; piece < w->pieces; piece++) {
                uint64_t begin = (uint64_t)piece * a->read_chunk, len = w->bytes - begin;
                if (len > a->read_chunk) len = a->read_chunk;
                struct io_uring_sqe *sqe = io_uring_get_sqe(&a->ring);
                assert(sqe); /* Capacity checked under the sole producer's mutex. */
                io_uring_prep_read(sqe, a->model_fd, w->bo.cpu + begin, (unsigned)len, w->offset + begin);
                sqe->flags |= IOSQE_ASYNC;
                sqe->user_data = index << 16 | piece;
            }
        }
    }
    a->staged_count = 0;
    while (sqes) {
        int n = io_uring_submit(&a->ring);
        if (n == -EINTR) continue;
        if (n <= 0) {
            /* No CQEs will arrive for the unsubmitted tail. */
            a->pending -= sqes;
            return fail(a, "SSD read submit", n < 0 ? -n : EIO);
        }
        a->read_submissions++;
        sqes -= (unsigned)n;
    }
    return true;
}
static bool complete_read(ds4_asahi *a) {
    /* Run preceding GPU work while waiting for a missing weight. Its command
     * arguments and referenced cache buffers remain immutable until wait. */
    if (!submit_staged_reads(a)) return false;
    if(a->batch_slots&&!batch_kick(a))return false;
    uint64_t t=now_ns();
    struct io_uring_cqe *cqe=NULL;struct __kernel_timespec timeout={.tv_sec=30};
    int r=io_uring_wait_cqe_timeout(&a->ring,&cqe,&timeout);
    bool ok=r<0?fail(a,"SSD read wait",-r):finish_read(a,cqe);
    uint64_t elapsed=now_ns()-t;a->io_ns+=elapsed;
    if(a->profile)a->profile_read_ns+=elapsed;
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
static void weight_expert(ds4_asahi *a,asahi_weight *w) {
    for(unsigned l=0;l<64;l++)if(a->expert_layout[l].valid)for(unsigned t=0;t<3;t++) {
        uint64_t base=a->expert_layout[l].offset[t],bytes=a->expert_layout[l].bytes[t];
        if(w->bytes==bytes&&w->offset>=base&&(w->offset-base)%bytes==0&&(w->offset-base)/bytes<256) {
            unsigned id=l*256+(w->offset-base)/bytes;
            w->expert=id+1;w->part=t;a->expert[id].slots[t]=(unsigned)(w-a->weights)+1;
            a->expert[id].used=w->used;return;
        }
    }
}
static bool weight_busy(ds4_asahi *a,const asahi_weight *w) {
    return w->resident||w->pending||w->holds||w->pinned>a->done_seq;
}
static bool expert_busy(ds4_asahi *a,const asahi_weight *w) {
    if(!w->expert)return weight_busy(a,w);
    for(unsigned t=0;t<3;t++) {
        unsigned slot=a->expert[w->expert-1].slots[t];
        if(slot&&weight_busy(a,&a->weights[slot-1]))return true;
    }
    return false;
}
static bool colder(ds4_asahi *a,const asahi_weight *x,const asahi_weight *y) {
    if(!y)return true;
    uint32_t hx=x->expert?a->expert[x->expert-1].hotness:0;
    uint32_t hy=y->expert?a->expert[y->expert-1].hotness:0;
    uint64_t ux=x->expert?a->expert[x->expert-1].used:x->used;
    uint64_t uy=y->expert?a->expert[y->expert-1].used:y->used;
    return hx<hy||(hx==hy&&ux<uy);
}
static void weight_discard(ds4_asahi *a,asahi_weight *w) {
    if(w->bytes){weight_unlink(a,w);a->evictions++;}
    /* Keep the GEM allocation in a free pool. Evict all three expert ranges
     * atomically, then recycle their mappings as the next triple is read. */
    asahi_bo bo=w->bo;memset(w,0,sizeof(*w));w->bo=bo;
}
static void expert_discard(ds4_asahi *a,asahi_weight *w) {
    if(!w->expert){weight_discard(a,w);return;}
    unsigned id=w->expert-1;
    for(unsigned t=0;t<3;t++) {
        unsigned slot=a->expert[id].slots[t];
        if(slot)weight_discard(a,&a->weights[slot-1]);
        a->expert[id].slots[t]=0;
    }
}
bool ds4_asahi_expert_layout(ds4_asahi *a,unsigned layer,const uint64_t offsets[3],const uint64_t bytes[3]) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    if(layer>=64)goto done;
    if(a->expert_layout[layer].valid) {
        ok=!memcmp(a->expert_layout[layer].offset,offsets,3*sizeof(uint64_t))&&
           !memcmp(a->expert_layout[layer].bytes,bytes,3*sizeof(uint64_t));
        goto done;
    }
    for(unsigned t=0;t<3;t++)if(!bytes[t]||offsets[t]>a->model_bytes||bytes[t]>(a->model_bytes-offsets[t])/256)goto done;
    memcpy(a->expert_layout[layer].offset,offsets,3*sizeof(uint64_t));
    memcpy(a->expert_layout[layer].bytes,bytes,3*sizeof(uint64_t));a->expert_layout[layer].valid=true;
    for(unsigned i=0;i<SLOTS;i++)if(a->weights[i].bytes&&!a->weights[i].expert)weight_expert(a,&a->weights[i]);
    ok=true;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
void ds4_asahi_note_routes(ds4_asahi *a,unsigned layer,const int ids[6]) {
    pthread_mutex_lock(&a->mutex);
    if(layer<64) {
        if(!layer) {
            a->route_tokens++;
            if(!a->hotness_decay)a->hotness_decay=a->route_tokens;
            if(a->route_tokens-a->hotness_decay>=16) {
                for(unsigned i=0;i<64*256;i++)a->expert[i].hotness>>=1;
                a->hotness_decay=a->route_tokens;
            }
        }
        for(unsigned e=0;e<6;e++)if(ids[e]>=0&&ids[e]<256) {
            uint32_t *h=&a->expert[layer*256+ids[e]].hotness;
            if(*h<UINT32_MAX)(*h)++;
        }
    }
    pthread_mutex_unlock(&a->mutex);
}
static asahi_weight *weight_get_impl(ds4_asahi *a,uint64_t offset,uint64_t bytes) {
    if (a->error[0]) return NULL;
    if(!bytes||bytes>SLOT_BYTES || offset>a->model_bytes || bytes>a->model_bytes-offset) {
        fail(a,"weight range",EINVAL);return NULL;
    }
    unsigned bucket=weight_bucket(offset,bytes);
    for(unsigned slot=a->weight_hash[bucket];slot;slot=a->weights[slot-1].hash_next) {
        asahi_weight *w=&a->weights[slot-1];
        if(w->offset==offset&&w->bytes==bytes){w->used=++a->clock;if(w->expert)a->expert[w->expert-1].used=w->used;a->hits++;return w;}
    }
    uint64_t alloc=(bytes+16383)&~16383ull;
    /* Submit work before doing host allocation/binding and read submission. */
    if(a->batch_slots&&!batch_kick(a))return NULL;
    asahi_weight *free_slot=NULL;
    for(;;) {
        /* One pass over the slots in use: an idle GEM allocation of this
         * size wins; otherwise remember the first unbound slot and the
         * coldest evictable slot (any size, and of this size). The busy
         * check only runs for slots colder than the current candidates. */
        asahi_weight *unbound=NULL,*old=NULL,*reuse=NULL;
        for(unsigned i=0;i<a->slot_end;i++) {
            asahi_weight *w=&a->weights[i];
            if(!w->bo.handle){if(!unbound)unbound=w;continue;}
            if(!w->bytes){if(w->bo.bytes==alloc){free_slot=w;break;}continue;}
            bool c_old=colder(a,w,old),c_reuse=w->bo.bytes==alloc&&colder(a,w,reuse);
            if((c_old||c_reuse)&&!expert_busy(a,w)){if(c_old)old=w;if(c_reuse)reuse=w;}
        }
        if(free_slot)break;
        if(!unbound&&a->slot_end<SLOTS)unbound=&a->weights[a->slot_end];
        if(unbound&&a->allocated+alloc<=a->budget){free_slot=unbound;break;}
        /* Reuse an equally sized GEM allocation without unbinding or
         * remapping it. Pending reads and queued GPU users are excluded. */
        if(reuse)old=reuse;
        if(!old) {
            if(a->batch_slots||a->batch_seq-1>a->done_seq){if(!batch_flush(a))return NULL;continue;}
            if(a->pending&&complete_read(a))continue;
            fail(a,"weight cache has no available slot",ENOMEM);return NULL;
        }
        expert_discard(a,old);
        if(old->bo.bytes==alloc) {
            asahi_bo bo=old->bo;memset(old,0,sizeof(*old));old->bo=bo;
            free_slot=old;break;
        }
        a->allocated-=old->bo.bytes;bo_free(a,&old->bo);
        memset(old,0,sizeof(*old));
    }
    uint64_t slot=(uint64_t)(free_slot-a->weights);
    if(!free_slot->bo.handle) {
        if(!bo_alloc(a,&free_slot->bo,alloc,a->cache_base+slot*SLOT_BYTES))return NULL;
        if(slot>=a->slot_end)a->slot_end=(unsigned)slot+1;
        a->allocated+=alloc;a->cache_allocs++;
    }
    else a->reused++;
    free_slot->offset=offset;free_slot->bytes=bytes;free_slot->used=++a->clock;
    weight_expert(a,free_slot);
    unsigned pieces=read_pieces(a,bytes);
    while(a->pending+pieces>READ_RING-16)if(!complete_read(a))return NULL;
    free_slot->pending=true;free_slot->pieces=pieces;a->pending+=pieces;a->misses++;a->read_bytes+=bytes;
    assert(a->staged_count < sizeof(a->staged) / sizeof(a->staged[0]));
    a->staged[a->staged_count++] = free_slot;
    if (!a->grouping_reads && !submit_staged_reads(a)) return NULL;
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
    uint8_t *p=a->code.cpu+PIPELINE_OFF+slot*PIPELINE_STRIDE;
    put(p,0x1dull|(32ull<<20)|((args>>2)<<26),8);p+=8;
    put(p,0x4dull|(0x24ull<<10),4);p+=4;
    put(p,0x0dull|(3ull<<10)|((uint64_t)(kernel*KERNEL_STRIDE)<<16),6);p+=6;
    /* Register count is in groups of eight 16-bit registers. Quantized Q8
     * reduction uses r27, so reserve 64 half-registers (32 full registers). */
    put(p,0x8dull|(8ull<<8),4);p+=4;put(p,0x88,2);
}
static uint32_t *dispatch(uint32_t *s,unsigned pipeline,unsigned count,bool fence) {
    *s++=2;*s++=PIPELINE_OFF+pipeline*PIPELINE_STRIDE;
    *s++=count;*s++=1;*s++=1;*s++=32;*s++=1;*s++=1;
    if(fence)*s++=0x600fffff;
    return s;
}
static void profile_submit(ds4_asahi *a,uint64_t ns,unsigned category) {
    a->gpu_ns+=ns;
    if(a->profile)a->profile_ns[category]+=ns;
}
static bool arena_wait(ds4_asahi *a,unsigned arena) {
    if(!a->arena[arena].in_flight)return true;
    uint64_t t=now_ns();unsigned category=a->arena[arena].category;
    if(drmSyncobjWait(a->fd,&a->arena[arena].sync,1,now_ns()+5000000000ull,
        DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,NULL))return fail(a,"compute wait",errno);
    profile_submit(a,now_ns()-t,category);__sync_synchronize();
    if(a->timestamp_handle) {
        uint64_t ticks[2];memcpy(ticks,a->scratch.cpu+0x14000+arena*16,16);
        if(ticks[1]>=ticks[0]) {
            uint64_t ns=(uint64_t)((long double)(ticks[1]-ticks[0])*1e9L/a->timestamp_hz);
            a->device_ns+=ns;a->profile_device_ns[category]+=ns;
        }
    }
    /* One compute queue completes commands in submission order. A cached
     * weight stays pinned until every earlier submitted use has completed. */
    if(a->arena[arena].seq>a->done_seq)a->done_seq=a->arena[arena].seq;
    a->arena[arena].in_flight=false;return true;
}
static bool batch_kick(ds4_asahi *a) {
    if(!a->batch_slots)return true;
    unsigned arena=a->active_arena,control=0x20000+arena*0x10000;
    uint8_t *m=a->scratch.cpu;uint64_t va=a->scratch.va;
    uint32_t *s=(uint32_t *)(m+control)+a->batch_words;
    *s++=0x600fffff;*s++=0x40000000;*s++=0;
    struct {struct drm_asahi_cmd_header h;struct drm_asahi_cmd_compute c;} cmd={
        .h={.cmd_type=DRM_ASAHI_CMD_COMPUTE,.size=sizeof(struct drm_asahi_cmd_compute),
            .vdm_barrier=DRM_ASAHI_BARRIER_NONE,.cdm_barrier=0},
        .c={.cdm_ctrl_stream_base=va+control,.cdm_ctrl_stream_end=va+((uint8_t *)s-m)}};
    if(a->timestamp_handle) {
        memset(m+0x14000+arena*16,0,16);
        cmd.c.ts.start=(struct drm_asahi_timestamp){.handle=a->timestamp_handle,.offset=arena*16};
        cmd.c.ts.end=(struct drm_asahi_timestamp){.handle=a->timestamp_handle,.offset=arena*16+8};
    }
    struct drm_asahi_sync signal={.sync_type=DRM_ASAHI_SYNC_SYNCOBJ,.handle=a->arena[arena].sync};
    struct drm_asahi_submit sub={.syncs=(uintptr_t)&signal,.out_sync_count=1,
        .queue_id=a->queue,.cmdbuf=(uintptr_t)&cmd,.cmdbuf_size=sizeof(cmd)};
    if(drmSyncobjReset(a->fd,&a->arena[arena].sync,1))return fail(a,"sync reset",errno);
    __sync_synchronize();uint64_t t=now_ns();
    if(!call(a,DRM_IOCTL_ASAHI_SUBMIT,&sub,"compute submit"))return false;
    unsigned category=a->batch_mode?AG_OP_COUNT+3:a->batch_category;
    if(a->profile&&a->batch_mode)a->profile_calls[AG_OP_COUNT+3]++;
    profile_submit(a,now_ns()-t,category);a->calls++;
    a->arena[arena].in_flight=true;a->arena[arena].seq=a->batch_seq++;
    a->arena[arena].category=category;
    /* Encode the next command while this arena executes. Its arguments,
     * pipelines and timestamps are disjoint and immutable until completion. */
    a->active_arena=(a->active_arena+1)%ARENAS;a->batch_slots=a->batch_words=a->access_count=0;
    return true;
}
static bool batch_wait(ds4_asahi *a) {
    for(unsigned i=0;i<ARENAS;i++)if(!arena_wait(a,(a->active_arena+i)%ARENAS))return false;
    return true;
}
static bool batch_flush(ds4_asahi *a) {return batch_kick(a)&&batch_wait(a);}
static bool batch_reserve(ds4_asahi *a,unsigned slots) {
    if(a->batch_slots+slots>BATCH_SLOTS&&!batch_kick(a))return false;
    return arena_wait(a,a->active_arena);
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
    while(w->pending)if(!complete_read(a))return false;
    if(dx) {
        ds4_asahi_args args={.p={dy,w->bo.va,dx,ds,a->scratch.va+(ds?0x80000:0x10000),0},.n={cols,rows}};
        bool ok=graph_dispatch_locked(a,ds?(type==8?AG_MAT_Q8:type==10?AG_MAT_Q2:AG_MAT_IQ2):(type==8?AG_FP_Q8:type==10?AG_FP_Q2:AG_FP_IQ2),&args,rows);
        if(ok)a->matvec_tiles++;
        return ok;
    }
    unsigned limit=(SCRATCH_BYTES-PARTIAL_OFF)/(cols/32*16);
    if(limit>(PARTIAL_OFF-OUTPUT_OFF)/4)limit=(PARTIAL_OFF-OUTPUT_OFF)/4;
    if(rows>limit) {
        uint64_t rb=type==8?cols/32*34:type==10?cols/256*84:cols/256*66;
        /* Borrow the same cache allocation; pin the owner, not this view. */
        w->holds++;
        for(unsigned row=0;row<rows;row+=limit) {
            asahi_weight view=*w;view.bo.va+=row*rb;
            unsigned n=rows-row;if(n>limit)n=limit;
            if(!execute(a,&view,type,cols,n,x,scales,out+row,0,0,0)){w->holds--;return false;}
        }
        w->holds--;return true;
    }
    if(!batch_reserve(a,2))return false;
    unsigned slot=a->batch_slots+a->active_arena*BATCH_SLOTS;uint64_t va=a->scratch.va;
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
    uint32_t *base=(uint32_t *)(a->scratch.cpu+0x20000+a->active_arena*0x10000),*s=base+a->batch_words;
    if(a->access_count)*s++=0x600fffff;
    s=dispatch(s,slot,rows*(cols/32),true);s=dispatch(s,slot+1,rows,true);a->access_count=0;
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
    (void)cols; /* FP32 graph kernels keep partial sums in registers. */
    return n&~31u;
}
void ds4_asahi_cache_usage(ds4_asahi *a,uint64_t *allocated,uint64_t *budget,unsigned *slots_free) {
    pthread_mutex_lock(&a->mutex);
    *allocated=a->allocated;*budget=a->budget;*slots_free=0;
    for(unsigned i=0;i<SLOTS;i++)*slots_free+=!a->weights[i].bo.handle;
    pthread_mutex_unlock(&a->mutex);
}
bool ds4_asahi_preload(ds4_asahi *a,const ds4_asahi_seed *ranges,unsigned count,
                       bool resident,bool *loaded) {
    pthread_mutex_lock(&a->mutex);bool ok=false;*loaded=false;
    uint64_t required=0;unsigned slots=0,free_slots=0;
    /* First validate/admit the entire group, so an expert's three matrices
     * are loaded together without evicting an earlier, more useful seed. */
    for(unsigned pass=0;pass<2;pass++) {
        for(unsigned i=0;i<count;i++) {
            const ds4_asahi_seed *r=&ranges[i];
            if(r->cols && !shape(a,r->type,r->cols,r->rows))goto done;
            uint64_t rb=r->cols?row_bytes(r->type,r->cols):1;
            uint64_t rows=r->cols?r->rows:r->bytes;
            uint64_t tile=r->cols?tile_rows(rb,r->cols):SLOT_BYTES;
            if(!rows||!tile||r->offset>a->model_bytes||rows>(a->model_bytes-r->offset)/rb) {
                fail(a,"preload weight range",EINVAL);goto done;
            }
            for(uint64_t row=0;row<rows;) {
                uint64_t n=rows-row;if(n>tile)n=tile;
                uint64_t off=r->offset+row*rb,bytes=n*rb;asahi_weight *found=NULL;
                for(unsigned slot=a->weight_hash[weight_bucket(off,bytes)];slot;slot=a->weights[slot-1].hash_next) {
                    asahi_weight *w=&a->weights[slot-1];
                    if(w->offset==off&&w->bytes==bytes){found=w;break;}
                }
                if(!pass) {if(!found){required+=(bytes+16383)&~16383ull;slots++;}}
                else {
                    asahi_weight *w=weight_get(a,off,bytes);if(!w)goto done;
                    if(resident&&!w->resident) {
                        w->resident=true;a->resident_slots[a->resident_count++]=(unsigned)(w-a->weights);
                    }
                }
                row+=n;
            }
        }
        if(!pass) {
            for(unsigned i=0;i<SLOTS;i++)free_slots+=!a->weights[i].bo.handle;
            /* A pinned dense cache must leave room for streamed operations. */
            uint64_t reserve=resident?64ull<<20:0;
            unsigned slot_reserve=resident?16:0;
            if(required>a->budget-a->allocated || reserve>a->budget-a->allocated-required ||
               slots>free_slots || slot_reserve>free_slots-slots){ok=true;goto done;}
        }
    }
    *loaded=true;ok=true;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_preload_finish(ds4_asahi *a) {
    pthread_mutex_lock(&a->mutex);bool ok=drain(a);pthread_mutex_unlock(&a->mutex);return ok;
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
bool ds4_asahi_prefetch_selected(ds4_asahi *a, unsigned layer, const int ids[6]) {
    if (layer >= 64) return false;
    for (unsigned i = 0; i < 6; i++)
        if (ids[i] < 0 || ids[i] >= 256) return false;

    pthread_mutex_lock(&a->mutex);
    bool ok = a->expert_layout[layer].valid && !a->error[0];
    a->grouping_reads = true;
    for (unsigned i = 0; ok && i < 6; i++) {
        for (unsigned part = 0; part < 3; part++) {
            uint64_t bytes = a->expert_layout[layer].bytes[part];
            uint64_t offset = a->expert_layout[layer].offset[part] + ids[i] * bytes;
            if (!weight_get(a, offset, bytes)) {
                ok = false;
                break;
            }
        }
    }
    a->grouping_reads = false;
    if (!submit_staged_reads(a)) ok = false;
    pthread_mutex_unlock(&a->mutex);
    return ok;
}
/* Prefill: read a whole layer's experts ahead and hold them until that layer
 * has run. Route hotness alone would rank them coldest (not yet routed in
 * this chunk) and evict them before use. Skipped when the cache cannot hold
 * several layers beside the pinned dense weights. */
bool ds4_asahi_prefetch_layer(ds4_asahi *a,unsigned layer) {
    if(layer>=64)return false;
    pthread_mutex_lock(&a->mutex);
    bool ok=a->expert_layout[layer].valid&&!a->error[0];
    unsigned slot=layer&1;
    for(unsigned i=0;i<a->layer_hold_n[slot];i++)a->layer_hold[slot][i]->holds--;
    a->layer_hold_n[slot]=0;
    uint64_t pinned=0,expert=0;
    for(unsigned i=0;i<a->resident_count;i++)pinned+=a->weights[a->resident_slots[i]].bo.bytes;
    for(unsigned part=0;ok&&part<3;part++)expert+=(a->expert_layout[layer].bytes[part]+16383)&~16383ull;
    if(!ok||a->budget<pinned||a->budget-pinned<4*256*expert)goto done;
    a->grouping_reads=true;
    for(unsigned e=0;ok&&e<256;e++)for(unsigned part=0;part<3;part++) {
        uint64_t bytes=a->expert_layout[layer].bytes[part];
        asahi_weight *w=weight_get(a,a->expert_layout[layer].offset[part]+e*bytes,bytes);
        if(!w){ok=false;break;}
        w->holds++;a->layer_hold[slot][a->layer_hold_n[slot]++]=w;
        if(a->staged_count>=15&&!submit_staged_reads(a)){ok=false;break;}
    }
    a->grouping_reads=false;
    if(!submit_staged_reads(a))ok=false;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
void ds4_asahi_release_layer(ds4_asahi *a,unsigned layer) {
    pthread_mutex_lock(&a->mutex);unsigned slot=layer&1;
    for(unsigned i=0;i<a->layer_hold_n[slot];i++)a->layer_hold[slot][i]->holds--;
    a->layer_hold_n[slot]=0;pthread_mutex_unlock(&a->mutex);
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
        " misses=%" PRIu64 " evictions=%" PRIu64 " weight reads=%.3f GiB GPU+wait=%.3fs read completion=%.3fs cache=%.2f/%.2f GiB reused=%" PRIu64 " allocations=%" PRIu64 "\n",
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
    a->profile_moe_splits=a->profile_moe_early_experts=0;
    a->profile_read_submissions=a->read_submissions;
    a->profile_reads=a->read_bytes;a->profile_misses=a->misses;
    a->profile_submits=a->calls;
    a->profile_allocs=a->cache_allocs;a->profile_reused=a->reused;a->profile_evictions=a->evictions;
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
        "fp-q8","fp-q2","fp-iq2","fp-pair-q8","fp-pair-iq2","fp-group-q8","fp-moe-gate","fp-moe-down","flash-attn","flash-merge","fp-small",
        "fp-q8-dual","fp-small-dual","hc-pre-norm","add-hc-post","q-kv-norm","mm-q8","mm-small","mm-moe-gate","mm-moe-down","fp-swiglu","comp-finish","fp-q8-hc","hc-mix",
        "mma-q8","mma-f16","mma-f32","mma-iq2","mma-q2",
        "qr-kv-norm","rms-scale","mma-f16-scaled","fp-moe-gate-lut","fp-moe-down-lut","moe-lut-prepare","fp-moe-down-lut-packed","fp-moe-down-lut-shuffle",
        "asm-q8","asm-q2","asm-iq2","batch"};
    for(unsigned i=0;i<AG_OP_COUNT+4;i++)total+=a->profile_ns[i];
    fprintf(stderr,"ds4: asahi profile pos=%u wall_ms=%.3f submit_wait_ms=%.3f cache_ms=%.3f read_completion_ms=%.3f other_ms=%.3f submissions=%" PRIu64 " read_MiB=%.3f misses=%" PRIu64 " device_ms=%.3f allocations=%" PRIu64 " reused=%" PRIu64 " evictions=%" PRIu64 " cache_GiB=%.3f moe_splits=%u early_experts=%u read_submits=%" PRIu64 "\n",
        pos,elapsed/1e6,total/1e6,a->profile_cache_ns/1e6,a->profile_read_ns/1e6,
        ((double)elapsed-total-a->profile_cache_ns-a->profile_read_ns)/1e6,
        a->calls-a->profile_submits,(a->read_bytes-a->profile_reads)/1048576.0,a->misses-a->profile_misses,
        (a->device_ns-a->profile_device_start)/1e6,a->cache_allocs-a->profile_allocs,
        a->reused-a->profile_reused,a->evictions-a->profile_evictions,a->allocated/1073741824.0,
        a->profile_moe_splits,a->profile_moe_early_experts,a->read_submissions-a->profile_read_submissions);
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
    if(!bytes||offset>a->model_bytes||bytes>a->model_bytes-offset){fail(a,"weight range",EINVAL);goto done;}
    asahi_weight *w=NULL;
    /* Embedding rows and token-ID routing rows borrow their pinned tensor
     * chunks instead of allocating duplicate per-token cache entries. */
    for(unsigned i=0;i<a->resident_count;i++) {
        asahi_weight *r=&a->weights[a->resident_slots[i]];
        if(offset>=r->offset && offset-r->offset<=r->bytes && bytes<=r->bytes-(offset-r->offset)) {
            w=r;w->used=++a->clock;a->hits++;break;
        }
    }
    if(!w)w=weight_get(a,offset,bytes);
    if(w){while(w->pending)if(!complete_read(a))goto done;
        va=w->bo.va+(offset-w->offset);}
done: pthread_mutex_unlock(&a->mutex);return va;
}
/* Track independent register-accumulating matrix dispatches and copies.
 * Unknown operators use the conservative barrier path. All read/write hazards
 * since the previous barrier matter, not just the immediately preceding op. */
static bool graph_overlap(const asahi_access *x,const asahi_access *y) {
    if(!(x->write||y->write)||x->begin>=y->end||y->begin>=x->end)return false;
    if(x->stride&&x->stride==y->stride&&x->width<=x->stride&&y->width<=y->stride) {
        uint64_t delta=x->begin>=y->begin?(x->begin-y->begin)%x->stride:
            (x->stride-(y->begin-x->begin)%x->stride)%x->stride;
        return delta<y->width||(delta&&x->stride-delta<x->width);
    }
    return true;
}
static bool graph_hazard(ds4_asahi *a,enum ds4_asahi_op op,const ds4_asahi_args *args,bool *known) {
    asahi_access access[100];unsigned count=0;*known=true;
#define RANGE(addr,bytes,w) do{uint64_t va_=(addr),sz_=(bytes);if(va_&&sz_)access[count++]=(asahi_access){.begin=va_,.end=va_+sz_,.width=sz_,.write=(w)};}while(0)
#define ACCESS(index,bytes,w) RANGE(args->p[index],bytes,w)
#define STRIDED(index,bytes,step,num,w) do{uint64_t width_=(bytes),stride_=(step),n_=(num);if(n_){ACCESS(index,(n_-1)*stride_+width_,w);access[count-1].stride=stride_;access[count-1].width=width_;}}while(0)
    switch(op) {
    case AG_FP_Q8:case AG_FP_Q2:case AG_FP_IQ2:case AG_FP_SMALL:case AG_HC_MIX:
        ACCESS(0,(uint64_t)args->n[1]*4,true);ACCESS(2,(uint64_t)args->n[0]*4,false);
        ACCESS(1,(uint64_t)args->n[1]*(op==AG_FP_SMALL||op==AG_HC_MIX?args->n[0]*(args->n[2]==1?2ull:4ull):
            row_bytes(op==AG_FP_Q8?8:op==AG_FP_Q2?10:16,args->n[0])),false);
        if(op==AG_FP_IQ2)ACCESS(4,2176,false);
        break;
    case AG_MM_Q8:case AG_MM_SMALL:case AG_MMA_Q8:case AG_MMA_F16:case AG_MMA_F32:case AG_MMA_F16_SCALED:
        STRIDED(0,(uint64_t)args->n[1]*4,(uint64_t)args->n[4]*4,args->n[2],true);
        STRIDED(2,(uint64_t)args->n[0]*4,(uint64_t)args->n[3]*4,args->n[2],false);
        ACCESS(1,(uint64_t)args->n[1]*(op==AG_MM_Q8||op==AG_MMA_Q8?row_bytes(8,args->n[0]):
            args->n[0]*(op==AG_MMA_F16||op==AG_MMA_F16_SCALED||(op==AG_MM_SMALL&&args->n[5]==1)?2ull:4ull)),false);
        if(op==AG_MMA_F16_SCALED)STRIDED(3,4,(uint64_t)args->n[3]*4,args->n[2],false);
        break;
    case AG_MMA_IQ2:case AG_MMA_Q2: {
        bool pair=op==AG_MMA_IQ2;
        ACCESS(1,row_bytes(pair?16:10,args->n[0])*args->n[1],false);
        if(pair){ACCESS(3,row_bytes(16,args->n[0])*args->n[1],false);ACCESS(4,2176,false);}
        for(unsigned i=0;i<args->n[2];i++) {
            RANGE(args->p[0]+(uint64_t)args->map[3*i+1]*4,(uint64_t)args->n[1]*4,true);
            RANGE(args->p[2]+(uint64_t)args->map[3*i]*4,(uint64_t)args->n[0]*4,false);
            if(pair)RANGE(args->p[5]+(uint64_t)args->map[3*i+2]*4,4,false);
        }break;
    }
    case AG_MM_MOE_GATE:case AG_MM_MOE_DOWN: {
        bool gate=op==AG_MM_MOE_GATE;
        ACCESS(1,row_bytes(gate?16:10,args->n[0])*args->n[1],false);
        if(gate){ACCESS(3,row_bytes(16,args->n[0])*args->n[1],false);ACCESS(4,2176,false);}
        for(unsigned i=0;i<args->n[2];i++) {
            unsigned m=args->n[4+i];uint64_t t=(uint64_t)(m/6)*args->n[3]*4;
            RANGE(args->p[0]+t+(uint64_t)(m%6)*args->n[1]*4,(uint64_t)args->n[1]*4,true);
            RANGE(args->p[2]+t+(gate?0:(uint64_t)(m%6)*args->n[0]*4),(uint64_t)args->n[0]*4,false);
            if(gate)RANGE(args->p[5]+t+(m%6)*4,4,false);
        }break;
    }
    case AG_RMS:case AG_RMS_ROPE:case AG_RMS_SCALE:
        ACCESS(0,(uint64_t)(op==AG_RMS_SCALE?1:args->n[0])*args->n[1]*4,true);ACCESS(1,(uint64_t)args->n[0]*args->n[1]*4,false);
        ACCESS(2,(uint64_t)args->n[0]*4,false);break;
    case AG_HC_PRE_NORM:
        ACCESS(0,4096*4,true);ACCESS(1,16384*4,false);ACCESS(2,24*4,args->p[5]!=0);
        ACCESS(3,4096*4,true);ACCESS(4,4096*4,false);ACCESS(5,24*4,false);ACCESS(6,3*4,false);ACCESS(7,24*4,false);break;
    case AG_HC_POST:case AG_MOE_HC_POST:case AG_ADD_HC_POST:
        ACCESS(0,16384*4,true);ACCESS(1,(op==AG_MOE_HC_POST?6:1)*4096*4,false);
        ACCESS(2,16384*4,false);ACCESS(3,24*4,false);
        if(op!=AG_HC_POST)ACCESS(4,4096*4,false);
        if(op==AG_MOE_HC_POST)ACCESS(5,4096*4,true);
        break;
    case AG_HC_HEAD:
        ACCESS(0,4096*4,true);ACCESS(1,16384*4,false);ACCESS(2,4*4,false);ACCESS(3,4,false);ACCESS(4,4*4,false);break;
    case AG_Q_KV_NORM:
        ACCESS(0,32768*4,true);ACCESS(1,512*4,true);ACCESS(2,512*4,false);ACCESS(3,512*4,true);break;
    case AG_QR_KV_NORM:
        ACCESS(0,1024*4,true);ACCESS(1,512*4,true);ACCESS(2,1024*4,false);ACCESS(3,512*4,false);break;
    case AG_FLASH_ATTN:
        if(args->n[4])goto unknown;
        ACCESS(0,64*32*516*4,true);ACCESS(1,32768*4,false);ACCESS(2,128*512*4,false);
        ACCESS(3,(uint64_t)args->n[1]*512*4,false);ACCESS(4,(uint64_t)args->n[1]*4,false);ACCESS(5,64*4,false);break;
    case AG_FLASH_MERGE:
        if(args->n[2])goto unknown;
        ACCESS(0,32768*4,true);ACCESS(1,64*32*516*4,false);break;
    case AG_COMP_UPDATE: {
        uint64_t width=(uint64_t)args->n[0]*4;
        RANGE(args->p[0]+args->n[1]*width,width,true);RANGE(args->p[1]+args->n[1]*width,width,true);
        ACCESS(2,width,false);ACCESS(3,width,false);ACCESS(4,(args->n[2]+1)*width,false);break;
    }
    case AG_COMP_FINISH: {
        uint64_t dim=args->n[0],ratio=args->n[1],bytes=dim*ratio*(ratio==4?4:1)*4;
        ACCESS(0,dim*4,true);ACCESS(1,bytes,ratio==4);ACCESS(2,bytes,ratio==4);
        ACCESS(3,dim*4,false);ACCESS(4,dim*4,true);break;
    }
    case AG_FP_SWIGLU:case AG_SWIGLU:
        ACCESS(0,(uint64_t)args->n[0]*4,true);ACCESS(1,(uint64_t)args->n[0]*4,false);ACCESS(2,(uint64_t)args->n[0]*4,false);
        ACCESS(op==AG_FP_SWIGLU?7:3,(uint64_t)(args->n[op==AG_FP_SWIGLU?2:1]+1)*4,false);break;
    case AG_ROUTE:
        ACCESS(0,6*4,true);ACCESS(1,256*4,true);ACCESS(2,6*4,true);ACCESS(3,6*4,false);ACCESS(4,256*4,false);break;
    case AG_EMBED:ACCESS(0,16384*4,true);ACCESS(1,4096*2,false);break;
    case AG_FILL: ACCESS(0,(uint64_t)args->n[0]*4,true);break;
    case AG_COPY: ACCESS(0,(uint64_t)args->n[0]*4,true);ACCESS(1,(uint64_t)args->n[0]*4,false);break;
    default:unknown:{bool pending=a->access_count!=0;a->access_count=0;*known=false;return pending;}
    }
#undef STRIDED
#undef ACCESS
#undef RANGE
    assert(count<=100);
    bool hazard=a->access_count+count>256;
    for(unsigned i=0;i<count;i++)for(unsigned j=0;j<a->access_count;j++)
        if(graph_overlap(&access[i],&a->access[j]))hazard=true;
    if(hazard)a->access_count=0;
    for(unsigned i=0;i<count;i++)a->access[a->access_count++]=access[i];
    return hazard;
}
static void legacy_iq2_table(ds4_asahi *a) {
    if(a->legacy_table_ready)return;
    for(unsigned g=0;g<256;g++)for(unsigned s=0;s<128;s++)for(unsigned j=0;j<8;j++) {
        int v=(cuda_iq2xxs_grid[g]>>(j*8))&255;
        if((cuda_ksigns_iq2xs[s]>>j)&1)v=-v;
        a->scratch.cpu[0x80000+(g*128+s)*8+j]=(int8_t)v;
    }
    a->legacy_table_ready=true;
}
static void graph_barrier(ds4_asahi *a) {
    uint32_t *base=(uint32_t *)(a->scratch.cpu+0x20000+a->active_arena*0x10000);
    if(a->batch_words)base[a->batch_words++]=0x600fffff;
    a->access_count=0;
}
static bool graph_dispatch_locked(ds4_asahi *a,enum ds4_asahi_op op,
                                  const ds4_asahi_args *args,uint32_t threads) {
    if(a->error[0] || (unsigned)op>=AG_OP_COUNT || !threads)return false;
    if((op==AG_FP_MOE_GATE && a->lut_gate)||(op==AG_FP_MOE_DOWN && a->lut_down)) {
        bool gate=op==AG_FP_MOE_GATE;
        if(gate && !args->n[2])return true;
        uint64_t entries=(uint64_t)args->n[0]*(gate?9:24);
        if(entries*4>a->lut_tables.bytes)return fail(a,"MoE input table capacity",EINVAL);
        ds4_asahi_args prep={.p={a->lut_tables.va,0,args->p[2]},.n={(unsigned)entries,gate}};
        if(!graph_dispatch_locked(a,AG_MOE_LUT_PREPARE,&prep,entries))return false;
        ds4_asahi_args dot=*args;
        dot.p[17]=a->lut_tables.va;
        return graph_dispatch_locked(a,gate?AG_FP_MOE_GATE_LUT:AG_FP_MOE_DOWN_LUT,&dot,threads);
    }
    if((op==AG_MMA_IQ2||op==AG_MMA_Q2)&&(!args->n[2]||args->n[2]>32))return false;
    if((op==AG_MM_MOE_GATE||op==AG_MM_MOE_DOWN)&&
       (!args->n[2]||args->n[2]>8))return false;
    if((op==AG_MAT_IQ2||op==AG_PAIR_IQ2)&&args->p[4]==a->scratch.va+0x80000)legacy_iq2_table(a);
    if(op==AG_QUANT||op==AG_QUANT_PACK||op==AG_ROUTE||op==AG_KV_QUANT||op==AG_MAT_SMALL||op==AG_ARGMAX||op==AG_ATTN_SCORE||op==AG_INDEX_SCORE||op==AG_INDEX_QAT)threads*=32;
    else if(op==AG_MAT_Q8||op==AG_MAT_Q2||op==AG_MAT_IQ2||op==AG_PAIR_Q8||op==AG_PAIR_IQ2||op==AG_GROUP_Q8)threads*=8;
    unsigned wg=graph_kernels[op].workgroup;
    bool mma=op==AG_MMA_Q8||op==AG_MMA_F16||op==AG_MMA_F32||op==AG_MMA_IQ2||op==AG_MMA_Q2||op==AG_MMA_F16_SCALED;
    if(mma)threads=((args->n[1]+63)/64)*wg;
    else if(op==AG_INDEX_SELECT)threads=wg; /* one workgroup */
    else if(op==AG_RMS||op==AG_RMS_ROPE||op==AG_HC_PRE_NORM||op==AG_Q_KV_NORM||op==AG_COMP_FINISH||op==AG_QR_KV_NORM||op==AG_RMS_SCALE)threads*=wg;
    else if(op==AG_MM_MOE_GATE||op==AG_MM_MOE_DOWN)threads=((args->n[1]+3)/4)*((args->n[2]+1)/2)*wg;
    else if(op==AG_MM_Q8||op==AG_MM_SMALL)threads=((args->n[1]+1)/2)*((args->n[2]+3)/4)*wg;
    else if(op==AG_FP_Q8_DUAL||op==AG_FP_SMALL_DUAL)threads=((args->n[1]+1)/2+(args->n[4]+1)/2)*wg;
    else if(op==AG_FP_Q8||op==AG_FP_PAIR_Q8||op==AG_FP_SMALL||op==AG_FP_Q8_HC||op==AG_HC_MIX)threads=((threads+1)/2)*wg;
    else if(op==AG_FP_GROUP_Q8)threads=((args->n[1]+1)/2)*args->n[2]*wg;
    else if(op==AG_FP_Q2||op==AG_FP_MOE_DOWN)threads=((threads+3)/4)*wg;
    else if(op==AG_FP_IQ2||op==AG_FP_PAIR_IQ2)threads=((threads+7)/8)*wg;
    else if(op==AG_FP_MOE_GATE_LUT)threads=((args->n[1]+31)/32)*wg;
    else if(op==AG_FP_MOE_DOWN_LUT)threads=((args->n[1]+31)/32)*wg;
    else if(op==AG_FP_MOE_DOWN_LUT_SHUFFLE||op==AG_FP_MOE_DOWN_LUT_PACKED)threads=((args->n[1]+15)/16)*wg;
    else if(op==AG_FP_MOE_GATE)threads=((args->n[1]+7)/8)*6*wg;
    else if(op==AG_FLASH_ATTN)threads=threads/4*wg; /* 4 heads per workgroup */
    else if(op==AG_FLASH_MERGE)threads*=wg;
    if(!batch_reserve(a,1))return false;
    for(unsigned i=0;i<20;i++)if(args->p[i]>=a->cache_base&&args->p[i]<a->cache_base+SLOTS*SLOT_BYTES) {
        asahi_weight *w=&a->weights[(args->p[i]-a->cache_base)/SLOT_BYTES];
        w->pinned=a->batch_seq;
    }
    unsigned slot=a->batch_slots+a->active_arena*BATCH_SLOTS;uint64_t uniform=a->graph_args.va+slot*GRAPH_ARGS_STRIDE;
    uint8_t *m=a->graph_args.cpu+slot*GRAPH_ARGS_STRIDE;
    memcpy(m+16,args,sizeof(*args));put(m,uniform+16,8);
    uint8_t *p=a->code.cpu+PIPELINE_OFF+slot*PIPELINE_STRIDE;
    put(p,0x1dull|(4ull<<20)|((uniform>>2)<<26),8);p+=8;
    for(unsigned off=0;off<graph_kernels[op].rodata_size;off+=64) {
        unsigned n=graph_kernels[op].rodata_size-off;if(n>64)n=64;
        unsigned start=graph_kernels[op].rodata_base+off;
        uint64_t addr=a->graph_code.va+graph_kernels[op].offset+graph_kernels[op].rodata_offset+off*2;
        put(p,(start>=256?0x3dull:0x1dull)|((uint64_t)(start&255)<<8)|
            ((uint64_t)(n&63)<<20)|((addr>>2)<<26),8);p+=8;
    }
    unsigned local=graph_kernels[op].local_size;
    put(p,0x4dull|(0x24ull<<10)|(local? (1ull<<8)|((uint64_t)((local+255)/256)<<24):0),4);p+=4;
    uint64_t pc=(32u<<20)+graph_kernels[op].offset+graph_kernels[op].main_offset;
    put(p,0x0dull|(3ull<<10)|(pc<<16),6);p+=6;
    put(p,0x8dull|((uint64_t)((graph_kernels[op].regs+7)/8)<<8),4);p+=4;
    unsigned pregs=graph_kernels[op].preamble_regs;
    if(pregs)put(p,0xc0800038ull|((uint64_t)((32u<<20)+graph_kernels[op].offset+graph_kernels[op].preamble)<<32),8);
    else put(p,0x88,2);
    uint32_t *base=(uint32_t *)(a->scratch.cpu+0x20000+a->active_arena*0x10000);
    bool known=true;
    /* Callers that order a section with explicit barriers skip tracking. */
    if(!a->manual_barriers&&graph_hazard(a,op,args,&known)&&a->batch_words)base[a->batch_words++]=0x600fffff;
    uint32_t *s=dispatch(base+a->batch_words,slot,threads,!known);
    unsigned uniforms=graph_kernels[op].pushes;
    if(uniforms<4)uniforms=4;
    (base+a->batch_words)[0]=(((uniforms+63)/64)&7)<<1 | (((pregs+15)/16)&15)<<12;
    (base+a->batch_words)[5]=wg;
    if(mma)(base+a->batch_words)[3]=(args->n[2]+31)/32;
    if(op==AG_FP_MOE_GATE_LUT)(base+a->batch_words)[3]=6;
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
static bool matmul_device(ds4_asahi *a,unsigned type,uint64_t offset,
    unsigned cols,unsigned rows,unsigned tokens,uint64_t x,unsigned x_stride,
    uint64_t out,unsigned out_stride,uint64_t scales) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    if(!tokens||!rows||!cols||x_stride<cols||out_stride<rows||
       (type!=0&&type!=1&&type!=8))goto done;
    uint64_t rb=type==8?row_bytes(type,cols):cols*(type==1?2ull:4ull);
    unsigned tile=tile_rows(rb,cols);if(!tile)goto done;
    for(unsigned row=0;row<rows;row+=tile) {
        unsigned n=rows-row;if(n>tile)n=tile;
        asahi_weight *w=weight_get(a,offset+row*rb,n*rb);if(!w)goto done;
        while(w->pending)if(!complete_read(a))goto done;
        ds4_asahi_args args={.p={out+row*4ull,w->bo.va,x,scales},
            .n={cols,n,tokens,x_stride,out_stride,type}};
        enum ds4_asahi_op op=type==8?AG_MM_Q8:AG_MM_SMALL;
        if(tokens>8&&cols%32==0&&type!=0)op=type==8?AG_MMA_Q8:AG_MMA_F16;
        if(scales)op=AG_MMA_F16_SCALED;
        if(!graph_dispatch_locked(a,op,&args,n))goto done;
        a->matvec_tiles++;
    }
    ok=true;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_matmul_device(ds4_asahi *a,unsigned type,uint64_t offset,
    unsigned cols,unsigned rows,unsigned tokens,uint64_t x,unsigned x_stride,
    uint64_t out,unsigned out_stride) {
    return matmul_device(a,type,offset,cols,rows,tokens,x,x_stride,out,out_stride,0);
}
bool ds4_asahi_matmul_scaled_device(ds4_asahi *a,uint64_t offset,
    unsigned cols,unsigned rows,unsigned tokens,uint64_t x,unsigned x_stride,
    uint64_t out,unsigned out_stride,uint64_t scales) {
    if(!scales||cols%32)return false;
    return matmul_device(a,1,offset,cols,rows,tokens,x,x_stride,out,out_stride,scales);
}
bool ds4_asahi_matvec_hc_device(ds4_asahi *a,uint64_t offset,unsigned cols,unsigned rows,
    uint64_t x,uint64_t residual,uint64_t split,uint64_t out) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    if(!shape(a,8,cols,rows)||out==residual)goto done;
    uint64_t rb=row_bytes(8,cols);unsigned tile=tile_rows(rb,cols);
    for(unsigned row=0;row<rows;row+=tile) {
        unsigned n=rows-row;if(n>tile)n=tile;
        asahi_weight *w=weight_get(a,offset+row*rb,n*rb);if(!w)goto done;
        while(w->pending)if(!complete_read(a))goto done;
        ds4_asahi_args args={.p={out+row*4ull,w->bo.va,x,residual+row*4ull,split},.n={cols,n,0,0,0,rows}};
        if(!graph_dispatch_locked(a,AG_FP_Q8_HC,&args,n))goto done;
        a->matvec_tiles++;
    }
    ok=true;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_project_pair_device(ds4_asahi *a,unsigned type,
    const uint64_t offsets[2],unsigned cols,const unsigned rows[2],
    uint64_t x,const uint64_t out[2],uint64_t ape,unsigned ape_type) {
    pthread_mutex_lock(&a->mutex);bool ok=false;asahi_weight *w[2]={0};
    uint64_t rb=type==8?row_bytes(type,cols):cols*(type==1?2ull:4ull);
    if(type!=0&&type!=1&&type!=8)goto done;
    for(unsigned i=0;i<2;i++) {
        if(!rows[i]||rb*rows[i]>SLOT_BYTES)goto done;
        w[i]=weight_get(a,offsets[i],rb*rows[i]);if(!w[i])goto done;w[i]->holds++;
    }
    for(unsigned i=0;i<2;i++)while(w[i]->pending)if(!complete_read(a))goto done;
    ds4_asahi_args args={.p={out[0],w[0]->bo.va,x,0,0,out[1],w[1]->bo.va,ape},
        .n={cols,rows[0],type,0,rows[1],0,ape_type}};
    ok=graph_dispatch_locked(a,type==8?AG_FP_Q8_DUAL:AG_FP_SMALL_DUAL,&args,rows[0]+rows[1]);
    if(ok)a->matvec_tiles+=2;
done:
    for(unsigned i=0;i<2;i++)if(w[i])w[i]->holds--;
    pthread_mutex_unlock(&a->mutex);return ok;
}
void ds4_asahi_note_decode(ds4_asahi *a) {
    pthread_mutex_lock(&a->mutex);a->decode_tokens++;pthread_mutex_unlock(&a->mutex);
}
static bool stream_split_ready(ds4_asahi *a,uint64_t expert_bytes) {
    if(a->decode_tokens<4||!expert_bytes)return false;
    uint64_t pinned=0;for(unsigned i=0;i<a->resident_count;i++)pinned+=a->weights[a->resident_slots[i]].bo.bytes;
    unsigned cap=(a->budget>pinned?a->budget-pinned:0)/expert_bytes;
    unsigned min_cached=cap<2048?cap/2:1024,cached=0;
    for(unsigned i=0;i<64*256;i++) {
        bool full=true;
        for(unsigned t=0;t<3;t++) {
            unsigned slot=a->expert[i].slots[t];
            if(!slot||!a->weights[slot-1].valid||a->weights[slot-1].pending){full=false;break;}
        }
        cached+=full;
    }
    return cached>=min_cached;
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
        ds4_asahi_args args={.p={out+row*4ull,g->bo.va,x,scales,a->scratch.va+(scales?0x80000:0x10000),
            0,u->bo.va,route_weights},.n={cols,n,expert},.f={clamp}};
        bool dispatched=graph_dispatch_locked(a,scales?(type==8?AG_PAIR_Q8:AG_PAIR_IQ2):(type==8?AG_FP_PAIR_Q8:AG_FP_PAIR_IQ2),&args,n);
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
        ds4_asahi_args args={.p={out+(uint64_t)first*rows*4,0,x+(uint64_t)first*cols*(scales?1:4),
            scales?scales+(uint64_t)first*(cols/32)*4:0},.n={cols,rows,n}};
        for(unsigned i=0;i<n;i++) {
            w[i]=weight_get(a,offset+(first+i)*bytes,bytes);
            if(!w[i]){ready=false;break;}
            w[i]->holds++;args.p[4+i]=w[i]->bo.va;
        }
        for(unsigned i=0;ready&&i<n;i++)while(w[i]->pending)if(!complete_read(a)){ready=false;break;}
        if(ready)ready=graph_dispatch_locked(a,scales?AG_GROUP_Q8:AG_FP_GROUP_Q8,&args,n*rows);
        for(unsigned i=0;i<n;i++)if(w[i])w[i]->holds--;
        if(!ready)goto done;
        a->matvec_tiles+=n;first+=n;
    }
    ok=true;
done:pthread_mutex_unlock(&a->mutex);return ok;
}
/* Routed experts for a token batch. Groups of up to 32 (matrix) or 8 (vector)
 * occurrences of one expert share a launch. Groups run in waves: every gate/up
 * launch of the wave, one barrier, then every down launch. Different groups
 * touch disjoint (token, slot) rows, so the GPU overlaps many small expert
 * launches instead of serializing one expert at a time. */
typedef struct {unsigned t,e,n,selected[32];} moe_group;
bool ds4_asahi_moe_batch_device(ds4_asahi *a,const ds4_asahi_expert_offsets *offsets,
    unsigned tokens,unsigned cols,unsigned hidden,unsigned rows,unsigned stride,
    uint64_t x,uint64_t mid,uint64_t out,uint64_t route_weights,float clamp) {
    pthread_mutex_lock(&a->mutex);bool ok=false;bool (*seen)[6]=NULL;moe_group *groups=NULL;
    asahi_weight *(*held)[3]=NULL;unsigned count=0;
    if(!tokens||!shape(a,16,cols,hidden)||!shape(a,10,hidden,rows)||
       stride<cols||stride<6*hidden||stride<6*rows)goto done;
    if((uint64_t)tokens*stride>UINT32_MAX){fail(a,"expert batch address span",EOVERFLOW);goto done;}
    seen=calloc(tokens,sizeof(*seen));groups=calloc((size_t)tokens*6,sizeof(*groups));
    if(!seen||!groups)goto done;
    bool matrix=tokens>8;unsigned limit=matrix?32:8;
    for(unsigned t=0;t<tokens;t++)for(unsigned e=0;e<6;e++)if(!seen[t][e]) {
        moe_group *gr=&groups[count++];gr->t=t;gr->e=e;
        for(unsigned u=t;u<tokens;u++)for(unsigned v=0;v<6;v++)
            if(!seen[u][v]&&offsets[u].part[0][v]==offsets[t].part[0][e]&&gr->n<limit) {
                for(unsigned part=1;part<3;part++)if(offsets[u].part[part][v]!=offsets[t].part[part][e])goto done;
                gr->selected[gr->n++]=u*6+v;seen[u][v]=true;
            }
    }
    uint64_t bytes[3]={row_bytes(16,cols)*hidden,row_bytes(16,cols)*hidden,row_bytes(10,hidden)*rows};
    uint64_t pinned=0;for(unsigned i=0;i<a->resident_count;i++)pinned+=a->weights[a->resident_slots[i]].bo.bytes;
    uint64_t room=a->budget>pinned?a->budget-pinned:0;
    unsigned wave=(unsigned)(room/(bytes[0]+bytes[1]+bytes[2]+3*16384)/4);
    if(wave>64)wave=64;
    if(!wave)wave=1;
    held=calloc(wave,sizeof(*held));if(!held)goto done;
    for(unsigned first=0;first<count;first+=wave) {
        unsigned n=count-first<wave?count-first:wave;
        for(unsigned i=0;i<n;i++)for(unsigned part=0;part<3;part++) {
            moe_group *gr=&groups[first+i];
            held[i][part]=weight_get(a,offsets[gr->t].part[part][gr->e],bytes[part]);
            if(!held[i][part])goto release;
            held[i][part]->holds++;
        }
        graph_barrier(a);a->manual_barriers=true;
        for(unsigned stage=0;stage<2;stage++) {
            if(stage)graph_barrier(a);
            for(unsigned i=0;i<n;i++) {
                moe_group *gr=&groups[first+i];
                for(unsigned part=stage?2:0;part<(stage?3u:2u);part++)
                    while(held[i][part]->pending)if(!complete_read(a))goto release;
                ds4_asahi_args args={.p={mid,0,x,0,a->scratch.va+0x10000,route_weights},
                    .n={cols,hidden,gr->n,stride},.f={clamp}};
                if(!matrix)for(unsigned k=0;k<gr->n;k++)args.n[4+k]=gr->selected[k];
                if(!stage) {
                    if(matrix)for(unsigned k=0;k<gr->n;k++) {
                        unsigned m=gr->selected[k];args.map[3*k]=(m/6)*stride;
                        args.map[3*k+1]=(m/6)*stride+(m%6)*hidden;
                        args.map[3*k+2]=(m/6)*stride+m%6;
                    }
                    args.p[1]=held[i][0]->bo.va;args.p[3]=held[i][1]->bo.va;
                    if(!graph_dispatch_locked(a,matrix?AG_MMA_IQ2:AG_MM_MOE_GATE,&args,hidden))goto release;
                } else {
                    args.p[0]=out;args.p[1]=held[i][2]->bo.va;args.p[2]=mid;args.p[3]=0;args.p[4]=0;args.p[5]=0;
                    args.n[0]=hidden;args.n[1]=rows;
                    if(matrix)for(unsigned k=0;k<gr->n;k++) {
                        unsigned m=gr->selected[k];args.map[3*k]=(m/6)*stride+(m%6)*hidden;
                        args.map[3*k+1]=(m/6)*stride+(m%6)*rows;
                    }
                    if(!graph_dispatch_locked(a,matrix?AG_MMA_Q2:AG_MM_MOE_DOWN,&args,rows))goto release;
                    a->matvec_tiles+=3;
                }
            }
        }
        a->manual_barriers=false;graph_barrier(a);
        for(unsigned i=0;i<n;i++)for(unsigned part=0;part<3;part++)held[i][part]->holds--;
        memset(held,0,wave*sizeof(*held));
        continue;
release:
        a->manual_barriers=false;
        for(unsigned i=0;i<n;i++)for(unsigned part=0;part<3;part++)if(held[i][part])held[i][part]->holds--;
        goto done;
    }
    ok=true;
done:free(seen);free(groups);free(held);pthread_mutex_unlock(&a->mutex);return ok;
}
bool ds4_asahi_moe_device(ds4_asahi *a,const uint64_t offsets[3][6],
                         unsigned cols,unsigned hidden,unsigned rows,
                         uint64_t x,uint64_t mid,uint64_t out,
                         uint64_t route_weights,float clamp) {
    pthread_mutex_lock(&a->mutex);bool ok=false;
    uint64_t gate_bytes=row_bytes(16,cols)*hidden,down_bytes=row_bytes(10,hidden)*rows;
    if(a->error[0]||!shape(a,16,cols,hidden)||!shape(a,10,hidden,rows)||
       gate_bytes>SLOT_BYTES||down_bytes>SLOT_BYTES||
       12*((gate_bytes+16383)&~16383ull)>a->budget||
       6*((down_bytes+16383)&~16383ull)>a->budget)goto done;
    for(unsigned stage=0;stage<2;stage++) {
        asahi_weight *w[12]={0};unsigned count=stage?6:12;bool ready=true;
        ds4_asahi_args args={.p={stage?out:mid,0,stage?mid:x,route_weights},
            .n={stage?hidden:cols,stage?rows:hidden,63},.f={clamp}};
        if(!stage)args.p[16]=a->scratch.va+0x10000;
        for(unsigned i=0;i<count;i++) {
            unsigned e=stage?i:i/2,t=stage?2:i%2;
            w[i]=weight_get(a,offsets[t][e],stage?down_bytes:gate_bytes);
            if(!w[i]){ready=false;break;}
            w[i]->holds++;args.p[4+i]=w[i]->bo.va;
        }
        if(ready&&!stage) {
            ready=poll_reads(a);
            unsigned mask=0;
            for(unsigned e=0;e<6;e++)if(!w[2*e]->pending&&!w[2*e+1]->pending)mask|=1u<<e;
            if(ready&&mask&&__builtin_popcount(63^mask)>=3&&stream_split_ready(a,2*gate_bytes+down_bytes)) {
                /* Run ready gate/up slots while complete_read submits this
                 * batch and waits for the rest. Slot outputs are disjoint;
                 * the down kernel still sums all six in routing order. */
                args.n[2]=mask;
                ready=graph_dispatch_locked(a,AG_FP_MOE_GATE,&args,6*hidden);
                args.n[2]=63^mask;
                a->profile_moe_splits++;
                a->profile_moe_early_experts+=__builtin_popcount(mask);
            }
        }
        for(unsigned i=0;ready&&i<count;i++)while(w[i]->pending)
            if(!complete_read(a)){ready=false;break;}
        if(ready)ready=graph_dispatch_locked(a,stage?AG_FP_MOE_DOWN:AG_FP_MOE_GATE,&args,stage?rows:6*hidden);
        for(unsigned i=0;i<count;i++)if(w[i])w[i]->holds--;
        if(!ready)goto done;
        a->matvec_tiles+=count;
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
    for(unsigned i=0;i<ARENAS;i++)if(a->arena[i].sync)drmSyncobjDestroy(a->fd,a->arena[i].sync);
    if(a->weights)for(unsigned i=0;i<SLOTS;i++)bo_free(a,&a->weights[i].bo);
    if(a->timestamp_handle) {
        struct drm_asahi_gem_bind_object o={.op=DRM_ASAHI_BIND_OBJECT_OP_UNBIND,.object_handle=a->timestamp_handle};
        ioctl(a->fd,DRM_IOCTL_ASAHI_GEM_BIND_OBJECT,&o);
    }
    bo_free(a,&a->lut_tables);bo_free(a,&a->graph_args);bo_free(a,&a->graph_code);bo_free(a,&a->scratch);bo_free(a,&a->code);
    if(a->vm) {struct drm_asahi_vm_destroy vm={.vm_id=a->vm};ioctl(a->fd,DRM_IOCTL_ASAHI_VM_DESTROY,&vm);}
    if(a->fd>=0)close(a->fd);
    free(a->weights);pthread_mutex_destroy(&a->mutex);pthread_mutex_destroy(&a->graph_mutex);free(a);
}
/* Apple SoCs pair efficiency and performance clusters. SSD completion
 * (block, dm-crypt and page-cache work run by io_uring workers) is several
 * times slower on the efficiency cores, so keep the engine thread and the
 * workers it creates on the fastest cluster. DS4_ASAHI_CPU_AFFINITY=0 skips. */
static void prefer_performance_cores(void) {
    const char *e=getenv("DS4_ASAHI_CPU_AFFINITY");
    if(e&&!strcmp(e,"0"))return;
    unsigned long freq[CPU_SETSIZE]={0},best=0;
    long cpus=sysconf(_SC_NPROCESSORS_CONF);
    if(cpus<=0||cpus>CPU_SETSIZE)return;
    for(long c=0;c<cpus;c++) {
        char path[96];snprintf(path,sizeof(path),"/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq",c);
        FILE *f=fopen(path,"r");if(!f)continue;
        if(fscanf(f,"%lu",&freq[c])!=1)freq[c]=0;
        fclose(f);if(freq[c]>best)best=freq[c];
    }
    cpu_set_t current,set;CPU_ZERO(&set);
    if(!best||sched_getaffinity(0,sizeof(current),&current))return;
    for(long c=0;c<cpus;c++)if(freq[c]==best&&CPU_ISSET(c,&current))CPU_SET(c,&set);
    if(CPU_COUNT(&set)&&CPU_COUNT(&set)<CPU_COUNT(&current))sched_setaffinity(0,sizeof(set),&set);
}
ds4_asahi *ds4_asahi_open(int model_fd,uint64_t model_bytes,uint64_t cache_bytes,char *err,size_t errlen) {
    ds4_asahi *a=calloc(1,sizeof(*a));
    if(!a){if(errlen)snprintf(err,errlen,"Asahi context: out of memory");return NULL;}
    a->fd=-1;a->model_fd=model_fd;a->model_bytes=model_bytes;a->batch_seq=1;
    const char *profile=getenv("DS4_ASAHI_PROFILE");
    a->profile=profile && strcmp(profile,"0")!=0;
    a->profile_ops=profile && !strcmp(profile,"ops");
    const char *lut=getenv("DS4_ASAHI_MOE_LUT");
    a->lut_gate=lut && (!strcmp(lut,"iq2") || !strcmp(lut,"both"));
    a->lut_down=lut && (!strcmp(lut,"q2") || !strcmp(lut,"both"));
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
       !bo_alloc(a,&a->graph_args,ARENAS*BATCH_SLOTS*GRAPH_ARGS_STRIDE,a->shader_base+(36u<<20))||
       !bo_alloc(a,&a->code,CODE_BYTES,a->shader_base)||
       !bo_alloc(a,&a->scratch,SCRATCH_BYTES,a->shader_base+(4ull<<30)))goto bad;
    /* Max supported K is 32768. Down uses six inputs, 16 floats per quartet. */
    if((a->lut_gate||a->lut_down) &&
       !ds4_asahi_buffer_alloc(a,&a->lut_tables,32768u*(a->lut_down?24:9)*sizeof(float)))goto bad;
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
    memcpy(a->scratch.cpu+0x10800,cuda_ksigns_iq2xs,sizeof(cuda_ksigns_iq2xs));
    memcpy(a->scratch.cpu+0x11000,cuda_ksigns_iq2xs,sizeof(cuda_ksigns_iq2xs));
    struct drm_asahi_queue_create q={.vm_id=a->vm,.priority=DRM_ASAHI_PRIORITY_LOW,.usc_exec_base=a->shader_base};
    if(!call(a,DRM_IOCTL_ASAHI_QUEUE_CREATE,&q,"queue create"))goto bad;
    a->queue=q.queue_id;
    for(unsigned i=0;i<ARENAS;i++)if(drmSyncobjCreate(a->fd,0,&a->arena[i].sync)){fail(a,"sync create",errno);goto bad;}
    const char *chunk=getenv("DS4_ASAHI_READ_CHUNK_KB");
    a->read_chunk=(chunk?strtoull(chunk,NULL,10):1024)<<10;
    if(a->read_chunk<16384)a->read_chunk=16384;
    a->read_chunk&=~16383ull;
    if(SLOT_BYTES/a->read_chunk>READ_RING/4)a->read_chunk=SLOT_BYTES/(READ_RING/4);
    const char *drop=getenv("DS4_ASAHI_DROP_FILE_CACHE");
    a->keep_file_cache=!(drop&&strcmp(drop,"0"));
    prefer_performance_cores();
    int r=io_uring_queue_init(READ_RING,&a->ring,0);if(r){fail(a,"io_uring init",-r);goto bad;}
    a->ring_ready=true;
    fprintf(stderr,"ds4: native Asahi G13%c: %.2f GiB bounded weight cache; SSD streaming; native graph compute\n",
            p.gpu_variant,a->budget/1073741824.0);
    return a;
bad:
    if(errlen)snprintf(err,errlen,"%s",a->error);
    ds4_asahi_close(a);return NULL;
}

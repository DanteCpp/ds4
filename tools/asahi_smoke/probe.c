/* SPDX-License-Identifier: MIT
 * Packet encoding and barrier policy derived from Mesa:
 * Copyright 2021-2025 Alyssa Rosenzweig
 * Copyright 2023-2025 Valve Corporation
 *
 * Native G13X smoke probe. Packet fields follow Mesa 26.2.5 cmdbuf.xml.
 * No graphics API is loaded. Keep allocations small and waits bounded. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <liburing.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <xf86drm.h>
#include <drm/asahi_drm.h>
#define __device__ static
#define __constant__
#include "../../ds4_iq2_tables_cuda.inc"

static float half(const void *p) {
    _Float16 x; memcpy(&x,p,2); return (float)x;
}
static float weight(const uint8_t *block, unsigned k, int iq2) {
    if (!iq2) {
        unsigned group=k/16, l=k%16;
        unsigned q=(block[16+32*(group/8)+16*(group&1)+l] >> (((group/2)&3)*2))&3;
        return half(block+80)*(block[group]&15)*q-half(block+82)*(block[group]>>4);
    }
    const uint8_t *q=block+2+(k/32)*8;
    uint32_t signs; memcpy(&signs,q+4,4);
    unsigned l=(k%32)/8,j=k%8;
    unsigned sign=cuda_ksigns_iq2xs[(signs>>(7*l))&127];
    unsigned mag=(cuda_iq2xxs_grid[q[l]]>>(j*8))&255;
    return half(block)*0.125f*(2*(signs>>28)+1)*(float)mag*((sign&(1u<<j))?-1:1);
}
static uint64_t disk_bytes(void) {
    FILE *f=fopen("/proc/self/io","r"); char line[160]; unsigned long long n=0;
    if (!f) return 0;
    while(fgets(line,sizeof(line),f)) if(sscanf(line,"read_bytes: %llu",&n)==1) break;
    fclose(f); return n;
}

static uint64_t ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}
static void check(int ok, const char *what) {
    if (!ok) { fprintf(stderr, "%s: %s\n", what, strerror(errno)); exit(1); }
}
static void put(void *p, uint64_t value, unsigned bytes) {
    memcpy(p, &value, bytes);
}
static void read_exact(int fd, void *p, size_t bytes, uint64_t offset) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, (char *)p + done, bytes - done, offset + done);
        check(n > 0, "pread complete range"); done += n;
    }
}
static void load_shader(const char *path, void *map) {
    int fd=open(path,O_RDONLY|O_CLOEXEC); check(fd>=0,"open shader");
    struct stat st; check(fstat(fd,&st)==0 && st.st_size>0 && st.st_size<4096,"shader size");
    read_exact(fd,map,st.st_size,0);close(fd);
}
static void usc_write(uint8_t *usc, uint64_t args, uint32_t code) {
    put(usc,0x1dull|(24ull<<20)|((args>>2)<<26),8); usc+=8;
    put(usc,0x4dull|(0x24ull<<10),4); usc+=4;
    put(usc,0x0dull|(3ull<<10)|((uint64_t)code<<16),6); usc+=6;
    put(usc,0x8dull|(6ull<<8),4); usc+=4;
    put(usc,0x88,2);
}
static uint32_t *dispatch(uint32_t *s, unsigned pipeline, unsigned count) {
    *s++=2;*s++=pipeline;
    *s++=count;*s++=1;*s++=1;
    *s++=32;*s++=1;*s++=1;
    /* Conservative dependency barrier copied from Mesa 26.2.5 G13X. */
    *s++=0x600fffff;return s;
}
int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: %s MODEL FILE_OFFSET SHADER.bin [q2|iq2]\n", argv[0]);
        return 2;
    }
    int quant=argc==5, iq2=quant && !strcmp(argv[4],"iq2");
    check(!quant || iq2 || !strcmp(argv[4],"q2"),"quant type");
    setvbuf(stdout, NULL, _IOLBF, 0);
    int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    check(fd >= 0, "open render node");
    drmVersionPtr version = drmGetVersion(fd);
    check(version && !strcmp(version->name, "asahi"), "require asahi");
    printf("driver=%s version=%d.%d.%d\n", version->name,
           version->version_major, version->version_minor, version->version_patchlevel);
    drmFreeVersion(version);
    struct drm_asahi_params_global params = {0};
    struct drm_asahi_get_params get = {.pointer=(uintptr_t)&params, .size=sizeof(params)};
    check(ioctl(fd, DRM_IOCTL_ASAHI_GET_PARAMS, &get) == 0, "get params");
    printf("gpu=G%u%c chip=%x max_khz=%u vm=%#" PRIx64 "..%#" PRIx64 "\n",
           params.gpu_generation, params.gpu_variant, params.chip_id,
           params.max_frequency_khz, (uint64_t)params.vm_start, (uint64_t)params.vm_end);
    check(params.gpu_generation == 13 && params.gpu_variant != 'G', "require G13X");
    uint64_t kernel_bytes = params.vm_kernel_min_size;
    if (kernel_bytes < (32ull<<30)) kernel_bytes = 32ull<<30;
    struct drm_asahi_vm_create vm = {
        .kernel_start=params.vm_end-kernel_bytes, .kernel_end=params.vm_end};
    check(ioctl(fd, DRM_IOCTL_ASAHI_VM_CREATE, &vm) == 0, "vm create");
    uint64_t base = (params.vm_start + 0xffffffffull) & ~0xffffffffull;
    if (base < (1ull<<36)) base = 1ull<<36;
    const size_t total = 16<<20, input = 1<<20, output = 8<<20, bytes = 4<<20;
    check(base + total < vm.kernel_start, "GPU VA bounds");
    struct drm_asahi_gem_create gem = {.size=total, .flags=DRM_ASAHI_GEM_WRITEBACK};
    check(ioctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, &gem) == 0, "gem create");
    struct drm_asahi_gem_mmap_offset mo = {.handle=gem.handle};
    check(ioctl(fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, &mo) == 0, "mmap offset");
    uint8_t *map = mmap(NULL, total, PROT_READ|PROT_WRITE, MAP_SHARED, fd, mo.offset);
    check(map != MAP_FAILED, "mmap gem");
    struct drm_asahi_gem_bind_op op = {.handle=gem.handle, .range=total, .addr=base,
        .flags=DRM_ASAHI_BIND_READ|DRM_ASAHI_BIND_WRITE};
    struct drm_asahi_vm_bind bind = {.vm_id=vm.vm_id, .num_binds=1,
        .stride=sizeof(op), .userptr=(uintptr_t)&op};
    check(ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, &bind) == 0, "vm bind");
    printf("allocation=PASS bytes=%zu CPU_mapping=writeback GPU_mapping=read_write\n", total);
    int model = open(argv[1], O_RDONLY|O_CLOEXEC);
    check(model >= 0, "open model");
    uint64_t file_offset = strtoull(argv[2], NULL, 0);
    uint64_t aligned = file_offset & ~16383ull;
    struct stat model_st; check(fstat(model,&model_st)==0,"model stat");
    check(aligned+bytes <= (uint64_t)model_st.st_size,"complete local input range");
    uint64_t t = ns();
    read_exact(model, map+input, bytes, aligned);
    printf("buffered_pread_into_GEM=PASS bytes=%zu ms=%.3f\n", bytes, (ns()-t)/1e6);
    struct io_uring ring;
    int ret = io_uring_queue_init(8, &ring, 0);
    printf("io_uring_setup=%s result=%d\n", ret ? "FAIL" : "PASS", ret);
    if (!ret) {
        struct iovec iov = {.iov_base=map+input, .iov_len=bytes};
        ret = io_uring_register_buffers(&ring, &iov, 1);
        printf("io_uring_register_GEM=%s result=%d detail=%s\n",
               ret ? "FAIL" : "PASS", ret, ret ? strerror(-ret) : "registered");
        if (!ret) io_uring_unregister_buffers(&ring);
        void *anon=NULL; check(posix_memalign(&anon,16384,bytes)==0,"aligned host alloc");
        memset(anon,0,bytes); iov.iov_base=anon;
        ret=io_uring_register_buffers(&ring,&iov,1);
        printf("io_uring_register_anonymous=%s result=%d\n",ret?"FAIL":"PASS",ret);
        if (!ret) io_uring_unregister_buffers(&ring);
        io_uring_queue_exit(&ring);
        free(anon);
    }
    int direct = open(argv[1], O_RDONLY|O_DIRECT|O_CLOEXEC);
    if (direct >= 0) {
        uint64_t disk0=disk_bytes(); t=ns(); errno=0;
        ssize_t n=pread(direct, map+input, bytes, aligned);
        printf("O_DIRECT_into_GEM=%s bytes=%zd errno=%d detail=%s ms=%.3f\n",
               n==(ssize_t)bytes ? "PASS" : "FAIL", n, errno, strerror(errno), (ns()-t)/1e6);
        printf("O_DIRECT_GEM_warm_storage_read_bytes=%" PRIu64 " (success alone does not prove direct DMA)\n",disk_bytes()-disk0);
        check(posix_fadvise(model,aligned,bytes,POSIX_FADV_DONTNEED)==0,"evict own tested file range");
        disk0=disk_bytes(); t=ns();
        n=pread(direct,map+input,bytes,aligned);
        printf("O_DIRECT_GEM_evicted bytes=%zd ms=%.3f storage_read_bytes=%" PRIu64 "\n",n,(ns()-t)/1e6,disk_bytes()-disk0);
        void *anon=NULL; check(posix_memalign(&anon,16384,bytes)==0,"direct host alloc");
        disk0=disk_bytes(); t=ns(); n=pread(direct,anon,bytes,aligned);
        printf("O_DIRECT_anonymous bytes=%zd ms=%.3f storage_read_bytes=%" PRIu64 "\n",n,(ns()-t)/1e6,disk_bytes()-disk0);
        check(n==(ssize_t)bytes && memcmp(anon,map+input,bytes)==0,"direct paths same file bytes");
        free(anon);
        close(direct);
    } else printf("O_DIRECT_open=FAIL errno=%d\n", errno);
    /* Restore known input after failed I/O paths. */
    read_exact(model, map+input, bytes, aligned);
    uint8_t *reference=malloc(bytes); check(reference != NULL, "reference alloc");
    read_exact(model, reference, bytes, aligned);
    ret=io_uring_queue_init(8,&ring,0);
    check(ret==0,"async read queue");
    memset(map+input,0xa5,bytes);
    check(posix_fadvise(model,aligned,bytes,POSIX_FADV_DONTNEED)==0,"evict async test range");
    uint64_t async_disk=disk_bytes();t=ns();
    struct io_uring_sqe *sqe=io_uring_get_sqe(&ring);
    check(sqe!=NULL,"async SQE");
    io_uring_prep_read(sqe,model,map+input,bytes,aligned);
    check(io_uring_submit(&ring)==1,"async submit");
    struct io_uring_cqe *cqe=NULL;
    struct __kernel_timespec timeout={.tv_sec=5};
    ret=io_uring_wait_cqe_timeout(&ring,&cqe,&timeout);
    check(ret==0 && cqe->res==(int)bytes,"async read complete (5s)");
    printf("io_uring_buffered_GEM_read=PASS bytes=%zu ms=%.3f storage_read_bytes=%" PRIu64 "\n",
        bytes,(ns()-t)/1e6,disk_bytes()-async_disk);
    io_uring_cqe_seen(&ring,cqe);io_uring_queue_exit(&ring);
    check(memcmp(map+input,reference,bytes)==0,"async GEM bytes match independent pread");
    memset(map+output, 0xa5, bytes);
    load_shader(argv[3],map+0x4000);
    /* u0:u1=input GPU VA; u2:u3=output GPU VA. */
    put(map+0x10000,base+input+(quant?file_offset-aligned:0),8); put(map+0x10008,base+output,8);
    unsigned cols=iq2?4096:2048, rows=iq2?2048:4096;
    float *x=(float *)(map+0x30000);
    for(unsigned i=0;i<cols;i++) x[i]=((int)(i*17%63)-31)/32.0f;
    put(map+0x10010,base+0x30000,8);
    put(map+0x10018,base+0x34000,8);
    put(map+0x10020,base+0x35000,8);
    put(map+0x10028,base+output+(2<<20),8);
    memcpy(map+0x34000,cuda_iq2xxs_grid,sizeof(cuda_iq2xxs_grid));
    memcpy(map+0x35000,cuda_ksigns_iq2xs,sizeof(cuda_ksigns_iq2xs));
    usc_write(map+0x8000,base+0x10000,0x4000);
    uint32_t *stream=(uint32_t *)(map+0x20000);
    stream=dispatch(stream,0x8000,quant?cols*rows/32:bytes/4);
    if(quant) {
        char path[4096]; check(strlen(argv[3])+8<sizeof(path),"shader path size");
        snprintf(path,sizeof(path),"%.*s_reduce.bin",(int)strlen(argv[3])-4,argv[3]);
        load_shader(path,map+0x5000);
        usc_write(map+0x8100,base+0x10000,0x5000);
        stream=dispatch(stream,0x8100,rows);
    }
    *stream++=0x40000000; *stream++=0;
    struct drm_asahi_queue_create queue={.vm_id=vm.vm_id,
        .priority=DRM_ASAHI_PRIORITY_LOW,.usc_exec_base=base};
    check(ioctl(fd,DRM_IOCTL_ASAHI_QUEUE_CREATE,&queue)==0,"queue create");
    uint32_t sync=0; check(drmSyncobjCreate(fd,0,&sync)==0,"sync create");
    struct { struct drm_asahi_cmd_header header; struct drm_asahi_cmd_compute compute; } command={
        .header={.cmd_type=DRM_ASAHI_CMD_COMPUTE,.size=sizeof(struct drm_asahi_cmd_compute),
            .vdm_barrier=DRM_ASAHI_BARRIER_NONE,.cdm_barrier=0},
        .compute={.cdm_ctrl_stream_base=base+0x20000,
            .cdm_ctrl_stream_end=base+(uint8_t *)stream-map}};
    struct drm_asahi_sync signal={.sync_type=DRM_ASAHI_SYNC_SYNCOBJ,.handle=sync};
    struct drm_asahi_submit submit={.syncs=(uintptr_t)&signal,.out_sync_count=1,
        .cmdbuf=(uintptr_t)&command,.cmdbuf_size=sizeof(command),.queue_id=queue.queue_id};
    __sync_synchronize(); t=ns();
    check(ioctl(fd,DRM_IOCTL_ASAHI_SUBMIT,&submit)==0,"compute submit");
    check(drmSyncobjWait(fd,&sync,1,ns()+2000000000ull,DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,NULL)==0,"compute wait (2s)");
    __sync_synchronize();
    printf("native_%s_submit_wait_ms=%.3f\n",quant?argv[4]:"copy",(ns()-t)/1e6);
    int match=1;
    if (quant) {
        const uint8_t *w=reference+(file_offset-aligned);
        const float *gpu=(float *)(map+output+(2<<20));
        unsigned stride=iq2?66:84, failures=0;
        double max_error=0, sum_error2=0,sum_ref2=0;
        for(unsigned row=0;row<rows;row++) {
            double expect=0,actual=0;
            for(unsigned k=0;k<cols;k++) expect+=(double)weight(w+((size_t)row*cols+k)/256*stride,k%256,iq2)*x[k];
            actual=gpu[row];
            double error=fabs(actual-expect); if(error>max_error)max_error=error;
            sum_error2+=error*error;sum_ref2+=expect*expect;
            if(!isfinite(actual)||error>1e-4+1e-4*fabs(expect)) {
                if(failures<3)printf("row_mismatch=%u expected=%.9g actual=%.9g\n",row,expect,actual);
                failures++;
            }
        }
        match=failures==0;
        printf("native_%s_expert_matvec=%s rows=%u cols=%u failed_rows=%u max_abs_error=%.9g relative_l2=%.9g source_offset=%" PRIu64 "\n",
            argv[4],match?"PASS":"FAIL",rows,cols,failures,max_error,sqrt(sum_error2/sum_ref2),file_offset);
        printf("matvec_scope=GPU_partial_dots_and_GPU_final_reduction synthetic_input=true\n");
    } else {
      match=memcmp(reference,map+output,bytes)==0;
      printf("native_GPU_read_DeepSeek_streamed_bytes=%s bytes=%zu source_offset=%" PRIu64 "\n",
             match ? "PASS" : "FAIL",bytes,aligned);
    }
    if (!match && !quant) for (size_t i=0;i<bytes;i++) if(reference[i]!=map[output+i]) {
        printf("first_mismatch=%zu expected=%02x actual=%02x\n",i,reference[i],map[output+i]);break;
    }
    if(!quant && match) {
        load_shader("tools/asahi_smoke/chain.bin",map+0x6000);
        usc_write(map+0x8200,base+0x10000,0x6000);
        const unsigned counts[]={1,100,1000};
        for(unsigned ci=0;ci<3;ci++) {
            unsigned count=counts[ci];double timings[9];
            for(unsigned rep=0;rep<9;rep++) {
                memset(map+output,0,32*4);
                stream=(uint32_t *)(map+0x20000);
                for(unsigned i=0;i<count;i++)stream=dispatch(stream,0x8200,32);
                *stream++=0x40000000;*stream++=0;
                command.compute.cdm_ctrl_stream_end=base+((uint8_t *)stream-map);
                check(drmSyncobjReset(fd,&sync,1)==0,"reset chain sync");
                __sync_synchronize();t=ns();
                check(ioctl(fd,DRM_IOCTL_ASAHI_SUBMIT,&submit)==0,"chain submit");
                check(drmSyncobjWait(fd,&sync,1,ns()+2000000000ull,DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,NULL)==0,"chain wait");
                timings[rep]=(ns()-t)/1e3;__sync_synchronize();
                for(unsigned i=0;i<32;i++)check(((uint32_t *)(map+output))[i]==count,"dependent dispatch correctness");
            }
            for(unsigned i=0;i<9;i++)for(unsigned j=i+1;j<9;j++)if(timings[j]<timings[i]){
                double v=timings[i];timings[i]=timings[j];timings[j]=v;}
            printf("dependent_dispatches=PASS count=%u repetitions=9 median_submit_wait_us=%.3f min_us=%.3f max_us=%.3f\n",
                count,timings[4],timings[0],timings[8]);
        }
    }
    drmSyncobjDestroy(fd,sync);
    struct drm_asahi_queue_destroy qd={.queue_id=queue.queue_id}; ioctl(fd,DRM_IOCTL_ASAHI_QUEUE_DESTROY,&qd);
    munmap(map,total); free(reference); close(model);
    struct drm_gem_close gc={.handle=gem.handle}; ioctl(fd,DRM_IOCTL_GEM_CLOSE,&gc);
    struct drm_asahi_vm_destroy vd={.vm_id=vm.vm_id}; ioctl(fd,DRM_IOCTL_ASAHI_VM_DESTROY,&vd);
    close(fd); return match ? 0 : 1;
}

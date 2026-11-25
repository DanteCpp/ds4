/* Probe: can an O_DIRECT read (and io_uring O_DIRECT read) target a
 * DRM_ASAHI GEM writeback mmap? Also reports udmabuf/PRIME availability.
 * No GPU work is submitted. */
#define _GNU_SOURCE
#include <drm/asahi_drm.h>
#include <xf86drm.h>
#include <liburing.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
int main(int argc,char**argv){
    int fd=-1;
    for(int i=128;i<136&&fd<0;i++){char p[64];snprintf(p,64,"/dev/dri/renderD%d",i);int f=open(p,O_RDWR|O_CLOEXEC);if(f<0)continue;
        drmVersionPtr v=drmGetVersion(f);if(v&&!strcmp(v->name,"asahi")){fd=f;printf("device %s\n",p);}else close(f);if(v)drmFreeVersion(v);}
    if(fd<0){puts("no asahi render node");return 1;}
    uint64_t cap=0;drmGetCap(fd,DRM_CAP_PRIME,&cap);printf("DRM_CAP_PRIME=0x%llx (1=import,2=export)\n",(unsigned long long)cap);
    printf("/dev/udmabuf %s\n",access("/dev/udmabuf",R_OK|W_OK)==0?"accessible":"not accessible");
    size_t bytes=4u<<20;
    struct drm_asahi_gem_create c={.size=bytes,.flags=DRM_ASAHI_GEM_WRITEBACK};
    if(ioctl(fd,DRM_IOCTL_ASAHI_GEM_CREATE,&c)){perror("GEM create");return 1;}
    struct drm_asahi_gem_mmap_offset m={.handle=c.handle};
    if(ioctl(fd,DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET,&m)){perror("mmap offset");return 1;}
    unsigned char *p=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,m.offset);
    if(p==MAP_FAILED){perror("mmap");return 1;}
    memset(p,0,bytes);
    int mf=open(argv[1],O_RDONLY|O_DIRECT),bf=open(argv[1],O_RDONLY);
    off_t off=(off_t)40<<30;
    ssize_t n=pread(mf,p,2162688,off);
    printf("O_DIRECT pread into GEM mmap: %zd (%s)\n",n,n<0?strerror(errno):"ok");
    struct io_uring r;io_uring_queue_init(8,&r,0);
    struct io_uring_sqe*s=io_uring_get_sqe(&r);io_uring_prep_read(s,mf,p,2162688,off+(64<<20));io_uring_submit(&r);
    struct io_uring_cqe*q;io_uring_wait_cqe(&r,&q);printf("io_uring O_DIRECT read into GEM mmap: %d (%s)\n",q->res,q->res<0?strerror(-q->res):"ok");io_uring_cqe_seen(&r,q);
    { unsigned char *ref=malloc(2162688); ssize_t k=pread(bf,ref,2162688,off+(64<<20)); posix_fadvise(bf,off+(64<<20),2162688,POSIX_FADV_DONTNEED);
      printf("O_DIRECT GEM bytes match buffered read: %s (%zd)\n", k==2162688&&!memcmp(ref,p,2162688)?"yes":"NO",k);
      /* timing: 20 random 2,162,688-byte O_DIRECT reads into GEM vs malloc */
      unsigned char *h2=aligned_alloc(16384,4u<<20); double tg=0,th=0; unsigned long long x=88172645463325252ull;
      for(int i=0;i<40;i++){ x^=x<<13;x^=x>>7;x^=x<<17; off_t o=((off_t)(1ull<<30)+(off_t)(x%(78ull<<30)))&~(off_t)16383;
        double a=now(); pread(mf,(i&1)?p:h2,2162688,o); double d=now()-a; if(i&1)tg+=d; else th+=d; }
      printf("QD1 O_DIRECT 2.16MB: into GEM %.3f ms, into malloc %.3f ms (mean of 20)\n",tg/20,th/20); }
    /* memcpy bandwidth host buffer -> GEM writeback mapping (staging-copy cost) */
    unsigned char *h=aligned_alloc(16384,bytes);memset(h,1,bytes);
    double t0=now();for(int i=0;i<200;i++)memcpy(p,h,bytes);double t=now()-t0;
    printf("memcpy malloc->GEM mmap: %.2f GiB/s single thread\n",200.0*bytes/(t/1e3)/1073741824.0);
    t0=now();for(int i=0;i<200;i++)memcpy(h,p,bytes);t=now()-t0;
    printf("memcpy GEM mmap->malloc: %.2f GiB/s single thread\n",200.0*bytes/(t/1e3)/1073741824.0);
    return 0;
}

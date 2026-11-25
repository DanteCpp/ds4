/* Independent dequantize + FP64 dot oracle: fractional activations must never
 * pass through Q8 activation conversion. Includes tails and grouped inputs. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define __device__ static
#define __constant__ const
#include "ds4_iq2_tables_cuda.inc"
static unsigned rng=71;
static unsigned rnd(void){rng=rng*1664525u+1013904223u;return rng;}
static float half(const unsigned char *p){_Float16 h;memcpy(&h,p,2);return h;}
static double weight(const unsigned char *w,unsigned type,unsigned j){
    if(type==8)return half(w)*(double)(int8_t)w[2+j];
    if(type==10){unsigned sc=w[j/16],q=(w[16+(j/128)*32+j%32]>>((j%128)/32*2))&3;return half(w+80)*(double)(sc&15)*q-half(w+82)*(double)(sc>>4);}
    const unsigned char *p=w+2+(j/32)*8;uint32_t aux;memcpy(&aux,p+4,4);
    unsigned k=j%32/8,v=(cuda_iq2xxs_grid[p[k]]>>(8*(j%8)))&255;
    unsigned sign=cuda_ksigns_iq2xs[(aux>>(7*k))&127];
    return half(w)*(.5+(aux>>28))*.25*v*((sign>>(j%8))&1?-1:1);
}
static void compare(const float *got,const double *ref,unsigned n,const char *name){
    double err=0,norm=0,max=0;
    for(unsigned i=0;i<n;i++){assert(isfinite(got[i]));double d=got[i]-ref[i];err+=d*d;norm+=ref[i]*ref[i];max=fmax(max,fabs(d));}
    double rel=sqrt(err/fmax(norm,1e-30));
    if(rel>3e-6||max>2e-3){fprintf(stderr,"%s rel=%g max=%g\n",name,rel,max);exit(1);}
}
static void compare_half(const float *got,const double *ref,const double *bounds,unsigned n) {
    /* A float accumulation or exp rounding difference can cross a half
     * midpoint. Bound that separately from the unchanged FP32 oracle. */
    for(unsigned i=0;i<n;i++) {
        double ulp=fmax(0x1p-24,ldexp(1.0,ilogb(fmax(fabs(ref[i]),0x1p-14))-10));
        if(!isfinite(got[i])||got[i]!=(float)(_Float16)got[i]||fabs(got[i]-ref[i])>ulp+bounds[i]) {
            fprintf(stderr,"half expert row=%u got=%g ref=%g bound=%g\n",i,got[i],ref[i],ulp+bounds[i]);exit(1);
        }
    }
}
static void dense(void){
    char err[256];int fd=open("/dev/zero",O_RDONLY);assert(fd>=0);
    ds4_asahi *a=ds4_asahi_open(fd,1<<20,16ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,4<<20));
    unsigned widths[]={128,512,4096,16384,32768};double ref[13];
    for(unsigned k=0;k<5;k++)for(unsigned type=0;type<2;type++){
        unsigned n=widths[k];float *x=(float*)b.cpu;unsigned char *w=b.cpu+200000;
        for(unsigned j=0;j<n;j++)x[j]=sinf(j*.017f);
        for(unsigned r=0;r<13;r++){
            ref[r]=0;
            for(unsigned j=0;j<n;j++){
                float v=cosf((r*n+j)*.013f)*.03f;
                if(type){((_Float16*)w)[r*n+j]=v;v=(float)((_Float16*)w)[r*n+j];}else ((float*)w)[r*n+j]=v;
                ref[r]+=(double)v*x[j];
            }
        }
        ds4_asahi_args args={.p={b.va+180000,b.va+200000,b.va},.n={n,13,type}};
        assert(ds4_asahi_dispatch(a,AG_FP_SMALL,&args,13));compare((float*)(b.cpu+180000),ref,13,"F16/F32 dense");
    }
    ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);puts("PASS F16/F32 vector dense projections");
}
static void rms(void){
    char err[256];int fd=open("/dev/zero",O_RDONLY);assert(fd>=0);
    ds4_asahi *a=ds4_asahi_open(fd,1<<20,16ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,1<<20));
    unsigned widths[]={128,512,1024,4096,16384};
    double *ref=malloc(3*16384*sizeof(double));assert(ref);
    for(unsigned k=0;k<5;k++)for(unsigned wt=0;wt<3;wt++)for(unsigned inplace=0;inplace<2;inplace++){
        unsigned n=widths[k];float *x=(float*)b.cpu,*w=(float*)(b.cpu+600000);
        for(unsigned j=0;j<n*3;j++)x[j]=sinf(j*.017f)*((j%23)+1);
        for(unsigned j=0;j<n;j++)if(wt==1)((_Float16*)w)[j]=1+sinf(j*.1f)*.2f;else w[j]=1+sinf(j*.1f)*.2f;
        for(unsigned r=0;r<3;r++){
            double ss=0;for(unsigned j=0;j<n;j++)ss+=(double)x[r*n+j]*x[r*n+j];
            double inv=1/sqrt(ss/n+1e-6);
            for(unsigned j=0;j<n;j++)ref[r*n+j]=x[r*n+j]*inv*(wt?(wt==1?(double)((_Float16*)w)[j]:w[j]):1);
        }
        uint64_t out=inplace?b.va:b.va+300000;
        ds4_asahi_args args={.p={out,b.va,wt?b.va+600000:0},.n={n,3,wt==1?1:0},.f={1e-6f}};
        assert(ds4_asahi_dispatch(a,AG_RMS,&args,3));compare((float*)(b.cpu+out-b.va),ref,n*3,"multi-group RMS");
    }
    free(ref);ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
    puts("PASS weighted/unweighted, FP16/FP32 weights and in-place multi-row RMS");
}
static void moe(void){
    enum {C=256,H=256,R=67};
    size_t gb=H*(C/256)*66,db=R*(H/256)*84,bytes=12*gb+6*db;
    unsigned char *w=malloc(bytes);assert(w);uint64_t offsets[3][6];
    for(size_t i=0;i<bytes;i++)w[i]=rnd()>>24;
    for(unsigned e=0;e<6;e++)for(unsigned t=0;t<3;t++){
        size_t off=t<2?(e*2+t)*gb:12*gb+e*db;offsets[t][e]=off;
        unsigned bs=t<2?66:84;size_t n=t<2?gb:db;
        for(size_t j=0;j<n;j+=bs){_Float16 d=.003f;memcpy(w+off+j+(t<2?0:80),&d,2);if(t==2){d=.0005f;memcpy(w+off+j+82,&d,2);}}
    }
    char path[]="asahi/metal-moe-XXXXXX",err[256];int fd=mkstemp(path);assert(fd>=0);unlink(path);assert(write(fd,w,bytes)==(ssize_t)bytes);
    ds4_asahi *a=ds4_asahi_open(fd,bytes,32ull<<20,err,sizeof(err));assert(a);
    ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,4<<20));
    float *x=(float*)b.cpu,*rw=(float*)(b.cpu+2000);double mids[6*H],ref[R];
    for(unsigned i=0;i<C;i++)x[i]=sinf(i*.731f);
    for(unsigned e=0;e<6;e++){
        rw[e]=.07f*(e+1);
        for(unsigned r=0;r<H;r++){
            double g=0,u=0;for(unsigned j=0;j<C;j++){
                g+=weight(w+offsets[0][e]+r*66,16,j)*x[j];
                u+=weight(w+offsets[1][e]+r*66,16,j)*x[j];
            }
            g=fmin(g,10);u=fmax(-10,fmin(u,10));mids[e*H+r]=g/(1+exp(-g))*u*rw[e];
        }
    }
    for(unsigned r=0;r<R;r++){
        ref[r]=0;for(unsigned e=0;e<6;e++)for(unsigned j=0;j<H;j++)ref[r]+=weight(w+offsets[2][e]+r*84,10,j)*mids[e*H+j];
    }
    assert(ds4_asahi_batch_begin(a));
    assert(ds4_asahi_moe_device(a,offsets,C,H,R,b.va,b.va+4096,b.va+16384,b.va+2000,10));
    assert(ds4_asahi_batch_end(a));
    compare((float*)(b.cpu+4096),mids,6*H,"six gate/up slots");
    compare((float*)(b.cpu+16384),ref,R,"six down sum");

    /* Every resident/missing partition must leave skipped outputs untouched,
     * never dereference missing weights, and reproduce the unsplit result
     * bit for bit after both gate launches and the ordered down reduction. */
    float expected_mid[6*H],expected_out[R];
    memcpy(expected_mid,b.cpu+4096,sizeof(expected_mid));
    memcpy(expected_out,b.cpu+16384,sizeof(expected_out));
    memcpy(b.cpu+32768,w,bytes);
    memcpy(b.cpu+400000,cuda_iq2xxs_grid,2048);
    memcpy(b.cpu+402048,cuda_ksigns_iq2xs,128);
    ds4_asahi_args gate={.p={b.va+4096,0,b.va,b.va+2000},.n={C,H,63},.f={10}};
    gate.p[16]=b.va+400000;
    ds4_asahi_args down={.p={b.va+16384,0,b.va+4096},.n={H,R}};
    for(unsigned e=0;e<6;e++)down.p[4+e]=b.va+32768+offsets[2][e];
    for(unsigned mask=0;mask<64;mask++) {
        for(unsigned j=0;j<6*H;j++)((float*)(b.cpu+4096))[j]=-12345;
        for(unsigned part=0;part<2;part++) {
            gate.n[2]=part?63^mask:mask;
            for(unsigned e=0;e<6;e++)for(unsigned t=0;t<2;t++)
                gate.p[4+e*2+t]=(gate.n[2]&(1u<<e))?b.va+32768+offsets[t][e]:0;
            assert(ds4_asahi_dispatch(a,AG_FP_MOE_GATE,&gate,6*H));
            if(!part)for(unsigned e=0;e<6;e++) {
                const float *got=(float*)(b.cpu+4096)+e*H;
                if(mask&(1u<<e))assert(!memcmp(got,expected_mid+e*H,H*sizeof(float)));
                else for(unsigned j=0;j<H;j++)assert(got[j]==-12345);
            }
        }
        assert(!memcmp(b.cpu+4096,expected_mid,sizeof(expected_mid)));
        assert(ds4_asahi_dispatch(a,AG_FP_MOE_DOWN,&down,R));
        assert(!memcmp(b.cpu+16384,expected_out,sizeof(expected_out)));
    }
    /* Repeated experts occur in different selected slots and token tails.
     * Compare every intermediate and down row with a dequantized FP64 dot. */
    enum {STRIDE=8192};ds4_asahi_expert_offsets batch_offsets[65];
    double expect[6*R],bounds[6*H];
    for(unsigned shape=0;shape<21;shape++) {
        unsigned tokens=shape<17?shape+1:shape==17?31:shape==18?32:shape==19?33:65;
        for(unsigned t=0;t<tokens;t++) {
            float *tx=(float*)b.cpu+t*STRIDE,*tr=tx+500;
            for(unsigned j=0;j<C;j++)tx[j]=sinf((j+t*31)*.731f);
            for(unsigned e=0;e<6;e++) {
                tr[e]=.07f*(e+1);
                for(unsigned part=0;part<3;part++)batch_offsets[t].part[part][e]=offsets[part][(e+t)%6];
            }
        }
        assert(ds4_asahi_batch_begin(a));
        assert(ds4_asahi_moe_batch_device(a,batch_offsets,tokens,C,H,R,STRIDE,b.va,b.va+4096,b.va+16384,b.va+2000,10));
        assert(ds4_asahi_batch_end(a));
        for(unsigned t=0;t<tokens;t++) {
            float *tx=(float*)b.cpu+t*STRIDE,*tr=tx+500;
            for(unsigned e=0;e<6;e++)for(unsigned r=0;r<H;r++) {
                double g=0,u=0,ga=0,ua=0;for(unsigned j=0;j<C;j++) {
                    double gw=weight(w+batch_offsets[t].part[0][e]+r*66,16,j);
                    double uw=weight(w+batch_offsets[t].part[1][e]+r*66,16,j),xv=tx[j];
                    if(tokens>8){gw=(float)(_Float16)gw;uw=(float)(_Float16)uw;xv=(float)(_Float16)xv;}
                    g+=gw*xv;u+=uw*xv;ga+=fabs(gw*xv);ua+=fabs(uw*xv);
                }
                g=fmin(g,10);u=fmax(-10,fmin(u,10));mids[e*H+r]=g/(1+exp(-g))*u*tr[e];
                /* Standard gamma_K FP32 dot bound, propagated through
                 * |SwiGLU'| < 1.1, clipping, and the route multiplier. */
                double gamma=(C*0x1p-24)/(1-C*0x1p-24);
                bounds[e*H+r]=tr[e]*gamma*(1.1*fabs(u)*ga+fabs(g/(1+exp(-g)))*ua)+fabs(mids[e*H+r])*0x1p-20;
                if(tokens>8)mids[e*H+r]=(float)(_Float16)mids[e*H+r];
            }
            if(tokens>8)compare_half(tx+1024,mids,bounds,6*H);
            else compare(tx+1024,mids,6*H,"batched expert gate/up");
            for(unsigned e=0;e<6;e++)for(unsigned r=0;r<R;r++) {
                double sum=0;for(unsigned j=0;j<H;j++) {
                    double dw=weight(w+batch_offsets[t].part[2][e]+r*84,10,j);
                    if(tokens>8)dw=(float)(_Float16)dw;
                    sum+=dw*(tokens>8?tx[1024+e*H+j]:mids[e*H+j]);
                }
                expect[e*R+r]=sum;
            }
            compare(tx+4096,expect,6*R,"batched expert down");
        }
    }
    ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);free(w);
    puts("PASS six-expert FP64 oracle, all 64 streaming partitions, and expert matrix tails through 65 tokens");
}
int main(void){
    unsigned types[]={8,10,16},widths[]={256,2048,4096,32768};
    for(unsigned ti=0;ti<3;ti++)for(unsigned ci=0;ci<4;ci++){
        unsigned type=types[ti],cols=widths[ci],rows=67,block=type==8?32:256,bs=type==8?34:type==10?84:66;
        size_t rb=cols/block*bs,bytes=rows*rb;
        unsigned char *w=malloc(bytes*2);assert(w);
        for(size_t i=0;i<bytes*2;i++)w[i]=rnd()>>24;
        for(size_t i=0;i<bytes*2;i+=bs){_Float16 d=(float)(1+rnd()%9)/1024;memcpy(w+i+(type==10?80:0),&d,2);if(type==10){d=.0007f;memcpy(w+i+82,&d,2);}}
        char path[]="asahi/metal-math-XXXXXX",err[256];int fd=mkstemp(path);assert(fd>=0);unlink(path);assert(write(fd,w,bytes*2)==(ssize_t)(bytes*2));
        ds4_asahi *a=ds4_asahi_open(fd,bytes*2,32ull<<20,err,sizeof(err));assert(a);
        ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,1<<20));float *x=(float*)b.cpu;
        for(unsigned j=0;j<cols*2;j++)x[j]=((int)(rnd()>>16)-32768)*.000017f;
        double ref[2][67];
        for(unsigned m=0;m<2;m++)for(unsigned r=0;r<rows;r++){
            double sum=0;for(unsigned j=0;j<cols;j++)sum+=weight(w+m*bytes+r*rb+(j/block)*bs,type,j%block)*x[j];ref[m][r]=sum;
        }
        assert(ds4_asahi_batch_begin(a));
        for(unsigned m=0;m<2;m++)assert(ds4_asahi_matvec_device(a,type,m*bytes,cols,rows,b.va,0,b.va+300000+m*512));
        assert(ds4_asahi_batch_end(a));
        compare((float*)(b.cpu+300000),ref[0],rows,"matrix gate");compare((float*)(b.cpu+300512),ref[1],rows,"matrix up");
        if(type!=10){
            *(float*)(b.cpu+302000)=.75f;
            assert(ds4_asahi_matvec_pair_device(a,type,0,bytes,cols,rows,b.va,0,b.va+301024,10,b.va+302000,0));
            double mid[67];for(unsigned r=0;r<rows;r++){double g=fmin(ref[0][r],10),u=fmax(-10,fmin(10,ref[1][r]));mid[r]=g/(1+exp(-g))*u*.75;}
            compare((float*)(b.cpu+301024),mid,rows,"fused SwiGLU");
        }
        if(type==8){
            for(unsigned r=0;r<rows;r++){double sum=0;for(unsigned j=0;j<cols;j++)sum+=weight(w+bytes+r*rb+(j/32)*34,8,j%32)*x[cols+j];ref[1][r]=sum;}
            assert(ds4_asahi_matvec_grouped_device(a,0,cols,rows,2,b.va,0,b.va+303000));
            compare((float*)(b.cpu+303000),ref[0],rows,"group 0");compare((float*)(b.cpu+303000)+rows,ref[1],rows,"group 1");
        }
        free(w);ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
        printf("PASS FP32 type=%u cols=%u rows=%u\n",type,cols,rows);fflush(stdout);
    }
    dense();rms();moe();return 0;
}

/* Exercise native compiler output and device-buffer operator chaining. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <stdlib.h>
static void run(ds4_asahi *a,enum ds4_asahi_op op,ds4_asahi_args args,unsigned n){
    if(!ds4_asahi_dispatch(a,op,&args,n)){fprintf(stderr,"%s\n",ds4_asahi_error(a));_exit(1);}
}
int main(void){
    char err[256];int fd=open("/dev/zero",O_RDONLY);
    ds4_asahi *a=ds4_asahi_open(fd,1<<20,32<<20,err,sizeof(err));
    if(!a){puts(err);return 1;}ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,1<<20));
    float *p=(float*)b.cpu;uint64_t v=b.va;
    run(a,AG_FILL,(ds4_asahi_args){.p={v},.n={1025},.f={3.25f}},1025);
    for(int i=0;i<1025;i++)if(p[i]!=3.25f){printf("fill[%d]=%g\n",i,p[i]);return 1;}
    /* More than one command arena, distinct stack arguments, and a dependent
     * read/write after each dispatch exercise immutable arguments and flush. */
    assert(ds4_asahi_batch_begin(a));
    for(unsigned i=0;i<1100;i++) {
        run(a,AG_FILL,(ds4_asahi_args){.p={v+i*4},.n={1},.f={(float)i}},1);
        run(a,AG_ADD,(ds4_asahi_args){.p={v+i*4,v+i*4},.n={1}},1);
    }
    assert(ds4_asahi_batch_end(a));
    for(unsigned i=0;i<1100;i++)assert(p[i]==2.0f*i);
    /* Full-SIMD loads must retain all eight scalar FMA chains, including a
     * row count that does not fill a hardware dispatch. */
    for(unsigned type=0;type<2;type++) {
        for(unsigned j=0;j<16384;j++)p[j]=sinf(j*.017f);
        for(unsigned r=0;r<13;r++)for(unsigned j=0;j<16384;j++) {
            float w=cosf((r*16384+j)*.013f)*.03f;
            if(type)((_Float16*)(b.cpu+131072))[r*16384+j]=w;
            else ((float*)(b.cpu+131072))[r*16384+j]=w;
        }
        run(a,AG_MAT_SMALL,(ds4_asahi_args){.p={v+65536,v+131072,v},.n={16384,13,type}},13);
        for(unsigned r=0;r<13;r++) {
            float s[8]={0};
            for(unsigned j=0;j<16384;j++) {
                float w=type?(float)((_Float16*)(b.cpu+131072))[r*16384+j]:((float*)(b.cpu+131072))[r*16384+j];
                s[j%8]=fmaf(w,p[j],s[j%8]);
            }
            float ref=((s[0]+s[4])+(s[1]+s[5]))+((s[2]+s[6])+(s[3]+s[7]));
            assert(ref==((float*)(b.cpu+65536))[r]);
        }
    }
    for(int i=0;i<4096;i++)p[i]=sinf(i*.017f);
    run(a,AG_RMS,(ds4_asahi_args){.p={v+32768,v},.n={4096,1},.f={1e-6f}},1);
    double ss=0;for(int i=0;i<4096;i++)ss+=(double)p[i]*p[i];float inv=1/sqrtf(ss/4096+1e-6f);double max=0;
    for(int i=0;i<4096;i++){double d=fabs(p[8192+i]-p[i]*inv);if(d>max)max=d;}printf("RMS max abs %.9g\n",max);assert(max<1e-6);
    run(a,AG_QUANT,(ds4_asahi_args){.p={v+65536,v+32768,v+98304},.n={32,128}},128);
    for(int k=0;k<128;k++){float am=0;for(int j=0;j<32;j++)am=fmaxf(am,fabsf(p[8192+k*32+j]));float d=am*(1.0f/127),iq=127/am;assert(fabsf(p[24576+k]-d)<1e-8);for(int j=0;j<32;j++)assert(p[16384+k*32+j]==nearbyintf(p[8192+k*32+j]*iq));}
    for(unsigned block=32;block<=256;block*=8) {
        run(a,AG_QUANT,(ds4_asahi_args){.p={v+65536,v+32768,v+98304},.n={block,4096/block}},4096/block);
        run(a,AG_QUANT_PACK,(ds4_asahi_args){.p={v+120000,v+32768,v+125000},.n={block,4096/block}},4096/block);
        for(unsigned j=0;j<4096;j++)assert(p[16384+j]==(float)((int8_t*)(b.cpu+120000))[j]);
        for(unsigned j=0;j<4096/block;j++)assert(p[24576+j]==((float*)(b.cpu+125000))[j]);
    }
    run(a,AG_ARGMAX,(ds4_asahi_args){.p={v+100000,v+32768},.n={4096}},1);
    int top=0;for(int i=1;i<4096;i++)if(p[8192+i]>p[8192+top])top=i;assert(*(int*)(b.cpu+100000)==top);
    for(unsigned i=0;i<129280;i++)p[i]=-INFINITY;
    p[127]=7;p[129279]=7;p[256]=NAN;
    run(a,AG_ARGMAX,(ds4_asahi_args){.p={v+600000,v},.n={129280}},1);
    assert(*(int*)(b.cpu+600000)==127);
    run(a,AG_ARGMAX,(ds4_asahi_args){.p={v+600000,v},.n={129280,128}},1);
    assert(*(int*)(b.cpu+600000)==129279);
    p[0]=NAN;run(a,AG_ARGMAX,(ds4_asahi_args){.p={v+600000,v},.n={129280}},1);
    assert(*(int*)(b.cpu+600000)==0);
    run(a,AG_ARGMAX,(ds4_asahi_args){.p={v+600000,v},.n={1,1}},1);
    assert(*(int*)(b.cpu+600000)==-1);

    /* exp inputs stay nonpositive in attention. Check the output before
     * normalization, so small errors cannot hide in a softmax ratio. */
    unsigned exp_bad=0;float exp_max=0;
    for(int i=0;i<65536;i++)p[i]=-(float)(i%65521)*80.0f/65521.0f;
    float *ex=malloc(65536*4);assert(ex);for(int i=0;i<65536;i++)ex[i]=expf(p[i]);
    memset(b.cpu+300000,0,64*4);
    run(a,AG_ATTN_SOFTMAX,(ds4_asahi_args){.p={v,v+300000,v+301000},.n={1024}},64);
    for(int i=0;i<65536;i++){exp_bad+=p[i]!=ex[i];float d=fabsf(p[i]-ex[i])/ex[i];if(d>exp_max)exp_max=d;}
    printf("expf differing=%u/65536 max relative %.9g\n",exp_bad,exp_max);assert(exp_max<2e-7f);free(ex);
    /* Ring order, compressed selection, sink normalization, and value sum. */
    uint64_t q=v,raw=v+140000,comp=v+150000,scores=v+160000,sinks=v+164000,den=v+165000,out=v+200000,mask=v+340000;
#define F(addr) ((float*)(b.cpu+(addr)-v))
    for(int h=0;h<64;h++)for(int j=0;j<512;j++)F(q)[h*512+j]=sinf((h*512+j)*.013f)*.2f;
    for(int i=0;i<3*512;i++)F(raw)[i]=cosf(i*.019f);
    for(int i=0;i<2*512;i++)F(comp)[i]=sinf(i*.023f);
    for(int h=0;h<64;h++)F(sinks)[h]=h*.01f;
    ((unsigned*)F(mask))[0]=0;((unsigned*)F(mask))[1]=1;
    run(a,AG_ATTN_SCORE,(ds4_asahi_args){.p={scores,q,raw,comp,mask},.n={3,2,2,3}},64*5);
    run(a,AG_ATTN_SOFTMAX,(ds4_asahi_args){.p={scores,sinks,den},.n={5}},64);
    run(a,AG_ATTN_VALUE,(ds4_asahi_args){.p={out,scores,raw,comp,den},.n={3,2,2,3}},32768);
    max=0;
    for(int h=0;h<64;h++) {
        double weight[4],total=exp(F(sinks)[h]);
        for(int r=0;r<4;r++){float *kv=r<3?F(raw)+((2+r)%3)*512:F(comp)+512;double dot=0;for(int j=0;j<512;j++)dot+=(double)F(q)[h*512+j]*kv[j];weight[r]=exp(dot/sqrt(512));total+=weight[r];}
        for(int j=0;j<512;j++){double ref=0;for(int r=0;r<4;r++){float *kv=r<3?F(raw)+((2+r)%3)*512:F(comp)+512;ref+=weight[r]*kv[j];}double d=fabs(F(out)[h*512+j]-ref/total);if(d>max)max=d;}
    }
    printf("Attention ring/mask/sink max abs %.9g\n",max);assert(max<2e-6);
    /* RoPE has to remain usable beyond the tiny smoke-test context. */
    for(unsigned pos=1;pos<=65536;pos*=16) {
        for(int i=0;i<512;i++)p[i]=sinf(i*.1f);
        float before[512];memcpy(before,p,sizeof(before));float step=powf(10000,-1.0f/32);
        run(a,AG_ROPE,(ds4_asahi_args){.p={v},.n={1,512,pos,0},.f={step,1}},1);
        float theta=pos;max=0;
        for(int j=0;j<32;j++){float c=cosf(theta),sn=sinf(theta),x=before[448+j*2],y=before[449+j*2];double d=fmax(fabs(p[448+j*2]-(x*c-y*sn)),fabs(p[449+j*2]-(x*sn+y*c)));if(d>max)max=d;theta*=step;}
        printf("RoPE pos=%u max abs %.9g\n",pos,max);assert(max<2e-5);
    }
    for(int i=0;i<128;i++)p[i]=1;
    run(a,AG_INDEX_QAT,(ds4_asahi_args){.p={v},.n={1}},1);
    assert(p[0]==12);for(int i=1;i<128;i++)assert(p[i]==0);
    /* Biased top-six must use unbiased probabilities for the actual weights. */
    for(int i=0;i<256;i++){p[i]=0;p[512+i]=i*.01f;}
    run(a,AG_ROUTE,(ds4_asahi_args){.p={v+4096,v,v+8192,0,v+2048},.f={1.5f}},1);
    for(int i=0;i<6;i++){assert(((int*)(b.cpu+4096))[i]==255-i);assert(fabsf(F(v+8192)[i]-.25f)<1e-6);}
    for(int i=0;i<256;i++)p[i]=0;
    run(a,AG_ROUTE,(ds4_asahi_args){.p={v+4096,v,v+8192},.f={1.5f}},1);
    for(int i=0;i<6;i++)assert(((int*)(b.cpu+4096))[i]==i);
    int hash_ids[6]={31,7,255,0,18,3},sorted[6]={0,3,7,18,31,255};
    memcpy(b.cpu+12000,hash_ids,sizeof(hash_ids));for(int i=0;i<256;i++)p[i]=0;
    run(a,AG_ROUTE,(ds4_asahi_args){.p={v+4096,v,v+8192,v+12000},.f={1.5f}},1);
    for(int i=0;i<6;i++){assert(((int*)(b.cpu+4096))[i]==sorted[i]);assert(fabsf(F(v+8192)[i]-.25f)<1e-6);}
    /* Deterministic tie order through the parallel sampler sort network. */
    for(int i=0;i<257;i++)p[i]=(i%13)*.25f;
    run(a,AG_SAMPLE_INIT,(ds4_asahi_args){.p={v+8192,v+16384,v},.n={257,512}},512);
    for(unsigned k=2;k<=512;k*=2)for(unsigned j=k/2;j;j/=2)run(a,AG_SAMPLE_SORT,(ds4_asahi_args){.p={v+8192,v+16384},.n={512,j,k}},256);
    float *sv=F(v+8192);int *si=(int*)F(v+16384);
    for(int i=1;i<512;i++)assert(sv[i-1]>sv[i]||(sv[i-1]==sv[i]&&si[i-1]<si[i]));
    for(int i=0;i<257;i++)assert(sv[i]==p[si[i]]);

    /* Exercise the sparse indexer's >512-row path without a long model run. */
    uint64_t iq=v,ik=v+40000,iw=v+600000,isc=v+601000,im=v+610000;
    memset(F(iq),0,64*128*4);memset(F(ik),0,1025*128*4);
    for(int h=0;h<64;h++){F(iq)[h*128]=1;F(iw)[h]=1.0f/64;}
    for(int c=0;c<1025;c++)F(ik)[c*128]=(float)c;
    run(a,AG_INDEX_SCORE,(ds4_asahi_args){.p={isc,iq,ik,iw},.n={1025}},1025);
    run(a,AG_INDEX_SELECT,(ds4_asahi_args){.p={im,isc},.n={1025}},1);
    for(int c=0;c<1025;c++)assert(((unsigned*)F(im))[c]==(unsigned)(c>=513));
    /* Ties, invalid rows and short valid sets against the serial definition. */
    isc=v+700000;im=v+720000; /* room for 3600 scores and mask words */
    for(unsigned trial=0;trial<6;trial++) {
        unsigned n=trial<3?600+trial*1500:513+trial;uint32_t seed=trial*2654435761u+1;
        for(unsigned c=0;c<n;c++){seed=seed*1664525u+1013904223u;float val=(float)((seed>>16)%(trial%2?7:5000))*.5f;
            if(trial>=4&&c%2)val=-2e30f;if(trial==5&&c==3)val=NAN;F(isc)[c]=val;}
        run(a,AG_INDEX_SELECT,(ds4_asahi_args){.p={im,isc},.n={n}},1);
        unsigned char *ref=calloc(n,1);
        for(unsigned k=0;k<512;k++){unsigned best=~0u;float sc=-1e30f;
            for(unsigned c=0;c<n;c++)if(!ref[c]&&F(isc)[c]>sc){best=c;sc=F(isc)[c];}
            ref[best==~0u?0:best]=1;}
        for(unsigned c=0;c<n;c++)if(((unsigned*)F(im))[c]!=ref[c]){fprintf(stderr,"select trial=%u n=%u c=%u gpu=%u ref=%u score=%g\n",trial,n,c,((unsigned*)F(im))[c],ref[c],F(isc)[c]);assert(0);}
        free(ref);
    }
    /* Ratio-4 compressor pools the prior and current halves independently. */
    uint64_t ck=v,cs=v+40000,co=v+80000;
    for(int r=0;r<8;r++)for(int j=0;j<256;j++){F(ck)[r*256+j]=(float)r;F(cs)[r*256+j]=0;}
    run(a,AG_COMP_POOL,(ds4_asahi_args){.p={co,ck,cs},.n={128,4}},128);
    for(int j=0;j<128;j++)assert(F(co)[j]==3.5f);
    run(a,AG_COMP_ROLL,(ds4_asahi_args){.p={ck,cs},.n={4*256}},4*256);
    for(int r=0;r<4;r++)for(int j=0;j<256;j++)assert(F(ck)[r*256+j]==(float)(r+4));
    for(unsigned dim=128;dim<=512;dim*=4)for(unsigned kind=0;kind<3;kind++)for(unsigned pos=1;pos<=65536;pos*=16)for(unsigned yarn=0;yarn<2;yarn++) {
        for(unsigned j=0;j<3*dim;j++)p[j]=sinf(j*.031f)*.7f;
        for(unsigned j=0;j<dim;j++) {
            float w=.7f+cosf(j*.019f)*.2f;
            if(kind==1)((_Float16*)(b.cpu+32768))[j]=w;else F(v+32768)[j]=w;
        }
        uint64_t weight=kind?v+32768:0;float step=powf(10000,-1.0f/32),fs=yarn?.03125f:1;
        run(a,AG_RMS,(ds4_asahi_args){.p={v+8192,v,weight},.n={dim,3,kind==1},.f={1e-6f}},3);
        run(a,AG_ROPE,(ds4_asahi_args){.p={v+8192},.n={3,dim,pos,0},.f={step,fs,4,16}},3);
        run(a,AG_RMS_ROPE,(ds4_asahi_args){.p={v+16384,v,weight},.n={dim,3,pos,kind==1},.f={1e-6f,step,fs,4,16}},3);
        for(unsigned j=0;j<3*dim;j++) {
            float error=fabsf(F(v+8192)[j]-F(v+16384)[j]);
            if(error>5e-6f){fprintf(stderr,"RMS/RoPE dim=%u pos=%u yarn=%u j=%u error=%g\n",dim,pos,yarn,j,error);abort();}
        }
    }
    for(unsigned j=0;j<6*4096;j++)p[j]=sinf(j*.027f);
    for(unsigned j=0;j<16384;j++)F(v+100000)[j]=cosf(j*.009f);
    for(unsigned j=0;j<24;j++)F(v+166000)[j]=j*.031f;
    for(unsigned j=0;j<4096;j++)F(v+170000)[j]=sinf(j*.013f);
    run(a,AG_FILL,(ds4_asahi_args){.p={v+190000},.n={4096}},4096);
    for(unsigned e=0;e<6;e++)run(a,AG_ADD,(ds4_asahi_args){.p={v+190000,v+e*4096*4},.n={4096}},4096);
    run(a,AG_ADD,(ds4_asahi_args){.p={v+190000,v+170000},.n={4096}},4096);
    run(a,AG_HC_POST,(ds4_asahi_args){.p={v+220000,v+190000,v+100000,v+166000}},16384);
    run(a,AG_MOE_HC_POST,(ds4_asahi_args){.p={v+300000,v,v+100000,v+166000,v+170000,v+370000}},16384);
    for(unsigned j=0;j<16384;j++)assert(F(v+220000)[j]==F(v+300000)[j]);
    for(unsigned j=0;j<4096;j++)assert(F(v+190000)[j]==F(v+370000)[j]);
#undef F
    ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);puts("PASS native graph operators, attention, RoPE, router, QAT and sampling sort");return 0;
}

/* Native SIMD matrix arithmetic: independent FP64 dot of half-rounded
 * operands, including Q8 dequantization to half and partial 64x32 tiles. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static unsigned rng=17;
static float random_value(void){rng=rng*1664525u+1013904223u;return ((int)(rng>>16)-32768)/32768.f;}
int main(void) {
 char err[256];int fd=open("/dev/zero",O_RDONLY);assert(fd>=0);
 ds4_asahi *a=ds4_asahi_open(fd,1<<20,16ull<<20,err,sizeof(err));assert(a);
 ds4_asahi_buffer b={0};assert(ds4_asahi_buffer_alloc(a,&b,48ull<<20));
 const unsigned widths[]={32,256,4096,32768},heights[]={1,7,63,64,65,129},batches[]={1,9,31,32,33,64};
 for(unsigned type=0;type<4;type++)for(unsigned ci=0;ci<4;ci++) {
  unsigned cols=widths[ci],xs=cols+32,ys=160,rb=type==2?cols/32*34:cols*(type==1||type==3?2:4);
  float *x=(float*)b.cpu,*out=(float*)(b.cpu+(12<<20));unsigned char *w=b.cpu+(16<<20);
  float *scales=(float*)(b.cpu+(36<<20));for(unsigned t=0;t<64;t++)scales[t*xs]=.5f+t/64.f;
  for(unsigned j=0;j<64*xs;j++)x[j]=random_value()*.7f;
  for(unsigned r=0;r<129;r++)for(unsigned j=0;j<cols;j++) {
   float v=random_value()*.03f;
   if(type==2){unsigned char *p=w+(size_t)r*rb+(j/32)*34;_Float16 d=.0002f*(1+(r+j/32)%8);memcpy(p,&d,2);p[2+j%32]=(int8_t)(v*3000);}
   else if(type==1||type==3)((_Float16*)w)[(size_t)r*cols+j]=v;
   else ((float*)w)[(size_t)r*cols+j]=v;
  }
  for(unsigned shape=0;shape<6;shape++) {
   unsigned rows=heights[shape],tokens=batches[shape];
   for(unsigned j=0;j<64*ys;j++)out[j]=-999;
   ds4_asahi_args args={.p={b.va+(12<<20),b.va+(16<<20),b.va,type==3?b.va+(36<<20):0},.n={cols,rows,tokens,xs,ys}};
   if(!ds4_asahi_dispatch(a,type==3?AG_MMA_F16_SCALED:type==2?AG_MMA_Q8:type==1?AG_MMA_F16:AG_MMA_F32,&args,rows)){fprintf(stderr,"%s\n",ds4_asahi_error(a));return 1;}
   double err2=0,norm=0,max=0;
   for(unsigned t=0;t<tokens;t++)for(unsigned r=0;r<rows;r++) {
    double ref=0;
    for(unsigned j=0;j<cols;j++) {
     float v;
     if(type==2){unsigned char *p=w+(size_t)r*rb+(j/32)*34;_Float16 d;memcpy(&d,p,2);v=(float)(_Float16)((float)d*(float)(int8_t)p[2+j%32]);}
     else v=type==1||type==3?(float)((_Float16*)w)[(size_t)r*cols+j]:(float)(_Float16)((float*)w)[(size_t)r*cols+j];
     float xv=x[(size_t)t*xs+j];if(type==3)xv*=scales[t*xs];
     ref+=(double)v*(float)(_Float16)xv;
    }
    float got=out[t*ys+r];assert(isfinite(got));double d=got-ref;err2+=d*d;norm+=ref*ref;max=fmax(max,fabs(d));
   }
   for(unsigned t=0;t<64;t++)for(unsigned r=t<tokens?rows:0;r<ys;r++)assert(out[t*ys+r]==-999);
   double rel=sqrt(err2/fmax(norm,1e-30));
   printf("MMA type=%u K=%u rows=%u tokens=%u relative_L2=%g max_abs=%g\n",type,cols,rows,tokens,rel,max);fflush(stdout);
   assert(rel<1e-5&&max<5e-4);
  }
 }
 ds4_asahi_buffer_free(a,&b);ds4_asahi_close(a);close(fd);
 puts("PASS native 64x32 SIMD matrices, half operand FP64 oracle and tails");
}

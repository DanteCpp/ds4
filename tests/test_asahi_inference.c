/* Live V4 Flash parity: CPU batch prefill vs native Asahi token prefill,
 * followed by teacher-forced decode over the same KV/compressor frontiers. */
#include "ds4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if(argc!=2){fprintf(stderr,"usage: %s V4-Flash-IQ2XXS-Q2K.gguf\n",argv[0]);return 2;}
    enum {STEPS=4};
    float *ref=NULL,*got=NULL;int tokens[STEPS],vocab=0,failed=0;
    for(int native=0;native<2;native++) {
        ds4_engine_options opt={.model_path=argv[1],
            .backend=native?DS4_BACKEND_ASAHI:DS4_BACKEND_CPU,
            .n_threads=8,.context_size=128,
            .ssd_streaming=native,.ssd_streaming_cache_bytes=native?8ull<<30:0};
        ds4_engine *e=NULL;ds4_session *s=NULL;ds4_tokens prompt={0};char err[256]={0};
        if(ds4_engine_open(&e,&opt)||ds4_session_create(&s,e,128))return 1;
        vocab=ds4_engine_vocab_size(e);
        if(!native) {ref=malloc((size_t)vocab*STEPS*sizeof(float));got=malloc((size_t)vocab*sizeof(float));}
        if(!ref||!got)return 1;
        ds4_tokenize_text(e,"The capital of France is",&prompt);
        if(ds4_session_sync(s,&prompt,err,sizeof(err))){fprintf(stderr,"sync: %s\n",err);return 1;}
        for(int step=0;step<STEPS;step++) {
            float *r=ref+(size_t)step*vocab;
            if(ds4_session_copy_logits(s,native?got:r,vocab)!=vocab)return 1;
            if(!native)tokens[step]=ds4_session_argmax(s);
            else {
                double sq=0,norm=0,maxerr=0;
                for(int j=0;j<vocab;j++) {
                    if(!isfinite(got[j])||!isfinite(r[j]))return 1;
                    double d=got[j]-r[j];sq+=d*d;norm+=(double)r[j]*r[j];
                    if(fabs(d)>maxerr)maxerr=fabs(d);
                }
                int top=ds4_session_argmax(s);double rel=sqrt(sq/norm);
                double zr=0,zg=0,kl=0;
                for(int j=0;j<vocab;j++){zr+=exp(r[j]-r[tokens[step]]);zg+=exp(got[j]-got[top]);}
                for(int j=0;j<vocab;j++) {
                    double lr=r[j]-r[tokens[step]]-log(zr),lg=got[j]-got[top]-log(zg);
                    kl+=exp(lr)*(lr-lg);
                }
                printf("step %d: relative L2 %.9g max abs %.9g KL %.9g top1 CPU=%d Asahi=%d\n",step,rel,maxerr,kl,tokens[step],top);
                fflush(stdout);
                if(rel>1e-5||maxerr>1e-4||top!=tokens[step])failed=1;
            }
            if(step+1<STEPS && ds4_session_eval(s,tokens[step],err,sizeof(err))) {
                fprintf(stderr,"eval: %s\n",err);return 1;
            }
        }
        ds4_tokens_free(&prompt);ds4_session_free(s);ds4_engine_close(e);
    }
    free(ref);free(got);
    puts(failed?"FAIL full-model Asahi strict logit parity":"PASS full-model Asahi prefill/decode logits against CPU");return failed;
}

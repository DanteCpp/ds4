/* Same-model chunk-partition invariance at compressor and ring boundaries,
 * plus teacher-forced decode. DS4_TEST_SERIAL_PREFILL selects the stricter
 * diagnostic against vector decode arithmetic (different reduction order). */
#include "../ds4.c"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static bool compare(ds4_session *batch,ds4_session *serial,int vocab,int pos,const char *phase) {
    float *x=malloc(vocab*4),*y=malloc(vocab*4);assert(x&&y);
    assert(ds4_session_copy_logits(batch,x,vocab)==vocab);assert(ds4_session_copy_logits(serial,y,vocab)==vocab);
    double err=0,norm=0,max=0;
    for(int i=0;i<vocab;i++){assert(isfinite(x[i])&&isfinite(y[i]));double d=x[i]-y[i];err+=d*d;norm+=(double)y[i]*y[i];max=fmax(max,fabs(d));}
    double rel=sqrt(err/norm);int bx=ds4_session_argmax(batch),by=ds4_session_argmax(serial);
    printf("%s pos=%d relative_L2=%g max_abs=%g top1=%d/%d\n",phase,pos,rel,max,bx,by);fflush(stdout);
    if(getenv("DS4_ASAHI_COMPARE_STATE")) {
        ds4_asahi_graph *a=batch->asahi,*b=serial->asahi;
        for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
            uint64_t va[]={a->layer[il].raw,a->layer[il].kv,a->layer[il].score},vb[]={b->layer[il].raw,b->layer[il].kv,b->layer[il].score};
            unsigned r=a->layer[il].ratio,n[]={128*512,r*(r==4?4:1)*512,r*(r==4?4:1)*512};
            for(unsigned k=0;k<3;k++)if(n[k]) {
                float *av=ag_host(a,va[k]),*bv=ag_host(b,vb[k]);double mx=0;unsigned different=0;
                for(unsigned j=0;j<n[k];j++){mx=fmax(mx,fabs((double)av[j]-bv[j]));different+=av[j]!=bv[j];}
                if(different)fprintf(stderr,"state layer=%u part=%u different=%u max=%g\n",il,k,different,mx);
            }
        }
    }
    bool ok=getenv("DS4_TEST_SERIAL_PREFILL")?(rel<2e-5&&max<2e-3&&bx==by):(!memcmp(x,y,vocab*4)&&bx==by);
    free(x);free(y);return ok;
}
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    bool matrix=getenv("DS4_TEST_MMA_PREFILL")!=NULL;
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_ASAHI,
        .n_threads=8,.context_size=256,.prefill_chunk=matrix?32:8,.ssd_streaming=true,.ssd_streaming_cache_bytes=16ull<<30};
    ds4_engine *e=NULL;ds4_session *batch=NULL,*serial=NULL;char err[256]={0};
    assert(!ds4_engine_open(&e,&opt));assert(!ds4_session_create(&batch,e,256));assert(!ds4_session_create(&serial,e,256));
    char text[8192]={0};for(unsigned i=0;i<64;i++)strcat(text,"The capital of France is Paris. Two plus two equals four.\n");
    ds4_tokens prompt={0};ds4_tokenize_text(e,text,&prompt);assert(prompt.len>138);
    bool ok=false;int small_frontiers[]={1,7,8,9,17,129,137},matrix_frontiers[]={32,64,128,160};
    int *frontiers=matrix?matrix_frontiers:small_frontiers;
    unsigned nfrontiers=matrix?sizeof(matrix_frontiers)/sizeof(int):sizeof(small_frontiers)/sizeof(int);
    int vocab=ds4_engine_vocab_size(e);
    for(unsigned i=0;i<nfrontiers;i++) {
        prompt.len=frontiers[i];
        unsetenv("DS4_ASAHI_SERIAL_PREFILL");assert(!ds4_session_sync(batch,&prompt,err,sizeof(err)));
        if(getenv("DS4_TEST_SERIAL_PREFILL")) {
            setenv("DS4_ASAHI_SERIAL_PREFILL","1",1);assert(!ds4_session_sync(serial,&prompt,err,sizeof(err)));unsetenv("DS4_ASAHI_SERIAL_PREFILL");
        } else {
            for(int at=serial->checkpoint.len;at<prompt.len;) {
                unsigned cap=matrix?16:3,n=prompt.len-at;
                /* Metal intentionally uses rsqrt for a single-row HC pre
                 * and 1/sqrt for batches. Keep arithmetic modes identical. */
                if(!matrix&&n==cap+1)cap--;
                if(n>cap)n=cap;
                assert(ag_prefill(serial->asahi,prompt.v+at,n,serial->logits));
                for(unsigned t=0;t<n;t++)token_vec_push(&serial->checkpoint,prompt.v[at+t]);
                at+=n;
            }
            serial->checkpoint_valid=true;
        }
        if(!compare(batch,serial,vocab,prompt.len,"prefill"))goto done;
        int token=prompt.v[prompt.len];assert(!ds4_session_eval(batch,token,err,sizeof(err)));assert(!ds4_session_eval(serial,token,err,sizeof(err)));
        if(!compare(batch,serial,vocab,prompt.len+1,"decode"))goto done;
    }
    ok=true;
done:
    ds4_session_free(batch);ds4_session_free(serial);ds4_tokens_free(&prompt);ds4_engine_close(e);
    puts(ok?"PASS prefill comparison at chunk/compressor/ring boundaries and decode continuation":"FAIL prefill numerical comparison");return ok?0:1;
}

/* Live native graph replay, disk KV checkpoints, prefix reuse and sampling. */
#include "ds4.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_ASAHI,
        .n_threads=8,.context_size=128,.ssd_streaming=true,.ssd_streaming_cache_bytes=16ull<<30};
    ds4_engine *e=NULL;ds4_session *s=NULL;ds4_tokens prompt={0};char err[256]={0};
    assert(!ds4_engine_open(&e,&opt));assert(!ds4_session_create(&s,e,128));
    ds4_tokenize_text(e,"The capital of France is",&prompt);
    assert(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    int vocab=ds4_engine_vocab_size(e);float *before=malloc(vocab*4),*after=malloc(vocab*4),*restored=malloc(vocab*4);assert(before&&after&&restored);
    assert(ds4_session_copy_logits(s,before,vocab)==vocab);
    for(int i=0;i<vocab;i++)assert(isfinite(before[i]));
    int token=ds4_session_argmax(s);assert(token>=0);
    assert(!ds4_session_sync(s,&prompt,err,sizeof(err))); /* Reuse the live prefix. */
    assert(ds4_session_copy_logits(s,restored,vocab)==vocab);assert(!memcmp(before,restored,vocab*4));
    uint64_t seed1=12345,seed2=12345;
    int sampled1=ds4_session_sample(s,.7f,40,.95f,.05f,&seed1);
    int sampled2=ds4_session_sample(s,.7f,40,.95f,.05f,&seed2);
    assert(sampled1>=0&&sampled1==sampled2&&seed1==seed2);
    assert(ds4_session_argmax_excluding(s,token)!=token);
    char path[]="asahi/session-checkpoint-XXXXXX";int fd=mkstemp(path);assert(fd>=0);unlink(path);
    FILE *fp=fdopen(fd,"w+b");assert(fp);uint64_t bytes=ds4_session_payload_bytes(s);assert(bytes>0);
    assert(!ds4_session_save_payload(s,fp,err,sizeof(err)));assert((uint64_t)ftello(fp)==bytes);
    assert(!ds4_session_eval(s,token,err,sizeof(err)));assert(ds4_session_copy_logits(s,after,vocab)==vocab);
    uint32_t version;
    assert(!fseeko(fp,4,SEEK_SET));assert(fread(&version,4,1,fp)==1);
    const char *mode=getenv("DS4_ASAHI_MOE_LUT");
    uint32_t expected=0xa5000004u;
    if(mode&&(!strcmp(mode,"iq2")||!strcmp(mode,"both")))expected|=0x100;
    if(mode&&(!strcmp(mode,"q2")||!strcmp(mode,"both")))expected|=0x200;
    assert(version==expected);
    /* A session using different lookup kernels has a distinct KV contract. */
    for(uint32_t mask=0x100;mask<=0x300;mask+=0x100) {
        uint32_t other=version^mask;
        assert(!fseeko(fp,4,SEEK_SET));assert(fwrite(&other,4,1,fp)==1);
        rewind(fp);assert(ds4_session_load_payload(s,fp,bytes,err,sizeof(err))!=0);
    }
    /* Reject all prior Asahi arithmetic contracts, including old prefill. */
    for(uint32_t old=0xa5000001u;old<=0xa5000003u;old++) {
        assert(!fseeko(fp,4,SEEK_SET));assert(fwrite(&old,4,1,fp)==1);
        rewind(fp);assert(ds4_session_load_payload(s,fp,bytes,err,sizeof(err))!=0);
    }
    assert(!fseeko(fp,4,SEEK_SET));assert(fwrite(&version,4,1,fp)==1);
    err[0]=0;
    rewind(fp);assert(!ds4_session_load_payload(s,fp,bytes,err,sizeof(err)));
    assert(ds4_session_argmax(s)==token);assert(ds4_session_copy_logits(s,restored,vocab)==vocab);assert(!memcmp(before,restored,vocab*4));
    assert(!ds4_session_eval(s,token,err,sizeof(err)));assert(ds4_session_copy_logits(s,restored,vocab)==vocab);assert(!memcmp(after,restored,vocab*4));
    /* Benchmark warm-up must retain weights without reusing old KV/logits. */
    ds4_session_invalidate(s);
    assert(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    assert(ds4_session_pos(s)==prompt.len);
    assert(ds4_session_copy_logits(s,restored,vocab)==vocab);assert(!memcmp(before,restored,vocab*4));
    assert(!ds4_session_eval(s,token,err,sizeof(err)));
    assert(ds4_session_copy_logits(s,restored,vocab)==vocab);assert(!memcmp(after,restored,vocab*4));
    fclose(fp);ds4_session_free(s);ds4_tokens_free(&prompt);ds4_engine_close(e);free(before);free(after);free(restored);
    puts("PASS native GPU session: exact checkpoint replay, prefix reuse, sampling, greedy exclusion, invalidation replay");return 0;
}

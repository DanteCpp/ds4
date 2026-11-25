/* Fixed-checkpoint optimization regression, not a CPU/Metal quality claim.
 * Hashes cover every FP32 logit at all 12 prompt frontiers of the original
 * native implementation on G13C, before cooperative/fused/batched execution.
 * Keep the separate CPU-parity test: the original native graph has known
 * numerical drift against that reference. */
#include "ds4.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int main(int argc,char **argv) {
    struct stat st;
    if(argc!=2||stat(argv[1],&st)||st.st_size!=86720111488ll) {
        fprintf(stderr,"requires DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf\n");return 2;
    }
    const uint64_t expected[]={
        0x89273fbf7bfcdae7ULL,0x3362b085cea9c663ULL,0xefa364d75bcfa54eULL,
        0xeb34369c91f91cbfULL,0xdfb118fe7de7f6f7ULL,0x2f4dd497207347f7ULL,
        0x9b9d5a510c266145ULL,0x5c872a22c6e4553dULL,0xaf6b9e63fe664b42ULL,
        0xf8964033d3f754d6ULL,0x93a3a889a7a5bda0ULL,0x652bde1465dda062ULL};
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_ASAHI,
        .n_threads=8,.context_size=128,.ssd_streaming=true,.ssd_streaming_cache_bytes=16ull<<30};
    ds4_engine *e=NULL;ds4_session *s=NULL;ds4_tokens prompt={0};char err[256]={0};int rc=1;
    float *logits=NULL;
    if(ds4_engine_open(&e,&opt)||ds4_session_create(&s,e,128))goto done;
    ds4_tokenize_text(e,"The capital of France is Paris. Answer with one sentence.\n",&prompt);
    int vocab=ds4_engine_vocab_size(e);if(prompt.len!=12||vocab!=129280)goto done;
    logits=malloc((size_t)vocab*sizeof(float));if(!logits)goto done;
    for(int n=1;n<=12;n++) {
        ds4_tokens prefix=prompt;prefix.len=n;
        if(ds4_session_sync(s,&prefix,err,sizeof(err))||ds4_session_copy_logits(s,logits,vocab)!=vocab)goto done;
        uint64_t hash=14695981039346656037ULL;
        for(int i=0;i<vocab;i++) {
            if(!isfinite(logits[i]))goto done;
            uint32_t bits;memcpy(&bits,logits+i,4);
            for(unsigned j=0;j<4;j++){hash^=(bits>>(8*j))&255;hash*=1099511628211ULL;}
        }
        if(hash!=expected[n-1]){
            fprintf(stderr,"frontier %d logits changed: expected %016" PRIx64 " got %016" PRIx64 "\n",n,expected[n-1],hash);goto done;
        }
    }
    puts("PASS 12 native frontiers: 1,551,360 logits bit-exact to the pre-optimization reference");rc=0;
done:
    if(rc&&err[0])fprintf(stderr,"%s\n",err);
    free(logits);ds4_tokens_free(&prompt);ds4_session_free(s);ds4_engine_close(e);return rc;
}

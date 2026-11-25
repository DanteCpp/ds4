/* Native Flash graph scheduler. Only tensor addresses, SSD expert IDs, and
 * token boundaries cross the host; activations and all KV arithmetic stay in
 * GEM buffers. This file is private to ds4.c so tensor layout stays private. */
static uint32_t ds4_model_normal_layer_count(void);

typedef struct {
    uint64_t raw, comp, index, kv, score, ikv, iscore;
    uint32_t ratio, cap;
    float rope[4];
} asahi_layer_state;
typedef struct {
    const ds4_model *model;
    const ds4_weights *weights;
    ds4_asahi *a;
    ds4_asahi_buffer mem, constants;
    uint64_t used, constant_used, state_begin;
    uint32_t ctx, pos, constant_count;
    struct {const ds4_tensor *tensor;uint64_t va;} constant[1024];
    asahi_layer_state layer[DS4_MAX_LAYER];
    uint64_t hc, after, flat, mix, split, cur, norm, qr, q, kv, heads, group;
    uint64_t out, gate, up, mid, shared, moe, tmp, quant, scale;
    uint64_t ckv, cscore, pooled, iq, iw, iscore, mask, scores, denom;
    uint64_t logits, ids, router, route_weight, result;
    uint64_t sort_values, sort_ids, probabilities, rng;
} ds4_asahi_graph;

static float *ag_host(ds4_asahi_graph *g,uint64_t va) {
    if(va>=g->mem.va&&va<g->mem.va+g->mem.bytes)return (float*)(g->mem.cpu+va-g->mem.va);
    if(va>=g->constants.va&&va<g->constants.va+g->constants.bytes)return (float*)(g->constants.cpu+va-g->constants.va);
    return NULL;
}
static void ag_check(const char *name,const float *ref,const float *got,unsigned n) {
    double sq=0,norm=0,mx=0;unsigned worst=0;
    for(unsigned i=0;i<n;i++){double d=got[i]-ref[i];sq+=d*d;norm+=(double)ref[i]*ref[i];if(fabs(d)>mx){mx=fabs(d);worst=i;}}
    double rel=sqrt(sq/fmax(norm,1e-30));
    if(!isfinite(rel)||rel>2e-6)fprintf(stderr,"VERIFY %s n=%u rel=%g max=%g at=%u CPU=%g GPU=%g\n",name,n,rel,mx,worst,ref[worst],got[worst]);
}
static bool ag_run(ds4_asahi_graph *g,enum ds4_asahi_op op,unsigned count,ds4_asahi_args args) {
    bool verify=getenv("DS4_ASAHI_VERIFY_GRAPH")!=NULL;
    float *ref=NULL;unsigned n=0;float *p[12]={0};
    if(verify) {
        for(unsigned i=0;i<12;i++)p[i]=ag_host(g,args.p[i]);
        switch(op) {
        case AG_RMS:n=args.n[0]*args.n[1];break;
        case AG_HC_SPLIT:n=24;break;
        case AG_HC_PRE:case AG_HC_HEAD:n=4096;break;
        case AG_HC_POST:n=16384;break;
        case AG_SWIGLU:n=args.n[0];break;
        case AG_KV_QUANT:n=512;break;
        case AG_INDEX_QAT:n=128*args.n[0];break;
        case AG_COMP_POOL:n=args.n[0];break;
        default:break;
        }
        if(n)ref=xmalloc(n*4);
        switch(op) {
        case AG_RMS:
            for(unsigned r=0;r<args.n[1];r++) {
                unsigned d=args.n[0];rms_norm_no_weight(ref+r*d,p[1]+r*d,d,args.f[0]);
                if(p[2])for(unsigned j=0;j<d;j++)ref[r*d+j]*=args.n[2]==1?f16_to_f32(((uint16_t*)p[2])[j]):p[2][j];
            }break;
        case AG_HC_SPLIT:hc_split_sinkhorn_one(ref,p[1],p[2],p[3],4,20,1e-6f);break;
        case AG_HC_PRE:hc_weighted_sum_one(ref,p[1],p[2],4096,4);break;
        case AG_HC_POST:hc_post_one(ref,p[1],p[2],p[3]+4,p[3]+8,4096,4);break;
        case AG_HC_HEAD:{float wt[4];for(unsigned i=0;i<4;i++)wt[i]=sigmoid_stable(p[2][i]*p[3][0]+p[4][i])+args.f[0];hc_weighted_sum_one(ref,p[1],wt,4096,4);}break;
        case AG_SWIGLU:for(unsigned i=0;i<n;i++){float gate=p[1][i],up=p[2][i],c=args.f[0];if(c>1e-6){gate=fminf(gate,c);up=fmaxf(-c,fminf(c,up));}ref[i]=silu(gate)*up*(p[3]?p[3][args.n[1]]:1);}break;
        case AG_KV_QUANT:memcpy(ref,p[0],n*4);dsv4_fp8_kv_quantize_row_inplace_cpu(ref,512,64);break;
        case AG_INDEX_QAT:memcpy(ref,p[0],n*4);for(unsigned i=0;i<args.n[0];i++)dsv4_indexer_qat_row_inplace_cpu(ref+i*128,128);break;
        case AG_COMP_POOL:compressor_pool_decode_state(ref,p[1],p[2],args.n[0],args.n[1]);break;
        default:break;
        }
    }
    bool ok=ds4_asahi_dispatch(g->a,op,&args,count);
    if(ref&&ok){char name[32];snprintf(name,sizeof(name),"op%d",op);ag_check(name,ref,p[0],n);}free(ref);return ok;
}
#define AG_RUN(op,count,...) ag_run(g,op,count,(ds4_asahi_args){__VA_ARGS__})
#define AG_TRY(call) do {if(!(call))return false;}while(0)
static uint64_t ag_alloc(ds4_asahi_graph *g,uint64_t floats) {
    uint64_t off=g->used;g->used+=(floats*4+127)&~127ull;return off;
}
static bool ag_fill(ds4_asahi_graph *g,uint64_t dst,unsigned n,float value) {
    return AG_RUN(AG_FILL,n,.p={dst},.n={n},.f={value});
}
static uint64_t ag_const(ds4_asahi_graph *g,const ds4_tensor *t) {
    if(!t)return 0;
    for(unsigned i=0;i<g->constant_count;i++)if(g->constant[i].tensor==t)return g->constant[i].va;
    uint64_t n=t->dim[0];for(unsigned d=1;d<t->ndim;d++)n*=t->dim[d];
    uint64_t bytes=n*(t->type==1?2:4),off=g->constant_used;
    if(g->constant_count>=1024||off+bytes>g->constants.bytes)ds4_die("Asahi constant arena capacity");
    /* Immutable small model coefficients, not inference intermediates. */
    memcpy(g->constants.cpu+off,tensor_data(g->model,t),bytes);
    uint64_t va=g->constants.va+off;
    g->constant[g->constant_count].tensor=t;g->constant[g->constant_count++].va=va;
    g->constant_used=(off+bytes+127)&~127ull;return va;
}
static bool ag_rms(ds4_asahi_graph *g,uint64_t out,uint64_t in,unsigned n,unsigned rows,const ds4_tensor *w) {
    return AG_RUN(AG_RMS,rows,.p={out,in,ag_const(g,w)},.n={n,rows,w?w->type:0},.f={DS4_RMS_EPS});
}
static bool ag_quant(ds4_asahi_graph *g,uint64_t in,unsigned n,unsigned block) {
    bool ok=AG_RUN(AG_QUANT,n/block,.p={g->quant,in,g->scale},.n={block,n/block});
    if(ok&&getenv("DS4_ASAHI_VERIFY_GRAPH")) {
        float q[32768],sc[1024];
        if(block==32){int8_t qs[32768];quantize_q8_0_activation(ag_host(g,in),qs,sc,n);for(unsigned i=0;i<n;i++)q[i]=qs[i];}
        else {block_q8_K qs[128];ds4_quantize_row_q8_K(ag_host(g,in),qs,n);for(unsigned i=0;i<n;i++)q[i]=qs[i/256].qs[i%256];for(unsigned i=0;i<n/256;i++)sc[i]=qs[i].d;}
        ag_check("quant",q,ag_host(g,g->quant),n);ag_check("quant_scale",sc,ag_host(g,g->scale),n/block);
    }
    return ok;
}
static uint64_t ag_row_bytes(const ds4_tensor *t) {
    return t->type==8?t->dim[0]/32*34:t->type==16?t->dim[0]/256*66:
           t->type==10?t->dim[0]/256*84:t->dim[0]*(t->type==1?2:4);
}
static bool ag_mat_slice(ds4_asahi_graph *g,uint64_t out,const ds4_tensor *t,uint64_t in,unsigned slice,unsigned rows) {
    uint64_t bytes=ag_row_bytes(t)*rows,offset=t->abs_offset+slice*bytes;
    if(t->type==0||t->type==1) {
        uint64_t w=ds4_asahi_weight(g->a,offset,bytes);if(!w)return false;
        bool ok=AG_RUN(AG_MAT_SMALL,rows,.p={out,w,in},.n={t->dim[0],rows,t->type});
        if(ok&&getenv("DS4_ASAHI_VERIFY_GRAPH")) {
            float *ref=xmalloc(rows*4);const uint8_t *base=g->model->map+offset;
            for(unsigned r=0;r<rows;r++)ref[r]=t->type==1?dot_f16_row((const uint16_t*)(base+r*ag_row_bytes(t)),ag_host(g,in),t->dim[0]):dot_f32((const float*)(base+r*ag_row_bytes(t)),ag_host(g,in),t->dim[0]);
            ag_check("smallmat",ref,ag_host(g,out),rows);free(ref);
        }
        return ok;
    }
    AG_TRY(ag_quant(g,in,t->dim[0],t->type==8?32:256));
    return ds4_asahi_matvec_device(g->a,t->type,offset,t->dim[0],rows,g->quant,g->scale,out);
}
static bool ag_mat(ds4_asahi_graph *g,uint64_t out,const ds4_tensor *t,uint64_t in) {
    return ag_mat_slice(g,out,t,in,0,t->dim[1]);
}
static bool ag_rope(ds4_asahi_graph *g,uint64_t x,unsigned heads,unsigned dim,unsigned il,unsigned pos,bool inverse) {
    asahi_layer_state *s=&g->layer[il];
    float *ref=NULL;
    if(getenv("DS4_ASAHI_VERIFY_GRAPH")){ref=xmalloc(heads*dim*4);memcpy(ref,ag_host(g,x),heads*dim*4);rope_tail_layer_inplace(ref,heads,dim,64,pos,il,inverse);}
    bool ok=AG_RUN(AG_ROPE,heads,.p={x},.n={heads,dim,pos,inverse},.f={s->rope[0],s->rope[1],s->rope[2],s->rope[3]});
    if(ref&&ok)ag_check("rope",ref,ag_host(g,x),heads*dim);
    free(ref);return ok;
}
static bool ag_hc(ds4_asahi_graph *g,uint64_t residual,const ds4_tensor *fn,const ds4_tensor *scale,const ds4_tensor *base) {
    AG_TRY(ag_rms(g,g->flat,residual,16384,1,NULL));
    AG_TRY(ag_mat(g,g->mix,fn,g->flat));
    AG_TRY(AG_RUN(AG_HC_SPLIT,1,.p={g->split,g->mix,ag_const(g,scale),ag_const(g,base)}));
    return AG_RUN(AG_HC_PRE,4096,.p={g->cur,residual,g->split});
}
static bool ag_compress(ds4_asahi_graph *g,unsigned il,unsigned pos,bool index) {
    const ds4_layer_weights *l=&g->weights->layer[il];asahi_layer_state *s=&g->layer[il];
    unsigned ratio=s->ratio,dim=index?128:512,width=dim*(ratio==4?2:1);
    uint64_t kv=index?s->ikv:s->kv,score=index?s->iscore:s->score;
    const ds4_tensor *wkv=index?l->indexer_compressor_kv:l->attn_compressor_kv;
    const ds4_tensor *wgate=index?l->indexer_compressor_gate:l->attn_compressor_gate;
    const ds4_tensor *ape=index?l->indexer_compressor_ape:l->attn_compressor_ape;
    const ds4_tensor *norm=index?l->indexer_compressor_norm:l->attn_compressor_norm;
    AG_TRY(ag_mat(g,g->ckv,wkv,g->norm));AG_TRY(ag_mat(g,g->cscore,wgate,g->norm));
    AG_TRY(AG_RUN(AG_COMP_UPDATE,width,.p={kv,score,g->ckv,g->cscore,ag_const(g,ape)},
                  .n={width,pos%ratio+(ratio==4?ratio:0),pos%ratio,ape->type}));
    if((pos+1)%ratio)return true;
    AG_TRY(AG_RUN(AG_COMP_POOL,dim,.p={g->pooled,kv,score},.n={dim,ratio}));
    AG_TRY(ag_rms(g,g->pooled,g->pooled,dim,1,norm));
    AG_TRY(ag_rope(g,g->pooled,1,dim,il,pos+1-ratio,false));
    AG_TRY(AG_RUN(index?AG_INDEX_QAT:AG_KV_QUANT,index?1:7,.p={g->pooled},.n={1}));
    uint64_t dest=(index?s->index:s->comp)+(uint64_t)((pos+1)/ratio-1)*dim*4;
    AG_TRY(AG_RUN(AG_KV_STORE,dim,.p={dest,g->pooled},.n={dim}));
    if(ratio==4)AG_TRY(AG_RUN(AG_COMP_ROLL,4*width,.p={kv,score},.n={4*width}));
    return true;
}
static void ag_free(ds4_asahi_graph *g) {
    if(!g)return;
    ds4_asahi_buffer_free(g->a,&g->constants);
    ds4_asahi_buffer_free(g->a,&g->mem);free(g);
}
static bool ag_reset(ds4_asahi_graph *g) {
    for(uint64_t off=g->state_begin;off<g->used;) {
        uint64_t bytes=g->used-off;if(bytes>64ull<<20)bytes=64ull<<20;
        AG_TRY(ag_fill(g,g->mem.va+off,bytes/4,0));off+=bytes;
    }
    for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
        asahi_layer_state *s=&g->layer[il];unsigned r=s->ratio;
        if(r)AG_TRY(ag_fill(g,s->score,r*(r==4?4:1)*512,DS4_NEG_INF));
        if(r==4)AG_TRY(ag_fill(g,s->iscore,16*128,DS4_NEG_INF));
    }
    g->pos=0;return true;
}
static ds4_asahi_graph *ag_create(const ds4_model *m,const ds4_weights *w,unsigned ctx) {
    if(DS4_N_EMBD!=4096||DS4_N_HEAD!=64||DS4_N_HEAD_DIM!=512||DS4_N_ROT!=64||DS4_N_HC!=4||
       DS4_N_VOCAB!=129280||DS4_N_EXPERT!=256||DS4_N_EXPERT_USED!=6||DS4_N_FF_EXP!=2048||
       DS4_N_EXPERT_SHARED!=1||DS4_N_LORA_Q!=1024||DS4_N_HEAD_KV!=1||
       DS4_N_OUT_GROUP!=8||DS4_N_LORA_O!=1024||DS4_N_SWA!=128||
       DS4_N_INDEXER_HEAD!=64||DS4_N_INDEXER_HEAD_DIM!=128||DS4_N_INDEXER_TOP_K!=512||
       DS4_N_HC_SINKHORN_ITER!=20) {
        fprintf(stderr,"ds4: unsupported native Flash graph dimensions\n");return NULL;
    }
    ds4_asahi_graph *g=calloc(1,sizeof(*g));if(!g)return NULL;
    g->model=m;g->weights=w;g->a=m->asahi;g->ctx=ctx;
#define ALLOC(field,n) g->field=ag_alloc(g,n)
    ALLOC(hc,16384);ALLOC(after,16384);ALLOC(flat,16384);ALLOC(mix,24);ALLOC(split,24);
    ALLOC(cur,4096);ALLOC(norm,4096);ALLOC(qr,1024);ALLOC(q,32768);ALLOC(kv,512);
    ALLOC(heads,32768);ALLOC(group,8192);ALLOC(out,4096);ALLOC(gate,DS4_N_FF_EXP*DS4_N_EXPERT_SHARED);
    ALLOC(up,DS4_N_FF_EXP*DS4_N_EXPERT_SHARED);ALLOC(mid,DS4_N_FF_EXP*DS4_N_EXPERT_SHARED);
    ALLOC(shared,4096);ALLOC(moe,4096);ALLOC(tmp,4096);ALLOC(quant,32768);ALLOC(scale,1024);
    ALLOC(ckv,1024);ALLOC(cscore,1024);ALLOC(pooled,512);ALLOC(iq,8192);ALLOC(iw,64);
    ALLOC(iscore,ctx/4+1);ALLOC(mask,ctx/4+1);ALLOC(scores,64ull*(128+ctx/4+1));ALLOC(denom,64);
    ALLOC(logits,DS4_N_VOCAB);ALLOC(ids,6);ALLOC(router,256);ALLOC(route_weight,6);ALLOC(result,1);
    ALLOC(sort_values,131072);ALLOC(sort_ids,131072);ALLOC(probabilities,131072);ALLOC(rng,2);
    g->state_begin=g->used;
    for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
        asahi_layer_state *s=&g->layer[il];s->ratio=ds4_layer_compress_ratio(il);
        unsigned r=s->ratio;s->cap=r?ctx/r+1:0;s->raw=ag_alloc(g,128*512);
        if(r){s->comp=ag_alloc(g,(uint64_t)s->cap*512);s->kv=ag_alloc(g,r*(r==4?4:1)*512);s->score=ag_alloc(g,r*(r==4?4:1)*512);}
        if(r==4){s->index=ag_alloc(g,(uint64_t)s->cap*128);s->ikv=ag_alloc(g,16*128);s->iscore=ag_alloc(g,16*128);}
        s->rope[0]=powf(layer_rope_freq_base(il),-1.0f/32);
        s->rope[1]=layer_rope_freq_scale(il);
        if(r)rope_yarn_corr_dims(64,DS4_ROPE_ORIG_CTX,layer_rope_freq_base(il),DS4_ROPE_YARN_BETA_FAST,DS4_ROPE_YARN_BETA_SLOW,s->rope+2);
    }
#undef ALLOC
    if(!ds4_asahi_buffer_alloc(g->a,&g->mem,g->used)||!ds4_asahi_buffer_alloc(g->a,&g->constants,8<<20)){ag_free(g);return NULL;}
    /* Offsets become GPU addresses after one bounded arena allocation. */
#define RELOC(field) g->field+=g->mem.va
    RELOC(hc);RELOC(after);RELOC(flat);RELOC(mix);RELOC(split);RELOC(cur);RELOC(norm);RELOC(qr);RELOC(q);RELOC(kv);
    RELOC(heads);RELOC(group);RELOC(out);RELOC(gate);RELOC(up);RELOC(mid);RELOC(shared);RELOC(moe);RELOC(tmp);RELOC(quant);RELOC(scale);
    RELOC(ckv);RELOC(cscore);RELOC(pooled);RELOC(iq);RELOC(iw);RELOC(iscore);RELOC(mask);RELOC(scores);RELOC(denom);
    RELOC(logits);RELOC(ids);RELOC(router);RELOC(route_weight);RELOC(result);
    RELOC(sort_values);RELOC(sort_ids);RELOC(probabilities);RELOC(rng);
#undef RELOC
    for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
        asahi_layer_state *s=&g->layer[il];s->raw+=g->mem.va;
        if(s->ratio){s->comp+=g->mem.va;s->kv+=g->mem.va;s->score+=g->mem.va;}
        if(s->ratio==4){s->index+=g->mem.va;s->ikv+=g->mem.va;s->iscore+=g->mem.va;}
    }
    if(!ag_reset(g)){ag_free(g);return NULL;}
    fprintf(stderr,"ds4: Asahi GPU graph: %.2f MiB activations/KV, 8 MiB coefficient arena\n",g->mem.bytes/1048576.0);
    return g;
}
static bool ag_step_locked(ds4_asahi_graph *g,int token,unsigned pos,float *logits) {
    if(pos!=g->pos||pos>=g->ctx||token<0||token>=(int)DS4_N_VOCAB)return false;
    const ds4_weights *w=g->weights;
    uint64_t emb=ds4_asahi_weight(g->a,w->token_embd->abs_offset+(uint64_t)token*4096*2,4096*2);
    if(!emb)return false;
    AG_TRY(AG_RUN(AG_EMBED,16384,.p={g->hc,emb}));
    ds4_cpu_decode_scratch diag_scratch={0};ds4_kv_cache diag_cache={0};float *diag_out=NULL;
    ds4_model diag_model=*g->model;diag_model.asahi=NULL;
    if(getenv("DS4_ASAHI_VERIFY_LAYERS")){cpu_decode_scratch_init(&diag_scratch,g->ctx);kv_cache_init(&diag_cache,g->ctx,0);diag_out=xmalloc(16384*4);}
    for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
        const ds4_layer_weights *l=&w->layer[il];asahi_layer_state *s=&g->layer[il];
        if(diag_out) {
            ds4_layer_cache *c=&diag_cache.layer[il];c->n_raw=pos<128?pos:128;
            for(unsigned r=0;r<c->n_raw;r++)memcpy(c->raw_kv+r*512,ag_host(g,s->raw+((pos-c->n_raw+r)%128)*2048),2048);
            if(s->ratio){unsigned ratio=s->ratio,bytes=ratio*(ratio==4?4:1)*512*4;c->n_comp=pos/ratio;
                memcpy(c->attn_comp_kv,ag_host(g,s->comp),c->n_comp*512*4);
                memcpy(c->attn_state_kv,ag_host(g,s->kv),bytes);memcpy(c->attn_state_score,ag_host(g,s->score),bytes);
                if(ratio==4){c->n_index_comp=pos/ratio;memcpy(c->index_comp_kv,ag_host(g,s->index),c->n_index_comp*128*4);memcpy(c->index_state_kv,ag_host(g,s->ikv),16*128*4);memcpy(c->index_state_score,ag_host(g,s->iscore),16*128*4);}
            }
            layer_forward_raw_swa_one(diag_out,&diag_model,l,c,ag_host(g,g->hc),il,pos,token,NULL,0,0,&diag_scratch);
        }
        AG_TRY(ag_hc(g,g->hc,l->hc_attn_fn,l->hc_attn_scale,l->hc_attn_base));
        AG_TRY(ag_rms(g,g->norm,g->cur,4096,1,l->attn_norm));
        AG_TRY(ag_mat(g,g->qr,l->attn_q_a,g->norm));
        AG_TRY(ag_rms(g,g->qr,g->qr,1024,1,l->attn_q_a_norm));
        AG_TRY(ag_mat(g,g->q,l->attn_q_b,g->qr));
        AG_TRY(ag_rms(g,g->q,g->q,512,64,NULL));
        AG_TRY(ag_mat(g,g->kv,l->attn_kv,g->norm));
        AG_TRY(ag_rms(g,g->kv,g->kv,512,1,l->attn_kv_a_norm));
        AG_TRY(ag_rope(g,g->q,64,512,il,pos,false));
        AG_TRY(ag_rope(g,g->kv,1,512,il,pos,false));
        AG_TRY(AG_RUN(AG_KV_QUANT,7,.p={g->kv}));
        AG_TRY(AG_RUN(AG_KV_STORE,512,.p={s->raw+(pos%128)*512*4,g->kv},.n={512}));
        if(s->ratio)AG_TRY(ag_compress(g,il,pos,false));
        if(s->ratio==4)AG_TRY(ag_compress(g,il,pos,true));
        unsigned nc=s->ratio?(pos+1)/s->ratio:0,nr=pos<128?pos+1:128,start=pos<128?0:(pos+1)%128;
        uint64_t mask=0;
        if(s->ratio==4&&nc>512) {
            AG_TRY(ag_mat(g,g->iq,l->indexer_attn_q_b,g->qr));
            AG_TRY(ag_rope(g,g->iq,64,128,il,pos,false));
            AG_TRY(AG_RUN(AG_INDEX_QAT,64,.p={g->iq},.n={64}));
            AG_TRY(ag_mat(g,g->iw,l->indexer_proj,g->norm));
            AG_TRY(AG_RUN(AG_INDEX_SCORE,nc,.p={g->iscore,g->iq,s->index,g->iw},.n={nc}));
            AG_TRY(AG_RUN(AG_INDEX_SELECT,1,.p={g->mask,g->iscore},.n={nc}));mask=g->mask;
        }
        AG_TRY(AG_RUN(AG_ATTN_SCORE,64*(nr+nc),.p={g->scores,g->q,s->raw,s->comp,mask},.n={nr,nc,start,128}));
        AG_TRY(AG_RUN(AG_ATTN_SOFTMAX,64,.p={g->scores,ag_const(g,l->attn_sinks),g->denom},.n={nr+nc}));
        AG_TRY(AG_RUN(AG_ATTN_VALUE,32768,.p={g->heads,g->scores,s->raw,s->comp,g->denom},.n={nr,nc,start,128}));
        AG_TRY(ag_rope(g,g->heads,64,512,il,pos,true));
        for(unsigned group=0;group<8;group++)AG_TRY(ag_mat_slice(g,g->group+group*1024*4,l->attn_output_a,g->heads+group*4096*4,group,1024));
        AG_TRY(ag_mat(g,g->out,l->attn_output_b,g->group));
        AG_TRY(AG_RUN(AG_HC_POST,16384,.p={g->after,g->out,g->hc,g->split}));
        AG_TRY(ag_hc(g,g->after,l->hc_ffn_fn,l->hc_ffn_scale,l->hc_ffn_base));
        AG_TRY(ag_rms(g,g->norm,g->cur,4096,1,l->ffn_norm));
        AG_TRY(ag_mat(g,g->router,l->ffn_gate_inp,g->norm));
        uint64_t hash=0;
        if(l->ffn_gate_tid2eid){hash=ds4_asahi_weight(g->a,l->ffn_gate_tid2eid->abs_offset+(uint64_t)token*24,24);if(!hash)return false;}
        AG_TRY(AG_RUN(AG_ROUTE,1,.p={g->ids,g->router,g->route_weight,hash,ag_const(g,l->ffn_exp_probs_b)},.f={DS4_EXPERT_WEIGHT_SCALE}));
        int ids[6];memcpy(ids,g->mem.cpu+g->ids-g->mem.va,sizeof(ids));
        /* Only the selected file ranges return to the CPU for SSD scheduling. */
        const ds4_tensor *experts[]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
        for(unsigned e=0;e<6;e++) {
            if(ids[e]<0||ids[e]>=256)return false;
            for(unsigned t=0;t<3;t++){const ds4_tensor *v=experts[t];AG_TRY(ds4_asahi_prefetch(g->a,v->type,v->abs_offset+(uint64_t)ids[e]*ag_row_bytes(v)*v->dim[1],v->dim[0],v->dim[1]));}
        }
        /* Shared computation overlaps outstanding expert reads. */
        AG_TRY(ag_mat(g,g->gate,l->ffn_gate_shexp,g->norm));AG_TRY(ag_mat(g,g->up,l->ffn_up_shexp,g->norm));
        AG_TRY(AG_RUN(AG_SWIGLU,l->ffn_gate_shexp->dim[1],.p={g->mid,g->gate,g->up},.n={l->ffn_gate_shexp->dim[1]},.f={DS4_SWIGLU_CLAMP_EXP}));
        AG_TRY(ag_mat(g,g->shared,l->ffn_down_shexp,g->mid));
        AG_TRY(ag_fill(g,g->moe,4096,0));
        for(unsigned e=0;e<6;e++) {
            AG_TRY(ag_mat_slice(g,g->gate,l->ffn_gate_exps,g->norm,ids[e],DS4_N_FF_EXP));
            AG_TRY(ag_mat_slice(g,g->up,l->ffn_up_exps,g->norm,ids[e],DS4_N_FF_EXP));
            AG_TRY(AG_RUN(AG_SWIGLU,DS4_N_FF_EXP,.p={g->mid,g->gate,g->up,g->route_weight},.n={DS4_N_FF_EXP,e},.f={DS4_SWIGLU_CLAMP_EXP}));
            AG_TRY(ag_mat_slice(g,g->tmp,l->ffn_down_exps,g->mid,ids[e],4096));
            AG_TRY(AG_RUN(AG_ADD,4096,.p={g->moe,g->tmp},.n={4096}));
        }
        AG_TRY(AG_RUN(AG_ADD,4096,.p={g->moe,g->shared},.n={4096}));
        AG_TRY(AG_RUN(AG_HC_POST,16384,.p={g->hc,g->moe,g->after,g->split}));
        if(diag_out){char name[32];snprintf(name,sizeof(name),"pos%u_layer%u",pos,il);ag_check(name,diag_out,ag_host(g,g->hc),16384);
            ag_check("q",diag_scratch.q,ag_host(g,g->q),32768);
            ag_check("kv",diag_scratch.kv,ag_host(g,g->kv),512);
            ag_check("heads",diag_scratch.heads,ag_host(g,g->heads),32768);
            int8_t cpuq[32768],gpuq[32768];float cs[1024],gs[1024];unsigned changed=0;double head_error=0;
            quantize_q8_0_activation(diag_scratch.heads,cpuq,cs,32768);
            quantize_q8_0_activation(ag_host(g,g->heads),gpuq,gs,32768);
            for(unsigned j=0;j<32768;j++){changed+=cpuq[j]!=gpuq[j];head_error=fmax(head_error,fabs(diag_scratch.heads[j]-ag_host(g,g->heads)[j]));}
            if(changed)fprintf(stderr,"VERIFY pos%u layer%u attention max_abs=%g produces %u/32768 changed Q8 bins\n",pos,il,head_error,changed);

            ag_check("after_attn",diag_scratch.after_attn_hc,ag_host(g,g->after),16384);
            ag_check("ffn_norm",diag_scratch.ffn_norm,ag_host(g,g->norm),4096);
            ag_check("ffn_shared",diag_scratch.ffn_shared,ag_host(g,g->shared),4096);
            ag_check("ffn_moe",diag_scratch.ffn_out,ag_host(g,g->moe),4096);
        }
    }
    if(diag_out){free(diag_out);cpu_decode_scratch_free(&diag_scratch);kv_cache_free(&diag_cache);}
    AG_TRY(ag_rms(g,g->flat,g->hc,16384,1,NULL));
    AG_TRY(ag_mat(g,g->mix,w->output_hc_fn,g->flat));
    AG_TRY(AG_RUN(AG_HC_HEAD,4096,.p={g->cur,g->hc,g->mix,ag_const(g,w->output_hc_scale),ag_const(g,w->output_hc_base)},.f={DS4_HC_EPS}));
    AG_TRY(ag_rms(g,g->norm,g->cur,4096,1,w->output_norm));
    AG_TRY(ag_mat(g,g->logits,w->output,g->norm));
    if(logits)memcpy(logits,g->mem.cpu+g->logits-g->mem.va,DS4_N_VOCAB*sizeof(float));
    g->pos++;return true;
}
static bool ag_step(ds4_asahi_graph *g,int token,unsigned pos,float *logits) {
    ds4_asahi_graph_lock(g->a);
    ds4_asahi_profile_begin(g->a);
    bool ok=ag_step_locked(g,token,pos,logits);
    ds4_asahi_profile_end(g->a,pos);
    ds4_asahi_graph_unlock(g->a);return ok;
}
static int ag_argmax_excluding(ds4_asahi_graph *g,int excluded) {
    if(!AG_RUN(AG_ARGMAX,1,.p={g->result,g->logits},.n={DS4_N_VOCAB,excluded+1}))return -1;
    int token;memcpy(&token,g->mem.cpu+g->result-g->mem.va,sizeof(token));return token;
}
static int ag_argmax(ds4_asahi_graph *g) { return ag_argmax_excluding(g,-1); }
static int ag_sample(ds4_asahi_graph *g,float temperature,int top_k,float top_p,float min_p,uint64_t *rng) {
    if(temperature<=0)return ag_argmax(g);
    if(!rng)return -1;
    unsigned n=top_k<=0?DS4_N_VOCAB:(unsigned)(top_k>1024?1024:top_k);
    if(top_p<=0||top_p>1)top_p=1;
    if(min_p<0)min_p=0;
    if(!AG_RUN(AG_SAMPLE_INIT,131072,.p={g->sort_values,g->sort_ids,g->logits},.n={DS4_N_VOCAB,131072}))return -1;
    for(unsigned k=2;k<=131072;k*=2)for(unsigned j=k/2;j;j/=2)
        if(!AG_RUN(AG_SAMPLE_SORT,65536,.p={g->sort_values,g->sort_ids},.n={131072,j,k}))return -1;
    if(!AG_RUN(AG_SAMPLE_PROBS,n,.p={g->probabilities,g->sort_values},.n={n},.f={temperature}))return -1;
    memcpy(g->mem.cpu+g->rng-g->mem.va,rng,8);
    if(!AG_RUN(AG_SAMPLE_PICK,1,.p={g->result,g->probabilities,g->sort_ids,g->rng},.n={n},.f={top_p,min_p}))return -1;
    memcpy(rng,g->mem.cpu+g->rng-g->mem.va,8);
    int token;memcpy(&token,g->mem.cpu+g->result-g->mem.va,4);return token;
}
#undef AG_TRY
#undef AG_RUN

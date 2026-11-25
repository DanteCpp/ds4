/* Native Flash graph scheduler. Only tensor addresses, SSD expert IDs, and
 * token boundaries cross the host; activations and all KV arithmetic stay in
 * GEM buffers. This file is private to ds4.c so tensor layout stays private. */
static uint32_t ds4_model_normal_layer_count(void);

typedef struct {
    uint64_t raw, comp, index, kv, score, ikv, iscore;
    uint32_t ratio, cap;
    float rope[4];
} asahi_layer_state;
typedef struct ds4_asahi_graph {
    struct ds4_asahi_graph *owner;
    const ds4_model *model;
    const ds4_weights *weights;
    ds4_asahi *a;
    ds4_asahi_buffer mem, constants;
    uint64_t used, constant_used, state_begin, activation_stride;
    uint32_t ctx, pos, constant_count, prefill_cap;
    struct {const ds4_tensor *tensor;uint64_t va;} constant[1024];
    asahi_layer_state layer[DS4_MAX_LAYER];
    uint64_t hc, after, flat, mix, split, cur, norm, qr, q, kv, heads, group;
    uint64_t out, mid, shared, moe;
    uint64_t ckv, cscore, ickv, icscore, pooled, iq, iw, iscore, mask, flash, rawstage;
    unsigned flash_batch;  /* prefill tokens per batched attention launch */
    uint64_t logits, ids, router, route_weight, result;
    /* Decode speculation: layer L+1's router applied to layer L's FFN input
     * predicts the next experts so their SSD reads overlap layer L's work. */
#define AG_SPEC_DEPTH 2
    uint64_t spec_ids, spec_router, spec_weight;
    unsigned speculate;  /* lookahead depth in layers; 0 disables */
    int spec_pred[AG_SPEC_DEPTH][DS4_MAX_LAYER][DS4_MAX_EXPERT_USED];
    bool spec_valid[AG_SPEC_DEPTH][DS4_MAX_LAYER];
    uint64_t spec_hits[AG_SPEC_DEPTH], spec_total[AG_SPEC_DEPTH];
    uint64_t sort_values, sort_ids, probabilities, rng;
    bool coverage;
    uint64_t expert_seen[DS4_MAX_LAYER][4], coverage_tokens;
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
    if(g->owner)g=g->owner;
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
static uint64_t ag_row_bytes(const ds4_tensor *t) {
    return t->type==8?t->dim[0]/32*34:t->type==16?t->dim[0]/256*66:
           t->type==10?t->dim[0]/256*84:t->dim[0]*(t->type==1?2:4);
}
static bool ag_mat_slice(ds4_asahi_graph *g,uint64_t out,const ds4_tensor *t,uint64_t in,unsigned slice,unsigned rows) {
    uint64_t bytes=ag_row_bytes(t)*rows,offset=t->abs_offset+slice*bytes;
    if(t->type==0||t->type==1) {
        uint64_t w=ds4_asahi_weight(g->a,offset,bytes);if(!w)return false;
        bool ok=AG_RUN(AG_FP_SMALL,rows,.p={out,w,in},.n={t->dim[0],rows,t->type});
        if(ok&&getenv("DS4_ASAHI_VERIFY_GRAPH")) {
            float *ref=xmalloc(rows*4);const uint8_t *base=g->model->map+offset;
            for(unsigned r=0;r<rows;r++)ref[r]=t->type==1?dot_f16_row((const uint16_t*)(base+r*ag_row_bytes(t)),ag_host(g,in),t->dim[0]):dot_f32((const float*)(base+r*ag_row_bytes(t)),ag_host(g,in),t->dim[0]);
            ag_check("smallmat",ref,ag_host(g,out),rows);free(ref);
        }
        return ok;
    }
    bool ok=ds4_asahi_matvec_device(g->a,t->type,offset,t->dim[0],rows,in,0,out);
    return ok;
}
static bool ag_mat(ds4_asahi_graph *g,uint64_t out,const ds4_tensor *t,uint64_t in) {
    return ag_mat_slice(g,out,t,in,0,t->dim[1]);
}
static bool ag_dual(ds4_asahi_graph *g,uint64_t out0,uint64_t out1,
                    const ds4_tensor *w0,const ds4_tensor *w1,uint64_t x,
                    uint64_t ape,unsigned ape_type) {
    if(w0->type!=w1->type||w0->dim[0]!=w1->dim[0])return false;
    uint64_t offsets[2]={w0->abs_offset,w1->abs_offset},out[2]={out0,out1};
    unsigned rows[2]={w0->dim[1],w1->dim[1]};
    return ds4_asahi_project_pair_device(g->a,w0->type,offsets,w0->dim[0],rows,x,out,ape,ape_type);
}
static bool ag_pair(ds4_asahi_graph *g,uint64_t out,const ds4_tensor *gate,const ds4_tensor *up,
                   uint64_t in,unsigned slice,uint64_t weights,unsigned expert) {
    if(gate->type!=up->type||gate->dim[0]!=up->dim[0]||gate->dim[1]!=up->dim[1])return false;
    return ds4_asahi_matvec_pair_device(g->a,gate->type,
        gate->abs_offset+(uint64_t)slice*ag_row_bytes(gate)*gate->dim[1],
        up->abs_offset+(uint64_t)slice*ag_row_bytes(up)*up->dim[1],
        gate->dim[0],gate->dim[1],in,0,out,DS4_SWIGLU_CLAMP_EXP,weights,expert);
}
static bool ag_rope(ds4_asahi_graph *g,uint64_t x,unsigned heads,unsigned dim,unsigned il,unsigned pos,bool inverse) {
    asahi_layer_state *s=&g->layer[il];
    float *ref=NULL;
    if(getenv("DS4_ASAHI_VERIFY_GRAPH")){ref=xmalloc(heads*dim*4);memcpy(ref,ag_host(g,x),heads*dim*4);rope_tail_layer_inplace(ref,heads,dim,64,pos,il,inverse);}
    bool ok=AG_RUN(AG_ROPE,heads,.p={x},.n={heads,dim,pos,inverse},.f={s->rope[0],s->rope[1],s->rope[2],s->rope[3]});
    if(ref&&ok)ag_check("rope",ref,ag_host(g,x),heads*dim);
    free(ref);return ok;
}
static bool ag_rms_rope(ds4_asahi_graph *g,uint64_t x,unsigned heads,unsigned dim,
                        const ds4_tensor *weight,unsigned il,unsigned pos) {
    asahi_layer_state *s=&g->layer[il];
    return AG_RUN(AG_RMS_ROPE,heads,.p={x,x,ag_const(g,weight)},.n={dim,heads,pos,weight?weight->type:0},
        .f={DS4_RMS_EPS,s->rope[0],s->rope[1],s->rope[2],s->rope[3]});
}
static bool ag_hc_mix(ds4_asahi_graph *g,uint64_t out,const ds4_tensor *fn,uint64_t residual) {
    uint64_t w=ds4_asahi_weight(g->a,fn->abs_offset,ag_row_bytes(fn)*fn->dim[1]);if(!w)return false;
    return AG_RUN(AG_HC_MIX,fn->dim[1],.p={out,w,residual},.n={fn->dim[0],fn->dim[1],fn->type},.f={DS4_RMS_EPS});
}
static bool ag_hc(ds4_asahi_graph *g,uint64_t residual,const ds4_tensor *fn,const ds4_tensor *scale,const ds4_tensor *base,const ds4_tensor *norm) {
    AG_TRY(ag_hc_mix(g,g->mix,fn,residual));
    return AG_RUN(AG_HC_PRE_NORM,1,.p={g->norm,residual,g->split,g->cur,ag_const(g,norm),g->mix,ag_const(g,scale),ag_const(g,base)},.n={norm->type},.f={DS4_RMS_EPS});
}
static bool ag_compress(ds4_asahi_graph *g,unsigned il,unsigned pos,bool index,bool projected) {
    const ds4_layer_weights *l=&g->weights->layer[il];asahi_layer_state *s=&g->layer[il];
    unsigned ratio=s->ratio,dim=index?128:512,width=dim*(ratio==4?2:1);
    uint64_t kv=index?s->ikv:s->kv,score=index?s->iscore:s->score;
    const ds4_tensor *wkv=index?l->indexer_compressor_kv:l->attn_compressor_kv;
    const ds4_tensor *wgate=index?l->indexer_compressor_gate:l->attn_compressor_gate;
    const ds4_tensor *ape=index?l->indexer_compressor_ape:l->attn_compressor_ape;
    const ds4_tensor *norm=index?l->indexer_compressor_norm:l->attn_compressor_norm;
    unsigned row=pos%ratio+(ratio==4?ratio:0);
    if(projected) {
        AG_TRY(AG_RUN(AG_COMP_UPDATE,width,.p={kv,score,index?g->ickv:g->ckv,index?g->icscore:g->cscore,ag_const(g,ape)},
            .n={width,row,pos%ratio,ape->type}));
    } else AG_TRY(ag_dual(g,kv+(uint64_t)row*width*4,score+(uint64_t)row*width*4,
        wkv,wgate,g->norm,ag_const(g,ape)+(uint64_t)(pos%ratio)*width*(ape->type==1?2:4),ape->type));
    if((pos+1)%ratio)return true;
    uint64_t dest=(index?s->index:s->comp)+(uint64_t)((pos+1)/ratio-1)*dim*4;
    AG_TRY(AG_RUN(AG_COMP_FINISH,1,.p={dest,kv,score,ag_const(g,norm),g->pooled},
        .n={dim,ratio,pos+1-ratio,norm->type},.f={DS4_RMS_EPS,s->rope[0],s->rope[1],s->rope[2],s->rope[3]}));
    return true;
}
static void ag_free(ds4_asahi_graph *g) {
    if(!g)return;
    if(g->coverage) {
        unsigned total=0;
        for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
            unsigned n=0;for(unsigned j=0;j<4;j++)n+=__builtin_popcountll(g->expert_seen[il][j]);
            total+=n;fprintf(stderr,"ds4: Asahi expert coverage layer=%u unique=%u/256\n",il,n);
        }
        fprintf(stderr,"ds4: Asahi expert coverage tokens=%" PRIu64 " unique=%u/%u (actual routes, not preload)\n",
            g->coverage_tokens,total,ds4_model_normal_layer_count()*256);
    }
    for(unsigned d=0;d<AG_SPEC_DEPTH;d++)if(g->spec_total[d]&&getenv("DS4_ASAHI_PROFILE"))
        fprintf(stderr,"ds4: Asahi expert speculation: %.1f%% of routed experts predicted %u layer(s) ahead (%" PRIu64 "/%" PRIu64 ")\n",
            100.0*g->spec_hits[d]/g->spec_total[d],d+1,g->spec_hits[d],g->spec_total[d]);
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
static ds4_asahi_graph *ag_create(const ds4_model *m,const ds4_weights *w,unsigned ctx,unsigned prefill_cap) {
    if(DS4_N_EMBD!=4096||DS4_N_HEAD!=64||DS4_N_HEAD_DIM!=512||DS4_N_ROT!=64||DS4_N_HC!=4||
       DS4_N_VOCAB!=129280||DS4_N_EXPERT!=256||DS4_N_EXPERT_USED!=6||DS4_N_FF_EXP!=2048||
       DS4_N_EXPERT_SHARED!=1||DS4_N_LORA_Q!=1024||DS4_N_HEAD_KV!=1||
       DS4_N_OUT_GROUP!=8||DS4_N_LORA_O!=1024||DS4_N_SWA!=128||
       DS4_N_INDEXER_HEAD!=64||DS4_N_INDEXER_HEAD_DIM!=128||DS4_N_INDEXER_TOP_K!=512||
       DS4_N_HC_SINKHORN_ITER!=20) {
        fprintf(stderr,"ds4: unsupported native Flash graph dimensions\n");return NULL;
    }
    ds4_asahi_graph *g=calloc(1,sizeof(*g));if(!g)return NULL;
    g->model=m;g->weights=w;g->a=m->asahi;g->ctx=ctx;g->prefill_cap=prefill_cap;
    g->coverage=getenv("DS4_ASAHI_COVERAGE")!=NULL;
    {const char *e=getenv("DS4_ASAHI_SPECULATE");g->speculate=e?(unsigned)atoi(e):2;
     if(g->speculate>AG_SPEC_DEPTH)g->speculate=AG_SPEC_DEPTH;}
#define ALLOC(field,n) g->field=ag_alloc(g,n)
    ALLOC(hc,16384);ALLOC(after,16384);ALLOC(flat,16384);ALLOC(mix,24);ALLOC(split,24);
    ALLOC(cur,4096);ALLOC(norm,4096);ALLOC(qr,1024);ALLOC(q,32768);ALLOC(kv,512);
    ALLOC(heads,32768);ALLOC(group,8192);ALLOC(out,4096);ALLOC(mid,6*DS4_N_FF_EXP);
    ALLOC(shared,4096);ALLOC(moe,6*4096);
    ALLOC(ckv,1024);ALLOC(cscore,1024);ALLOC(ickv,256);ALLOC(icscore,256);ALLOC(pooled,512);ALLOC(iq,8192);ALLOC(iw,64);
    ALLOC(ids,6);ALLOC(router,256);ALLOC(route_weight,6);
    g->activation_stride=g->used;g->used*=prefill_cap;
    /* Attention consumes tokens in causal order; these temporary buffers and
     * the final-token LM head do not need a copy for every prompt token. */
    g->flash_batch=prefill_cap<32?prefill_cap:32;if(!g->flash_batch)g->flash_batch=1;
    ALLOC(iscore,ctx/4+1);ALLOC(mask,ctx/4+1);ALLOC(flash,64*32*516*(uint64_t)g->flash_batch);
    ALLOC(rawstage,(128+(uint64_t)g->flash_batch)*512);
    ALLOC(logits,DS4_N_VOCAB);ALLOC(result,1);
    ALLOC(spec_ids,6*AG_SPEC_DEPTH);ALLOC(spec_router,256*AG_SPEC_DEPTH);ALLOC(spec_weight,6*AG_SPEC_DEPTH);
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
    RELOC(heads);RELOC(group);RELOC(out);RELOC(mid);RELOC(shared);RELOC(moe);
    RELOC(ckv);RELOC(cscore);RELOC(ickv);RELOC(icscore);RELOC(pooled);RELOC(iq);RELOC(iw);RELOC(iscore);RELOC(mask);RELOC(flash);RELOC(rawstage);
    RELOC(logits);RELOC(spec_ids);RELOC(spec_router);RELOC(spec_weight);RELOC(ids);RELOC(router);RELOC(route_weight);RELOC(result);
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
static bool ag_prefetch_experts(ds4_asahi_graph *g,const ds4_layer_weights *l,const int *ids) {
    const ds4_tensor *v[]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
    for(unsigned e=0;e<6;e++) {
        if(ids[e]<0||ids[e]>=256)return false;
        for(unsigned t=0;t<3;t++)AG_TRY(ds4_asahi_prefetch(g->a,v[t]->type,
            v[t]->abs_offset+(uint64_t)ids[e]*ag_row_bytes(v[t])*v[t]->dim[1],v[t]->dim[0],v[t]->dim[1]));
    }
    return true;
}
static bool ag_prefetch_layer(ds4_asahi_graph *g,unsigned il) {
    if(il>=ds4_model_normal_layer_count())return true;
    const ds4_layer_weights *l=&g->weights->layer[il];
    const ds4_tensor *weights[]={l->hc_attn_fn,l->attn_q_a,l->attn_q_b,l->attn_kv,
        l->attn_output_a,l->attn_output_b,l->hc_ffn_fn,l->ffn_gate_inp,
        l->ffn_gate_shexp,l->ffn_up_shexp,l->ffn_down_shexp,
        l->attn_compressor_kv,l->attn_compressor_gate,
        l->indexer_compressor_kv,l->indexer_compressor_gate};
    for(unsigned i=0;i<sizeof(weights)/sizeof(weights[0]);i++) {
        const ds4_tensor *t=weights[i];if(!t)continue;
        unsigned slices=t==l->attn_output_a?8:1;
        unsigned rows=t->dim[1]/slices;
        for(unsigned slice=0;slice<slices;slice++) {
            uint64_t bytes=ag_row_bytes(t)*rows,offset=t->abs_offset+slice*bytes;
            if(t->type==0||t->type==1)AG_TRY(ds4_asahi_prefetch_range(g->a,offset,bytes));
            else AG_TRY(ds4_asahi_prefetch(g->a,t->type,offset,t->dim[0],rows));
        }
    }
    return true;
}
static bool ag_attention_state(ds4_asahi_graph *g,unsigned il,unsigned pos,bool projected) {
    const ds4_layer_weights *l=&g->weights->layer[il];asahi_layer_state *s=&g->layer[il];
        AG_TRY(AG_RUN(AG_Q_KV_NORM,65,.p={g->q,g->kv,ag_const(g,l->attn_kv_a_norm),s->raw+(pos%128)*512*4},
            .n={pos,l->attn_kv_a_norm->type,1},.f={DS4_RMS_EPS,s->rope[0],s->rope[1],s->rope[2],s->rope[3]}));
        if(s->ratio)AG_TRY(ag_compress(g,il,pos,false,projected));
        if(s->ratio==4)AG_TRY(ag_compress(g,il,pos,true,projected));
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
        AG_TRY(AG_RUN(AG_FLASH_ATTN,64*32,.p={g->flash,g->q,s->raw,s->comp,mask,ag_const(g,l->attn_sinks)},.n={nr,nc,start,128}));
        AG_TRY(AG_RUN(AG_FLASH_MERGE,64,.p={g->heads,g->flash},.n={pos,1},.f={s->rope[0],s->rope[1],s->rope[2],s->rope[3]}));
    return true;
}
static bool ag_encode_route(ds4_asahi_graph *g,unsigned il,int token) {
    const ds4_layer_weights *l=&g->weights->layer[il];
    uint64_t hash=0;
    if(l->ffn_gate_tid2eid){hash=ds4_asahi_weight(g->a,l->ffn_gate_tid2eid->abs_offset+(uint64_t)token*24,24);if(!hash)return false;}
    return AG_RUN(AG_ROUTE,1,.p={g->ids,g->router,g->route_weight,hash,ag_const(g,l->ffn_exp_probs_b)},.f={DS4_EXPERT_WEIGHT_SCALE});
}
static bool ag_route_selected(ds4_asahi_graph *g,unsigned il,unsigned pos,int token,
                              bool projected,bool encoded,int ids[DS4_MAX_EXPERT_USED]) {
    const ds4_layer_weights *l=&g->weights->layer[il];
        if(!projected)AG_TRY(ag_mat(g,g->router,l->ffn_gate_inp,g->norm));
        if(!encoded)AG_TRY(ag_encode_route(g,il,token));
        bool hash=l->ffn_gate_tid2eid!=NULL;
        bool spec[AG_SPEC_DEPTH]={0},any_spec=false;
        for(unsigned d=0;d<g->speculate;d++) {
            unsigned t=il+1+d;
            if(projected||encoded||g->owner||t>=ds4_model_normal_layer_count()||g->weights->layer[t].ffn_gate_tid2eid)continue;
            const ds4_layer_weights *next=&g->weights->layer[t];
            AG_TRY(ag_mat(g,g->spec_router+d*1024,next->ffn_gate_inp,g->norm));
            AG_TRY(AG_RUN(AG_ROUTE,1,.p={g->spec_ids+d*24,g->spec_router+d*1024,g->spec_weight+d*24,0,ag_const(g,next->ffn_exp_probs_b)},.f={DS4_EXPERT_WEIGHT_SCALE}));
            spec[d]=any_spec=true;
        }
        if(hash) {
            layer_hash_selected_experts(ids,g->model,l,token);
            for(unsigned i=1;i<6;i++)for(unsigned j=i;j&&ids[j]<ids[j-1];j--){int t=ids[j];ids[j]=ids[j-1];ids[j-1]=t;}
        }
        else {if(!encoded)AG_TRY(ds4_asahi_flush(g->a));memcpy(ids,g->mem.cpu+g->ids-g->mem.va,6*sizeof(int));}
        ds4_asahi_note_routes(g->a,il,ids);
        if(g->coverage)for(unsigned e=0;e<6;e++) {
            if(ids[e]<0||ids[e]>=256)return false;
            (g->owner?g->owner:g)->expert_seen[il][ids[e]/64]|=1ull<<(ids[e]%64);
        }
        if(g_expert_profile.active) {
            /* Only diagnostics read probabilities back; inference routing
             * and weighting always remain GPU calculations. */
            AG_TRY(ds4_asahi_flush(g->a));
            int32_t selected[DS4_MAX_EXPERT_USED]={0};float weights[DS4_MAX_EXPERT_USED]={0};
            memcpy(selected,ids,6*sizeof(int));memcpy(weights,ag_host(g,g->route_weight),6*sizeof(float));
            ds4_expert_profile_record(il,pos,selected,weights,hash!=0);
        }
        /* Only the selected file ranges return to the CPU for SSD scheduling. */
        if (projected) AG_TRY(ag_prefetch_experts(g,l,ids));
        else AG_TRY(ds4_asahi_prefetch_selected(g->a,il,ids));
        if(!projected)for(unsigned d=0;d<AG_SPEC_DEPTH;d++)if(g->spec_valid[d][il]) {
            for(unsigned i=0;i<6;i++)for(unsigned j=0;j<6;j++)if(ids[i]==g->spec_pred[d][il][j]){g->spec_hits[d]++;break;}
            g->spec_total[d]+=6;g->spec_valid[d][il]=false;
        }
        /* Queued after the actual reads, nearest layer first. Misses get no
         * route hotness, so wrong guesses are the first eviction candidates. */
        if(any_spec&&hash)AG_TRY(ds4_asahi_flush(g->a)); /* hash layers skip the routing flush */
        for(unsigned d=0;d<AG_SPEC_DEPTH;d++)if(spec[d]) {
            int *pred=g->spec_pred[d][il+1+d];
            memcpy(pred,g->mem.cpu+g->spec_ids+d*24-g->mem.va,6*sizeof(int));
            bool ok=true;for(unsigned i=0;i<6;i++)ok&=pred[i]>=0&&pred[i]<256;
            if(ok){g->spec_valid[d][il+1+d]=true;AG_TRY(ds4_asahi_prefetch_selected(g->a,il+1+d,pred));}
        }
    return true;
}
static bool ag_ffn_experts(ds4_asahi_graph *g,unsigned il,unsigned pos,int token,bool projected) {
    const ds4_layer_weights *l=&g->weights->layer[il];
        int ids[DS4_MAX_EXPERT_USED]={0};
        AG_TRY(ag_route_selected(g,il,pos,token,projected,false,ids));
        /* Shared computation overlaps outstanding expert reads. */
        if(!projected) {
            AG_TRY(ag_pair(g,g->mid,l->ffn_gate_shexp,l->ffn_up_shexp,g->norm,0,0,0));
            AG_TRY(ag_mat(g,g->shared,l->ffn_down_shexp,g->mid));
        }
        uint64_t offsets[3][6];
        const ds4_tensor *ev[]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
        for(unsigned t=0;t<3;t++)for(unsigned e=0;e<6;e++)
            offsets[t][e]=ev[t]->abs_offset+(uint64_t)ids[e]*ag_row_bytes(ev[t])*ev[t]->dim[1];
        AG_TRY(ds4_asahi_moe_device(g->a,offsets,4096,2048,4096,g->norm,g->mid,g->moe,g->route_weight,DS4_SWIGLU_CLAMP_EXP));
        AG_TRY(AG_RUN(AG_ADD_HC_POST,16384,.p={g->hc,g->moe,g->after,g->split,g->shared}));
    return true;
}
static bool ag_head(ds4_asahi_graph *g,float *logits) {
    const ds4_weights *w=g->weights;
    AG_TRY(ag_hc_mix(g,g->mix,w->output_hc_fn,g->hc));
    AG_TRY(AG_RUN(AG_HC_HEAD,4096,.p={g->cur,g->hc,g->mix,ag_const(g,w->output_hc_scale),ag_const(g,w->output_hc_base)},.f={DS4_HC_EPS}));
    AG_TRY(ag_rms(g,g->norm,g->cur,4096,1,w->output_norm));
    AG_TRY(ag_mat(g,g->logits,w->output,g->norm));
    AG_TRY(ds4_asahi_flush(g->a));
    if(logits)memcpy(logits,g->mem.cpu+g->logits-g->mem.va,DS4_N_VOCAB*sizeof(float));
    return true;
}
static bool ag_step_locked(ds4_asahi_graph *g,int token,unsigned pos,float *logits) {
    if(pos!=g->pos||pos>=g->ctx||token<0||token>=(int)DS4_N_VOCAB)return false;
    const ds4_weights *w=g->weights;
    /* The first three routing tables are immutable token metadata: their
     * expert file ranges are known before any activations exist. Router
     * probabilities and weighting are still computed on the GPU. */
    int hash_ids[DS4_MAX_LAYER][DS4_MAX_EXPERT_USED];
    for(unsigned il=0;il<ds4_model_normal_layer_count();il++)if(w->layer[il].ffn_gate_tid2eid) {
        layer_hash_selected_experts(hash_ids[il],g->model,&w->layer[il],token);
        AG_TRY(ds4_asahi_prefetch_selected(g->a,il,hash_ids[il]));
        for(unsigned i=1;i<6;i++)for(unsigned j=i;j&&hash_ids[il][j]<hash_ids[il][j-1];j--) {
            int t=hash_ids[il][j];hash_ids[il][j]=hash_ids[il][j-1];hash_ids[il][j-1]=t;
        }
    }
    AG_TRY(ag_prefetch_layer(g,0));
    uint64_t emb=ds4_asahi_weight(g->a,w->token_embd->abs_offset+(uint64_t)token*4096*2,4096*2);
    if(!emb)return false;
    AG_TRY(AG_RUN(AG_EMBED,16384,.p={g->hc,emb}));
    ds4_cpu_decode_scratch diag_scratch={0};ds4_kv_cache diag_cache={0};float *diag_out=NULL;
    ds4_model diag_model=*g->model;diag_model.asahi=NULL;
    if(getenv("DS4_ASAHI_VERIFY_LAYERS")){cpu_decode_scratch_init(&diag_scratch,g->ctx);kv_cache_init(&diag_cache,g->ctx,0);diag_out=xmalloc(16384*4);}
    for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
        const ds4_layer_weights *l=&w->layer[il];asahi_layer_state *s=&g->layer[il];
        /* Only one layer ahead: overlap dense reads with this layer without
         * filling the bounded cache with the whole model. */
        AG_TRY(ag_prefetch_layer(g,il+1));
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
        AG_TRY(ag_hc(g,g->hc,l->hc_attn_fn,l->hc_attn_scale,l->hc_attn_base,l->attn_norm));
        AG_TRY(ag_dual(g,g->qr,g->kv,l->attn_q_a,l->attn_kv,g->norm,0,0));
        AG_TRY(AG_RUN(AG_QR_KV_NORM,2,.p={g->qr,g->kv,ag_const(g,l->attn_q_a_norm),ag_const(g,l->attn_kv_a_norm)},
            .n={l->attn_q_a_norm->type,l->attn_kv_a_norm->type},.f={DS4_RMS_EPS}));
        AG_TRY(ag_mat(g,g->q,l->attn_q_b,g->qr));
        AG_TRY(ag_attention_state(g,il,pos,false));
        AG_TRY(ds4_asahi_matvec_grouped_device(g->a,l->attn_output_a->abs_offset,4096,1024,8,g->heads,0,g->group));
        AG_TRY(ds4_asahi_matvec_hc_device(g->a,l->attn_output_b->abs_offset,l->attn_output_b->dim[0],4096,
            g->group,g->hc,g->split,g->after));
        AG_TRY(ag_hc(g,g->after,l->hc_ffn_fn,l->hc_ffn_scale,l->hc_ffn_base,l->ffn_norm));
        AG_TRY(ag_ffn_experts(g,il,pos,token,false));
        if(diag_out){char name[32];snprintf(name,sizeof(name),"pos%u_layer%u",pos,il);ag_check(name,diag_out,ag_host(g,g->hc),16384);
            ag_check("q",diag_scratch.q,ag_host(g,g->q),32768);
            ag_check("kv",diag_scratch.kv,ag_host(g,g->kv),512);
            ag_check("heads",diag_scratch.heads,ag_host(g,g->heads),32768);
            ag_check("after_attn",diag_scratch.after_attn_hc,ag_host(g,g->after),16384);
            ag_check("ffn_norm",diag_scratch.ffn_norm,ag_host(g,g->norm),4096);
            ag_check("ffn_shared",diag_scratch.ffn_shared,ag_host(g,g->shared),4096);
            ag_check("ffn_moe",diag_scratch.ffn_out,ag_host(g,g->moe),4096);
        }
    }
    if(diag_out){free(diag_out);cpu_decode_scratch_free(&diag_scratch);kv_cache_free(&diag_cache);}
    AG_TRY(ag_head(g,logits));
    g->pos++;if(g->coverage)g->coverage_tokens++;return true;
}
static bool ag_step(ds4_asahi_graph *g,int token,unsigned pos,float *logits) {
    ds4_asahi_graph_lock(g->a);
    ds4_asahi_profile_begin(g->a);
    bool batch=!getenv("DS4_ASAHI_VERIFY_GRAPH")&&!getenv("DS4_ASAHI_VERIFY_LAYERS");
    bool ok=(!batch||ds4_asahi_batch_begin(g->a))&&ag_step_locked(g,token,pos,logits);
    if(batch&&!ds4_asahi_batch_end(g->a))ok=false;
    ds4_asahi_profile_end(g->a,pos);
    ds4_asahi_graph_unlock(g->a);return ok;
}
/* Batch activations have a fixed stride; all token views share the layer KV
 * and immutable coefficient arena. Only the final token needs the LM head. */
static void ag_token_view(ds4_asahi_graph *v,ds4_asahi_graph *g,unsigned token) {
    *v=*g;v->owner=g;uint64_t off=g->activation_stride*token;
#define VIEW(field) v->field+=off
    VIEW(hc);VIEW(after);VIEW(flat);VIEW(mix);VIEW(split);VIEW(cur);VIEW(norm);VIEW(qr);VIEW(q);VIEW(kv);
    VIEW(heads);VIEW(group);VIEW(out);VIEW(mid);VIEW(shared);VIEW(moe);
    VIEW(ckv);VIEW(cscore);VIEW(ickv);VIEW(icscore);VIEW(pooled);VIEW(iq);VIEW(iw);
    VIEW(ids);VIEW(router);VIEW(route_weight);
#undef VIEW
}
static bool ag_matrix_batch(ds4_asahi_graph *g,unsigned count,uint64_t out,
                            const ds4_tensor *w,uint64_t in) {
    return ds4_asahi_matmul_device(g->a,w->type,w->abs_offset,w->dim[0],w->dim[1],
        count,in,g->activation_stride/4,out,g->activation_stride/4);
}
static bool ag_hc_batch(ds4_asahi_graph *g,ds4_asahi_graph *v,unsigned count,
                        const ds4_tensor *fn,bool after) {
    bool scaled=count>8&&fn->type==1;
    for(unsigned t=0;t<count;t++) {
        uint64_t x=after?v[t].after:v[t].hc;
        if(scaled)AG_TRY(ag_run(&v[t],AG_RMS_SCALE,1,(ds4_asahi_args){.p={v[t].flat,x},.n={16384,1},.f={DS4_RMS_EPS}}));
        else AG_TRY(ag_rms(&v[t],v[t].flat,x,16384,1,NULL));
    }
    if(!scaled)return ag_matrix_batch(g,count,g->mix,fn,g->flat);
    return ds4_asahi_matmul_scaled_device(g->a,fn->abs_offset,fn->dim[0],fn->dim[1],
        count,after?g->after:g->hc,g->activation_stride/4,g->mix,g->activation_stride/4,g->flat);
}
/* Prefill attention for count tokens. Raw KV rows of up to flash_batch
 * tokens go to a linear staging copy after the previous 128 positions, so
 * one launch covers them all; the ring is refreshed afterwards. Every token
 * sees exactly the keys, tiles and splits of its single-token launch. The
 * sparse-indexer case (ratio 4 beyond 512 compressed rows) keeps the
 * per-token path, as it needs a separate mask per token. */
static bool ag_copy_rows(ds4_asahi_graph *g,uint64_t dst,uint64_t src,unsigned rows) {
    return !rows||AG_RUN(AG_COPY,rows*512,.p={dst,src},.n={rows*512});
}
static bool ag_attention_batch(ds4_asahi_graph *g,ds4_asahi_graph *v,unsigned il,unsigned pos,unsigned count) {
    const ds4_layer_weights *l=&g->weights->layer[il];asahi_layer_state *s=&g->layer[il];
    if(s->ratio==4&&(pos+count)/4>512) {
        for(unsigned t=0;t<count;t++)AG_TRY(ag_attention_state(&v[t],il,pos+t,true));
        return true;
    }
    for(unsigned first=0;first<count;first+=g->flash_batch) {
        unsigned b=count-first<g->flash_batch?count-first:g->flash_batch,p0=pos+first,slot=p0%128;
        /* Staging rows 0..127 hold positions p0-128..p0-1 in order. */
        AG_TRY(ag_copy_rows(g,g->rawstage,s->raw+(uint64_t)slot*2048,128-slot));
        AG_TRY(ag_copy_rows(g,g->rawstage+(uint64_t)(128-slot)*2048,s->raw,slot));
        for(unsigned t=first;t<first+b;t++) {
            ds4_asahi_graph *x=&v[t];unsigned p=pos+t;
            AG_TRY(ag_run(x,AG_Q_KV_NORM,65,(ds4_asahi_args){.p={x->q,x->kv,ag_const(g,l->attn_kv_a_norm),g->rawstage+(uint64_t)(128+t-first)*2048},
                .n={p,l->attn_kv_a_norm->type,1},.f={DS4_RMS_EPS,s->rope[0],s->rope[1],s->rope[2],s->rope[3]}}));
            if(s->ratio)AG_TRY(ag_compress(x,il,p,false,true));
            if(s->ratio==4)AG_TRY(ag_compress(x,il,p,true,true));
        }
        AG_TRY(AG_RUN(AG_FLASH_ATTN,64*32*b,.p={g->flash,v[first].q,g->rawstage,s->comp,0,ag_const(g,l->attn_sinks)},
            .n={0,0,128,0,b,(unsigned)(g->activation_stride/4),p0,s->ratio}));
        AG_TRY(AG_RUN(AG_FLASH_MERGE,64*b,.p={v[first].heads,g->flash},.n={p0,1,b,(unsigned)(g->activation_stride/4)},
            .f={s->rope[0],s->rope[1],s->rope[2],s->rope[3]}));
        /* Ring slot q%128 receives position q for the last 128 positions. */
        unsigned end=p0+b,lo=end>128?end-128:0;
        for(unsigned q=lo;q<end;) {
            unsigned run=128-q%128;if(run>end-q)run=end-q;
            AG_TRY(ag_copy_rows(g,s->raw+(uint64_t)(q%128)*2048,g->rawstage+(uint64_t)(q+128-p0)*2048,run));
            q+=run;
        }
    }
    return true;
}
static bool ag_prefill_locked(ds4_asahi_graph *g,ds4_asahi_graph *v,
                              ds4_asahi_expert_offsets *offsets,
                              const int *tokens,unsigned count,float *logits) {
    unsigned pos=g->pos;
    for(unsigned t=0;t<count;t++) {
        if(tokens[t]<0||tokens[t]>=(int)DS4_N_VOCAB)return false;
        ag_token_view(&v[t],g,t);
        uint64_t emb=ds4_asahi_weight(g->a,g->weights->token_embd->abs_offset+(uint64_t)tokens[t]*8192,8192);
        if(!emb)return false;
        AG_TRY(ag_run(&v[t],AG_EMBED,16384,(ds4_asahi_args){.p={v[t].hc,emb}}));
    }
    for(unsigned il=0;il<ds4_model_normal_layer_count();il++) {
        const ds4_layer_weights *l=&g->weights->layer[il];
        AG_TRY(ag_prefetch_layer(g,il+1));
        AG_TRY(ag_hc_batch(g,v,count,l->hc_attn_fn,false));
        for(unsigned t=0;t<count;t++) {
            AG_TRY(ag_run(&v[t],AG_HC_PRE_NORM,1,(ds4_asahi_args){.p={v[t].norm,v[t].hc,v[t].split,v[t].cur,ag_const(g,l->attn_norm),v[t].mix,ag_const(g,l->hc_attn_scale),ag_const(g,l->hc_attn_base)},.n={l->attn_norm->type,count},.f={DS4_RMS_EPS}}));
        }
        AG_TRY(ag_matrix_batch(g,count,g->qr,l->attn_q_a,g->norm));
        AG_TRY(ag_matrix_batch(g,count,g->kv,l->attn_kv,g->norm));
        for(unsigned t=0;t<count;t++)AG_TRY(ag_run(&v[t],AG_QR_KV_NORM,2,(ds4_asahi_args){
            .p={v[t].qr,v[t].kv,ag_const(g,l->attn_q_a_norm),ag_const(g,l->attn_kv_a_norm)},
            .n={l->attn_q_a_norm->type,l->attn_kv_a_norm->type},.f={DS4_RMS_EPS}}));
        AG_TRY(ag_matrix_batch(g,count,g->q,l->attn_q_b,g->qr));
        if(g->layer[il].ratio) {
            AG_TRY(ag_matrix_batch(g,count,g->ckv,l->attn_compressor_kv,g->norm));
            AG_TRY(ag_matrix_batch(g,count,g->cscore,l->attn_compressor_gate,g->norm));
        }
        if(g->layer[il].ratio==4) {
            AG_TRY(ag_matrix_batch(g,count,g->ickv,l->indexer_compressor_kv,g->norm));
            AG_TRY(ag_matrix_batch(g,count,g->icscore,l->indexer_compressor_gate,g->norm));
        }
        /* Commit each raw/compressed KV row before its causal attention.
         * This preserves ring wrap and compressor overlap across chunks. */
        if(getenv("DS4_ASAHI_SERIAL_ATTENTION"))
            for(unsigned t=0;t<count;t++)AG_TRY(ag_attention_state(&v[t],il,pos+t,true));
        else AG_TRY(ag_attention_batch(g,v,il,pos,count));
        for(unsigned group=0;group<8;group++) {
            uint64_t rb=ag_row_bytes(l->attn_output_a);
            AG_TRY(ds4_asahi_matmul_device(g->a,8,l->attn_output_a->abs_offset+group*rb*1024,
                4096,1024,count,g->heads+group*4096*4,g->activation_stride/4,
                g->group+group*1024*4,g->activation_stride/4));
        }
        AG_TRY(ag_matrix_batch(g,count,g->out,l->attn_output_b,g->group));
        for(unsigned t=0;t<count;t++) {
            AG_TRY(ag_run(&v[t],AG_HC_POST,16384,(ds4_asahi_args){.p={v[t].after,v[t].out,v[t].hc,v[t].split}}));
        }
        AG_TRY(ag_hc_batch(g,v,count,l->hc_ffn_fn,true));
        for(unsigned t=0;t<count;t++) {
            AG_TRY(ag_run(&v[t],AG_HC_PRE_NORM,1,(ds4_asahi_args){.p={v[t].norm,v[t].after,v[t].split,v[t].cur,ag_const(g,l->ffn_norm),v[t].mix,ag_const(g,l->hc_ffn_scale),ag_const(g,l->hc_ffn_base)},.n={l->ffn_norm->type,count},.f={DS4_RMS_EPS}}));
        }
        AG_TRY(ag_matrix_batch(g,count,g->router,l->ffn_gate_inp,g->norm));
        AG_TRY(ag_matrix_batch(g,count,g->mid,l->ffn_gate_shexp,g->norm));
        AG_TRY(ag_matrix_batch(g,count,g->mid+2048*4,l->ffn_up_shexp,g->norm));
        for(unsigned t=0;t<count;t++)AG_TRY(ag_run(&v[t],AG_FP_SWIGLU,2048,(ds4_asahi_args){
            .p={v[t].mid,v[t].mid,v[t].mid+2048*4},.n={2048},.f={DS4_SWIGLU_CLAMP_EXP}}));
        AG_TRY(ag_matrix_batch(g,count,g->shared,l->ffn_down_shexp,g->mid));
        const ds4_tensor *ev[]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
        for(unsigned t=0;t<count;t++)AG_TRY(ag_encode_route(&v[t],il,tokens[t]));
        AG_TRY(ds4_asahi_flush(g->a));
        for(unsigned t=0;t<count;t++) {
            int ids[DS4_MAX_EXPERT_USED]={0};
            AG_TRY(ag_route_selected(&v[t],il,pos+t,tokens[t],true,true,ids));
            for(unsigned part=0;part<3;part++)for(unsigned e=0;e<6;e++)
                offsets[t].part[part][e]=ev[part]->abs_offset+(uint64_t)ids[e]*ag_row_bytes(ev[part])*ev[part]->dim[1];
        }
        /* With hundreds of tokens nearly every expert of the next layer is
         * routed, so queue its reads behind this layer's to overlap SSD
         * latency with this layer's expert compute. */
        if(count>=64&&il+1<ds4_model_normal_layer_count())AG_TRY(ds4_asahi_prefetch_layer(g->a,il+1));
        AG_TRY(ds4_asahi_moe_batch_device(g->a,offsets,count,4096,2048,4096,g->activation_stride/4,
            g->norm,g->mid,g->moe,g->route_weight,DS4_SWIGLU_CLAMP_EXP));
        ds4_asahi_release_layer(g->a,il);
        for(unsigned t=0;t<count;t++)AG_TRY(ag_run(&v[t],AG_MOE_HC_POST,16384,(ds4_asahi_args){
            .p={v[t].hc,v[t].moe,v[t].after,v[t].split,v[t].shared,v[t].out}}));
    }
    AG_TRY(ag_head(&v[count-1],logits));
    g->pos+=count;if(g->coverage)g->coverage_tokens+=count;return true;
}
static bool ag_prefill(ds4_asahi_graph *g,const int *tokens,unsigned count,float *logits) {
    if(!count||count>g->prefill_cap||count>g->ctx-g->pos)return false;
    /* Metal selects its ordinary vector graph for one input row. */
    if(count==1)return ag_step(g,tokens[0],g->pos,logits);
    if(getenv("DS4_ASAHI_VERIFY_GRAPH")||getenv("DS4_ASAHI_VERIFY_LAYERS")||getenv("DS4_ASAHI_SERIAL_PREFILL")) {
        for(unsigned t=0;t<count;t++)AG_TRY(ag_step(g,tokens[t],g->pos,logits));
        return true;
    }
    ds4_asahi_graph *v=calloc(count,sizeof(*v));if(!v)return false;
    ds4_asahi_expert_offsets *offsets=calloc(count,sizeof(*offsets));if(!offsets){free(v);return false;}
    ds4_asahi_graph_lock(g->a);ds4_asahi_profile_begin(g->a);
    bool ok=ds4_asahi_batch_begin(g->a)&&ag_prefill_locked(g,v,offsets,tokens,count,logits);
    if(!ds4_asahi_batch_end(g->a))ok=false;
    ds4_asahi_profile_end(g->a,g->pos);ds4_asahi_graph_unlock(g->a);
    free(offsets);free(v);return ok;
}
static int ag_argmax_excluding(ds4_asahi_graph *g,int excluded) {
    ds4_asahi_graph_lock(g->a);int token=-1;
    if(AG_RUN(AG_ARGMAX,1,.p={g->result,g->logits},.n={DS4_N_VOCAB,excluded+1}))
        memcpy(&token,g->mem.cpu+g->result-g->mem.va,sizeof(token));
    ds4_asahi_graph_unlock(g->a);return token;
}
static int ag_argmax(ds4_asahi_graph *g) { return ag_argmax_excluding(g,-1); }
static int ag_sample_inner(ds4_asahi_graph *g,float temperature,int top_k,float top_p,float min_p,uint64_t *rng) {
    unsigned n=top_k<=0?DS4_N_VOCAB:(unsigned)(top_k>1024?1024:top_k);
    if(top_p<=0||top_p>1)top_p=1;
    if(min_p<0)min_p=0;
    if(!AG_RUN(AG_SAMPLE_INIT,131072,.p={g->sort_values,g->sort_ids,g->logits},.n={DS4_N_VOCAB,131072}))return -1;
    for(unsigned k=2;k<=131072;k*=2)for(unsigned j=k/2;j;j/=2)
        if(!AG_RUN(AG_SAMPLE_SORT,65536,.p={g->sort_values,g->sort_ids},.n={131072,j,k}))return -1;
    if(!AG_RUN(AG_SAMPLE_PROBS,n,.p={g->probabilities,g->sort_values},.n={n},.f={temperature}))return -1;
    memcpy(g->mem.cpu+g->rng-g->mem.va,rng,8);
    if(!AG_RUN(AG_SAMPLE_PICK,1,.p={g->result,g->probabilities,g->sort_ids,g->rng},.n={n},.f={top_p,min_p}))return -1;
    if(!ds4_asahi_flush(g->a))return -1;
    memcpy(rng,g->mem.cpu+g->rng-g->mem.va,8);
    int token;memcpy(&token,g->mem.cpu+g->result-g->mem.va,4);return token;
}
static int ag_sample(ds4_asahi_graph *g,float temperature,int top_k,float top_p,float min_p,uint64_t *rng) {
    if(temperature<=0)return ag_argmax(g);
    if(!rng)return -1;
    ds4_asahi_graph_lock(g->a);int token=-1;
    if(ds4_asahi_batch_begin(g->a))token=ag_sample_inner(g,temperature,top_k,top_p,min_p,rng);
    if(!ds4_asahi_batch_end(g->a))token=-1;
    ds4_asahi_graph_unlock(g->a);return token;
}
#undef AG_TRY
#undef AG_RUN

#include "ds4_asahi_preload.inc"

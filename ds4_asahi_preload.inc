/* Startup seeding uses the same calibrated ranking and text hotlist format
 * as Metal. It never learns from the benchmark's measured continuation. */
static ds4_asahi_seed ag_seed_matrix(const ds4_tensor *t,unsigned slice,unsigned slices) {
    uint32_t rows=t->dim[1]/slices;
    uint64_t bytes=ag_row_bytes(t)*rows;
    ds4_asahi_seed r={.offset=t->abs_offset+slice*bytes,.bytes=bytes};
    if(t->type!=0&&t->type!=1){r.type=t->type;r.cols=t->dim[0];r.rows=rows;}
    return r;
}
static bool ag_load_hotlist(const char *path,uint16_t (*list)[2],unsigned *count) {
    *count=0;
    if(!path||!*path) {
        for(unsigned i=0;i<ds4_default_streaming_hotlist_flash_count;i++) {
            list[*count][0]=ds4_default_streaming_hotlist_flash[i][0];
            list[(*count)++][1]=ds4_default_streaming_hotlist_flash[i][1];
        }
        return true;
    }
    FILE *fp=fopen(path,"r");
    if(!fp){fprintf(stderr,"ds4: cannot open Asahi expert hotlist %s: %s\n",path,strerror(errno));return false;}
    bool seen[DS4_MAX_LAYER][256]={0},ok=true;char line[256];unsigned lineno=0;
    while(fgets(line,sizeof(line),fp)) {
        lineno++;char *p=line;while(isspace((unsigned char)*p))p++;
        if(!*p||*p=='#')continue;
        unsigned long long v[3];
        for(unsigned i=0;i<3;i++) {
            char *end=NULL;errno=0;
            if(*p=='-'||!*p){ok=false;break;}
            v[i]=strtoull(p,&end,10);
            if(errno||end==p||(*end&&!isspace((unsigned char)*end))){ok=false;break;}
            p=end;while(isspace((unsigned char)*p))p++;
        }
        if(!ok||v[0]>=DS4_N_LAYER||v[1]>=256){ok=false;break;}
        if(!v[2]||seen[v[0]][v[1]])continue;
        seen[v[0]][v[1]]=true;list[*count][0]=v[0];list[(*count)++][1]=v[1];
    }
    if(ferror(fp))ok=false;
    if(!ok)fprintf(stderr,"ds4: invalid Asahi expert hotlist %s at line %u\n",path,lineno);
    fclose(fp);return ok;
}
static bool ag_preload_weights(ds4_asahi *a,const ds4_weights *w,bool cold,unsigned requested) {
    for(unsigned il=0;il<DS4_N_LAYER;il++) {
        const ds4_layer_weights *l=&w->layer[il];
        const ds4_tensor *t[]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
        uint64_t offsets[3],bytes[3];
        for(unsigned j=0;j<3;j++){offsets[j]=t[j]->abs_offset;bytes[j]=ag_row_bytes(t[j])*t[j]->dim[1];}
        if(!ds4_asahi_expert_layout(a,il,offsets,bytes))return false;
    }
    if(cold||getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_HOTLIST")) {
        fprintf(stderr,"ds4: Asahi startup weight preload disabled\n");return true;
    }
    const char *path=getenv("DS4_ASAHI_STREAMING_EXPERT_HOTLIST");
    if(!path||!*path)path=getenv("DS4_METAL_STREAMING_EXPERT_HOTLIST");
    uint16_t (*list)[2]=calloc(DS4_N_LAYER*256,sizeof(*list));unsigned count=0;
    if(!list)return false;
    if(!ag_load_hotlist(path,list,&count)){free(list);return false;}
    unsigned ranked=count;
    /* A short custom profile must not leave cache capacity unused. Prefer
     * its observed ranks, then the built-in calibration, then unseen pairs. */
    bool seen[DS4_MAX_LAYER][256]={0};
    for(unsigned i=0;i<count;i++)seen[list[i][0]][list[i][1]]=true;
    for(unsigned i=0;i<ds4_default_streaming_hotlist_flash_count;i++) {
        unsigned il=ds4_default_streaming_hotlist_flash[i][0],ex=ds4_default_streaming_hotlist_flash[i][1];
        if(!seen[il][ex]){seen[il][ex]=true;list[count][0]=il;list[count++][1]=ex;}
    }
    for(unsigned il=0;il<DS4_N_LAYER;il++)for(unsigned ex=0;ex<256;ex++)if(!seen[il][ex]) {
        list[count][0]=il;list[count++][1]=ex;
    }
    const double start=now_sec();bool loaded=false;unsigned dense=0;
    fprintf(stderr,"ds4: Asahi startup preload: dense weights then %s expert ranking (%u ranked, %u fallback entries)\n",
        path&&*path?path:"built-in Flash",ranked,count-ranked);
    /* Raw embedding/table chunks also serve subrange requests during decode. */
    ds4_asahi_seed embedding={.offset=w->token_embd->abs_offset,.bytes=w->token_embd->bytes};
    if(!ds4_asahi_preload(a,&embedding,1,true,&loaded))goto fail;
    dense+=loaded;
    for(unsigned il=0;il<DS4_N_LAYER;il++) {
        const ds4_layer_weights *l=&w->layer[il];
        const ds4_tensor *mat[]={l->hc_attn_fn,l->attn_q_a,l->attn_q_b,l->attn_kv,
            l->attn_output_a,l->attn_output_b,l->hc_ffn_fn,l->ffn_gate_inp,
            l->ffn_gate_shexp,l->ffn_up_shexp,l->ffn_down_shexp,
            l->attn_compressor_kv,l->attn_compressor_gate,l->indexer_compressor_kv,
            l->indexer_compressor_gate,l->indexer_attn_q_b,l->indexer_proj};
        for(unsigned i=0;i<sizeof(mat)/sizeof(mat[0]);i++)if(mat[i]) {
            unsigned slices=mat[i]==l->attn_output_a?8:1;
            ds4_asahi_seed r[8];for(unsigned j=0;j<slices;j++)r[j]=ag_seed_matrix(mat[i],j,slices);
            if(!ds4_asahi_preload(a,r,slices,true,&loaded))goto fail;
            dense+=loaded;
        }
        if(l->ffn_gate_tid2eid) {
            ds4_asahi_seed r={.offset=l->ffn_gate_tid2eid->abs_offset,.bytes=l->ffn_gate_tid2eid->bytes};
            if(!ds4_asahi_preload(a,&r,1,true,&loaded))goto fail;
            dense+=loaded;
        }
    }
    const ds4_tensor *head[]={w->output_hc_fn,w->output};
    for(unsigned i=0;i<2;i++) {
        ds4_asahi_seed r=ag_seed_matrix(head[i],0,1);
        if(!ds4_asahi_preload(a,&r,1,true,&loaded))goto fail;
        dense+=loaded;
    }
    if(!ds4_asahi_preload_finish(a))goto fail;
    uint64_t used,budget;unsigned slots;
    ds4_asahi_cache_usage(a,&used,&budget,&slots);
    const double dense_gib=used/1073741824.0;
    const ds4_layer_weights *first=&w->layer[0];
    const ds4_tensor *types[]={first->ffn_gate_exps,first->ffn_up_exps,first->ffn_down_exps};
    uint64_t expert_bytes=0;
    for(unsigned i=0;i<3;i++)expert_bytes+=(ag_row_bytes(types[i])*types[i]->dim[1]+16383)&~16383ull;
    unsigned target=(budget-used)/expert_bytes;
    if(target>slots/3)target=slots/3;
    if(target>count)target=count;
    if(requested&&target>requested)target=requested;
    unsigned seeded=0;
    /* Lowest selected rank first: the hottest seed starts most recent in LRU.
     * Dense ranges remain pinned; streamed experts reuse the seed buffers. */
    for(unsigned i=target;i>0;i--) {
        unsigned il=list[i-1][0],expert=list[i-1][1];
        const ds4_layer_weights *l=&w->layer[il];
        const ds4_tensor *t[]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
        ds4_asahi_seed r[3];for(unsigned j=0;j<3;j++)r[j]=ag_seed_matrix(t[j],expert,1);
        if(!ds4_asahi_preload(a,r,3,false,&loaded))goto fail;
        if(!loaded)break;
        seeded++;
        if(seeded%256==0) {
            ds4_asahi_cache_usage(a,&used,&budget,&slots);
            fprintf(stderr,"ds4: Asahi startup preload experts=%u/%u cache=%.2f/%.2f GiB\n",
                seeded,target,used/1073741824.0,budget/1073741824.0);
        }
    }
    if(!ds4_asahi_preload_finish(a))goto fail;
    ds4_asahi_cache_usage(a,&used,&budget,&slots);
    fprintf(stderr,"ds4: Asahi startup preload ready: dense=%u (%.3f GiB pinned) experts=%u/%u cache=%.3f/%.3f GiB time=%.3f s; all reads complete\n",
        dense,dense_gib,seeded,count,used/1073741824.0,budget/1073741824.0,now_sec()-start);
    free(list);return true;
fail:free(list);return false;
}

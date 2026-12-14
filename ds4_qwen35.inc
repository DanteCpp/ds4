/* Dense Qwen3.5 (4B/9B) Vulkan inference and adaptive 1..3-step MTP integration.
 * Included by ds4.c under DS4_VULKAN_BUILD && !DS4_NO_GPU so all upstream
 * binaries (ds4, ds4-server, ds4-bench, ds4-eval, ds4-agent) share one path. */

#define DS4_Q35_NLAYERS   32u
#define DS4_Q35_VOCAB     248320u
#define DS4_Q35_MAX_DRAFT 3u
/* Q8_0 KV cache: 4 KV heads x (256 int8 + 8 fp16 scales = 272 bytes) = 1088 bytes/token per K or V. */
#define DS4_Q35_KV_TOK_BYTES (4u * 68u * 4u)

static const float *session_sampling_logits(ds4_session *s, const float *raw,
                                            const int *extra_tokens, int extra_len);

typedef struct {
    const ds4_tensor *t;
    size_t offset;
    unsigned type;
} ds4_q35_weight;

typedef struct {
    ds4_q35_weight norm, post, gate, up, down, q, k, v, proj, qn, kn, alpha, beta, conv, decay, bias, gn;
    ds4_q35_weight eh, enorm, hnorm, shared_norm;
    size_t bytes;
    uint64_t base;
} ds4_q35_layer_w;

typedef struct ds4_qwen35_engine {
    ds4_q35_layer_w layers[DS4_Q35_NLAYERS + 1];
    ds4_gpu_tensor *bufs[DS4_Q35_NLAYERS + 4];
    unsigned nbufs;
    uint64_t head_gpu, emb_gpu;
    unsigned width, ff, wave, batch;
    unsigned emb_type, out_type;
    bool has_mtp;
    const ds4_tensor *final_norm;
} ds4_qwen35_engine;

typedef struct ds4_qwen35_session {
    ds4_gpu_tensor *workspace;
    uint8_t *host;
    uint64_t gpu;
    size_t used, state_bytes;
    uint64_t state[DS4_Q35_NLAYERS + 1];
    uint64_t history[DS4_Q35_NLAYERS + 1];
    uint64_t snap_state[DS4_Q35_NLAYERS][DS4_Q35_MAX_DRAFT];
    uint64_t snap_history[DS4_Q35_NLAYERS][DS4_Q35_MAX_DRAFT];
    uint64_t scores_tmp, x, norm, q, k, mix, alpha, beta, left, right;
    uint64_t last_hidden_buf, draft_x, draft_h, draft_pair, draft_ids, draft_result;
    uint64_t logits, partial, result, rows, scale;
    unsigned ctx_size, position, batch;
    /* Pending committed trunk rows whose MTP KV cache still needs catch-up. */
    unsigned pending_mtp_n;
    int pending_mtp_ids[DS4_Q35_MAX_DRAFT];
    bool last_hidden_valid;
    unsigned mtp_depth;
    uint32_t mtp_outside;
    uint64_t mtp_tried, mtp_accepted;
} ds4_qwen35_session;

static void q35_check_tensor(const ds4_model *file, const ds4_tensor *t,
                             unsigned cols, unsigned nrows, bool quant) {
    if (!t || t->ndim != (nrows ? 2u : 1u) || t->dim[0] != cols || (nrows && t->dim[1] != nrows) ||
        (quant ? (t->type != 8u && (t->type < 12u || t->type > 14u)) : t->type != 0u) ||
        t->abs_offset > file->size || t->bytes > file->size - t->abs_offset) {
        fprintf(stderr, "ds4: unsupported Qwen3.5 tensor %.*s\n",
                t ? (int)t->name.len : 6, t ? t->name.ptr : "(null)");
        exit(1);
    }
}

static size_t q35_weight_bytes(const ds4_tensor *t, bool pad_q6k) {
    return (pad_q6k && t->type == 14u) ? (t->bytes / 210u) * 224u : t->bytes;
}

static void q35_copy_weight(uint8_t *dst, const uint8_t *src, const ds4_tensor *t, bool pad_q6k) {
    if (!pad_q6k || t->type != 14u) {
        memcpy(dst, src, t->bytes);
        return;
    }
    size_t blocks = t->bytes / 210u;
    for (size_t b = 0; b < blocks; b++) {
        memcpy(dst + b * 224u, src + b * 210u, 210u);
        memset(dst + b * 224u + 210u, 0, 14u);
    }
}

static ds4_q35_weight q35_bind_w(ds4_q35_layer_w *l, const ds4_model *file, unsigned idx,
                                 const char *name, unsigned cols, unsigned nrows, bool quant) {
    const ds4_tensor *t = required_tensorf(file, name, idx);
    q35_check_tensor(file, t, cols, nrows, quant);
    bool pad = t->type == 14u;
    ds4_q35_weight w = {t, l->bytes, pad ? 15u : (unsigned)t->type};
    l->bytes += (q35_weight_bytes(t, pad) + 31u) & ~(size_t)31u;
    return w;
}

static bool ds4_qwen35_engine_init(ds4_engine *e, const ds4_engine_options *opt) {
    unsigned wave = ds4_vk_q35_init();
    if (!wave) {
        fprintf(stderr, "ds4: Qwen3.5 requires a physical Vulkan GPU with 32- or 64-lane arithmetic subgroups\n");
        return false;
    }
    ds4_qwen35_engine *qe = xcalloc(1, sizeof(*qe));
    qe->wave = wave;
    qe->width = DS4_N_EMBD;
    qe->ff = DS4_N_FF_DENSE;
    qe->batch = opt->prefill_chunk > 0 && opt->prefill_chunk <= 256 ? opt->prefill_chunk : ds4_vk_q35_default_batch();
    if (qe->batch > 256u) qe->batch = 256u;
    e->prefill_chunk = qe->batch;

    const bool has_ext_mtp = opt->mtp_path && opt->mtp_path[0];
    const bool has_int_mtp = tensor_by_namef(&e->model, "blk.%u.nextn.eh_proj.weight", DS4_Q35_NLAYERS) != NULL;
    if (has_ext_mtp) {
        model_open(&e->mtp_model, opt->mtp_path, false, false);
        qe->has_mtp = true;
        e->glm_mtp = true;
    } else if (opt->glm_mtp && has_int_mtp) {
        qe->has_mtp = true;
    } else if (opt->glm_mtp) {
        fprintf(stderr, "ds4: --mtp on dense Qwen3.5 requires --mtp-model FILE (this GGUF has no embedded NextN block)\n");
        free(qe);
        return false;
    }

    const ds4_tensor *embedding = required_tensor(&e->model, "token_embd.weight");
    const ds4_tensor *output = model_find_tensor(&e->model, "output.weight");
    if (!output) output = embedding;
    qe->final_norm = required_tensor(&e->model, "output_norm.weight");
    q35_check_tensor(&e->model, embedding, qe->width, DS4_Q35_VOCAB, true);
    q35_check_tensor(&e->model, output, qe->width, DS4_Q35_VOCAB, true);
    q35_check_tensor(&e->model, qe->final_norm, qe->width, 0, false);

    const ds4_model *mtp_src = has_ext_mtp ? &e->mtp_model : &e->model;
    const unsigned n_layers = DS4_Q35_NLAYERS + (qe->has_mtp ? 1u : 0u);
    for (unsigned i = 0; i < n_layers; i++) {
        ds4_q35_layer_w *l = &qe->layers[i];
        const ds4_model *src = i == DS4_Q35_NLAYERS ? mtp_src : &e->model;
#define Q35W(nm, c, r) q35_bind_w(l, src, i, "blk.%u." nm ".weight", c, r, true)
#define Q35F(nm, c)    q35_bind_w(l, src, i, "blk.%u." nm, c, 0, false)
        l->norm = Q35F("attn_norm.weight", qe->width);
        l->post = Q35F("post_attention_norm.weight", qe->width);
        l->gate = Q35W("ffn_gate", qe->width, qe->ff);
        l->up = Q35W("ffn_up", qe->width, qe->ff);
        l->down = Q35W("ffn_down", qe->ff, qe->width);
        if (i == DS4_Q35_NLAYERS || i % 4u == 3u) {
            l->q = Q35W("attn_q", qe->width, 8192u);
            l->k = Q35W("attn_k", qe->width, 1024u);
            l->v = Q35W("attn_v", qe->width, 1024u);
            l->qn = Q35F("attn_q_norm.weight", 256u);
            l->kn = Q35F("attn_k_norm.weight", 256u);
            l->proj = Q35W("attn_output", 4096u, qe->width);
        } else {
            l->q = Q35W("attn_qkv", qe->width, 8192u);
            l->k = Q35W("attn_gate", qe->width, 4096u);
            l->alpha = Q35W("ssm_alpha", qe->width, 32u);
            l->beta = Q35W("ssm_beta", qe->width, 32u);
            l->conv = q35_bind_w(l, src, i, "blk.%u.ssm_conv1d.weight", 4u, 8192u, false);
            l->decay = Q35F("ssm_a", 32u);
            l->bias = Q35F("ssm_dt.bias", 32u);
            l->gn = Q35F("ssm_norm.weight", 128u);
            l->proj = Q35W("ssm_out", 4096u, qe->width);
        }
        if (i == DS4_Q35_NLAYERS) {
            l->eh = Q35W("nextn.eh_proj", 2u * qe->width, qe->width);
            l->enorm = Q35F("nextn.enorm.weight", qe->width);
            l->hnorm = Q35F("nextn.hnorm.weight", qe->width);
            l->shared_norm = Q35F("nextn.shared_head_norm.weight", qe->width);
        }
#undef Q35W
#undef Q35F
        ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc(l->bytes);
        if (!buf) {
            fprintf(stderr, "ds4: Qwen3.5 Vulkan weight allocation failed at layer %u\n", i);
            e->qwen35 = qe;
            return false;
        }
        qe->bufs[qe->nbufs++] = buf;
        uint8_t *dst = ds4_gpu_tensor_contents(buf);
        const ds4_q35_weight ws[] = {
            l->norm, l->post, l->gate, l->up, l->down, l->q, l->k, l->v, l->proj,
            l->qn, l->kn, l->alpha, l->beta, l->conv, l->decay, l->bias, l->gn,
            l->eh, l->enorm, l->hnorm, l->shared_norm
        };
        for (size_t j = 0; j < sizeof ws / sizeof *ws; j++) {
            if (ws[j].t)
                q35_copy_weight(dst + ws[j].offset, tensor_data(src, ws[j].t), ws[j].t, ws[j].type == 15u);
        }
        l->base = ds4_vk_q35_address(buf);
    }

    bool pad_out = output->type == 14u;
    qe->out_type = pad_out ? 15u : (unsigned)output->type;
    ds4_gpu_tensor *head_t = ds4_gpu_tensor_alloc(q35_weight_bytes(output, pad_out));
    if (!head_t) {
        fprintf(stderr, "ds4: Qwen3.5 Vulkan output head allocation failed\n");
        e->qwen35 = qe;
        return false;
    }
    qe->bufs[qe->nbufs++] = head_t;
    q35_copy_weight(ds4_gpu_tensor_contents(head_t), tensor_data(&e->model, output), output, pad_out);
    qe->head_gpu = ds4_vk_q35_address(head_t);
    qe->emb_gpu = qe->head_gpu;
    qe->emb_type = qe->out_type;
    if (embedding != output) {
        bool pad_emb = embedding->type == 14u;
        qe->emb_type = pad_emb ? 15u : (unsigned)embedding->type;
        ds4_gpu_tensor *emb_t = ds4_gpu_tensor_alloc(q35_weight_bytes(embedding, pad_emb));
        if (!emb_t) {
            fprintf(stderr, "ds4: Qwen3.5 Vulkan embedding allocation failed\n");
            e->qwen35 = qe;
            return false;
        }
        qe->bufs[qe->nbufs++] = emb_t;
        q35_copy_weight(ds4_gpu_tensor_contents(emb_t), tensor_data(&e->model, embedding), embedding, pad_emb);
        qe->emb_gpu = ds4_vk_q35_address(emb_t);
    }

    size_t weight_total = 0;
    for (unsigned i = 0; i < qe->nbufs; i++) weight_total += ds4_gpu_tensor_bytes(qe->bufs[i]);
    fprintf(stderr, "ds4: Qwen3.5 %s Vulkan resident: %.1f MiB weights%s (batch %u, wave %u)\n",
            qe->width == 2560u ? "4B" : "9B", weight_total / 1048576.0,
            qe->has_mtp ? " + adaptive MTP" : "", qe->batch, qe->wave);
#ifdef MADV_DONTNEED
    if (has_ext_mtp && e->mtp_model.map) madvise((void *)e->mtp_model.map, e->mtp_model.size, MADV_DONTNEED);
    if (e->model.map) madvise((void *)e->model.map, e->model.size, MADV_DONTNEED);
#endif
    e->qwen35 = qe;
    e->metal_ready = true;
    e->mtp_ready = qe->has_mtp;
    e->mtp_draft_tokens = qe->has_mtp ? (int)(DS4_Q35_MAX_DRAFT + 1u) : 1;
    return true;
}

static void ds4_qwen35_engine_free(ds4_engine *e) {
    if (!e || !e->qwen35) return;
    ds4_qwen35_engine *qe = e->qwen35;
    for (unsigned i = 0; i < qe->nbufs; i++)
        ds4_gpu_tensor_free(qe->bufs[i]);
    free(qe);
    e->qwen35 = NULL;
}

static uint64_t q35_reserve(ds4_qwen35_session *qs, size_t bytes) {
    size_t off = qs->used;
    qs->used += (bytes + 255u) & ~(size_t)255u;
    if (qs->used > ds4_gpu_tensor_bytes(qs->workspace)) ds4_die("Qwen3.5 workspace exhausted");
    return qs->gpu + off;
}

static void *q35_mapped(ds4_qwen35_session *qs, uint64_t a) {
    return qs->host + (a - qs->gpu);
}

static bool ds4_qwen35_session_alloc(ds4_session *s, int ctx_size) {
    ds4_qwen35_engine *qe = s->engine->qwen35;
    if (!qe || ctx_size <= 0 || ctx_size > 131072) return false;
    ds4_qwen35_session *qs = xcalloc(1, sizeof(*qs));
    qs->ctx_size = (unsigned)ctx_size;
    qs->batch = qe->batch;
    qs->mtp_depth = 1u;
    const unsigned cap = qs->batch < (DS4_Q35_MAX_DRAFT + 1u) ? (DS4_Q35_MAX_DRAFT + 1u) : qs->batch;
    const size_t align = 256u;
#define Q35A(sz) (((size_t)(sz) + align - 1u) & ~(align - 1u))
    size_t need = 0;
    const size_t gdn_state_sz = Q35A(32u * 128u * 128u * 4u) + Q35A(3u * 8192u * 4u);
    need += 24u * gdn_state_sz * (qe->has_mtp ? (1u + DS4_Q35_MAX_DRAFT) : 1u);
    need += (8u + (qe->has_mtp ? 1u : 0u)) * 2u * Q35A((size_t)qs->ctx_size * DS4_Q35_KV_TOK_BYTES);
    size_t scratch = 0;
    if (qe->wave == 64u && !getenv("DS4_Q35_ONLINE"))
        scratch = (size_t)(DS4_Q35_MAX_DRAFT + 1u) * 16u * ((qs->ctx_size + 63u) / 64u) * 65u * 16u;
    if (scratch) need += Q35A(scratch);
    need += Q35A((size_t)cap * qe->width * 4u) * 2u;       /* x, norm */
    need += Q35A((size_t)cap * 8192u * 4u);                /* q */
    need += Q35A((size_t)cap * 4096u * 4u) * 2u;           /* k, mix */
    need += Q35A((size_t)cap * 32u * 4u) * 2u;             /* alpha, beta */
    need += Q35A((size_t)cap * qe->ff * 4u) * 2u;          /* left, right */
    need += Q35A((size_t)(DS4_Q35_MAX_DRAFT + 1u) * qe->width * 4u); /* last_hidden_buf */
    if (qe->has_mtp) {
        need += Q35A((size_t)cap * qe->width * 4u);        /* draft_x */
        need += Q35A((size_t)qe->width * 4u);              /* draft_h */
        need += Q35A((size_t)cap * qe->width * 8u);        /* draft_pair */
        need += Q35A((size_t)cap * 4u);                    /* draft_ids */
        need += Q35A(DS4_Q35_MAX_DRAFT * sizeof(uint32_t));/* draft_result */
    }
    need += Q35A((size_t)(qe->has_mtp ? DS4_Q35_MAX_DRAFT + 1u : 1u) * DS4_Q35_VOCAB * 4u);
    need += Q35A(DS4_Q35_ARGMAX_GROUPS * sizeof(uint32_t));
    need += Q35A((DS4_Q35_MAX_DRAFT + 1u) * sizeof(uint32_t));
    need += Q35A((size_t)cap * sizeof(uint32_t));
    need += Q35A((size_t)qe->width * 4u);
    need += 1024u * 1024u;
#undef Q35A

    qs->workspace = ds4_gpu_tensor_alloc(need);
    if (!qs->workspace) {
        fprintf(stderr, "ds4: Qwen3.5 session workspace allocation failed (%.1f MiB for ctx=%u)\n",
                need / 1048576.0, qs->ctx_size);
        free(qs);
        return false;
    }
    qs->host = ds4_gpu_tensor_contents(qs->workspace);
    qs->gpu = ds4_vk_q35_address(qs->workspace);

    for (unsigned i = 0; i < DS4_Q35_NLAYERS; i++) {
        if (i % 4u == 3u) continue;
        qs->state[i] = q35_reserve(qs, 32u * 128u * 128u * 4u);
        qs->history[i] = q35_reserve(qs, 3u * 8192u * 4u);
        if (qe->has_mtp) {
            for (unsigned d = 0; d < DS4_Q35_MAX_DRAFT; d++) {
                qs->snap_state[i][d] = q35_reserve(qs, 32u * 128u * 128u * 4u);
                qs->snap_history[i][d] = q35_reserve(qs, 3u * 8192u * 4u);
            }
        }
    }
    qs->state_bytes = qs->used;
    for (unsigned i = 0; i < DS4_Q35_NLAYERS + (qe->has_mtp ? 1u : 0u); i++) {
        if (i != DS4_Q35_NLAYERS && i % 4u != 3u) continue;
        qs->state[i] = q35_reserve(qs, (size_t)qs->ctx_size * DS4_Q35_KV_TOK_BYTES);
        qs->history[i] = q35_reserve(qs, (size_t)qs->ctx_size * DS4_Q35_KV_TOK_BYTES);
    }
    if (scratch) qs->scores_tmp = q35_reserve(qs, scratch);
    qs->x = q35_reserve(qs, (size_t)cap * qe->width * 4u);
    qs->norm = q35_reserve(qs, (size_t)cap * qe->width * 4u);
    qs->q = q35_reserve(qs, (size_t)cap * 8192u * 4u);
    qs->k = q35_reserve(qs, (size_t)cap * 4096u * 4u);
    qs->mix = q35_reserve(qs, (size_t)cap * 4096u * 4u);
    qs->alpha = q35_reserve(qs, (size_t)cap * 32u * 4u);
    qs->beta = q35_reserve(qs, (size_t)cap * 32u * 4u);
    qs->left = q35_reserve(qs, (size_t)cap * qe->ff * 4u);
    qs->right = q35_reserve(qs, (size_t)cap * qe->ff * 4u);
    qs->last_hidden_buf = q35_reserve(qs, (size_t)(DS4_Q35_MAX_DRAFT + 1u) * qe->width * 4u);
    if (qe->has_mtp) {
        qs->draft_x = q35_reserve(qs, (size_t)cap * qe->width * 4u);
        qs->draft_h = q35_reserve(qs, (size_t)qe->width * 4u);
        qs->draft_pair = q35_reserve(qs, (size_t)cap * qe->width * 8u);
        qs->draft_ids = q35_reserve(qs, (size_t)cap * 4u);
        qs->draft_result = q35_reserve(qs, DS4_Q35_MAX_DRAFT * sizeof(uint32_t));
    }
    qs->logits = q35_reserve(qs, (size_t)(qe->has_mtp ? DS4_Q35_MAX_DRAFT + 1u : 1u) * DS4_Q35_VOCAB * 4u);
    qs->partial = q35_reserve(qs, DS4_Q35_ARGMAX_GROUPS * sizeof(uint32_t));
    qs->result = q35_reserve(qs, (DS4_Q35_MAX_DRAFT + 1u) * sizeof(uint32_t));
    qs->rows = q35_reserve(qs, (size_t)cap * sizeof(uint32_t));
    qs->scale = q35_reserve(qs, (size_t)qe->width * 4u);
    memcpy(q35_mapped(qs, qs->scale), tensor_data(&s->engine->model, qe->final_norm), (size_t)qe->width * 4u);

    fprintf(stderr, "ds4: Qwen3.5 session workspace: %.1f MiB (ctx %u, Q8_0 KV)\n",
            ds4_gpu_tensor_bytes(qs->workspace) / 1048576.0, qs->ctx_size);
    s->qwen35 = qs;
    s->prefill_cap = qs->batch;
    s->logits = xmalloc((size_t)DS4_Q35_VOCAB * sizeof(float));
    s->sample_probs = xmalloc((size_t)DS4_Q35_VOCAB * sizeof(float));
    return true;
}

static void ds4_qwen35_session_free(ds4_session *s) {
    if (!s || !s->qwen35) return;
    ds4_gpu_tensor_free(s->qwen35->workspace);
    free(s->qwen35);
    s->qwen35 = NULL;
}

static void q35_mat_run(const ds4_q35_layer_w *l, ds4_q35_weight w, uint64_t src, uint64_t dst,
                        unsigned n, bool add, int no_barrier) {
    ds4_vk_q35_mat_dispatch((ds4_vk_q35_mat){
        l->base + w.offset, src, dst, (uint32_t)w.t->dim[0], (uint32_t)w.t->dim[1], n, add ? 1u : 0u, 0
    }, w.type, no_barrier);
}

static void q35_layer_step(ds4_qwen35_engine *qe, ds4_qwen35_session *qs, unsigned i,
                           unsigned n, uint64_t x_addr, unsigned pos, bool verify) {
    const ds4_q35_layer_w *l = &qe->layers[i];
    ds4_vk_q35_op_dispatch(DS4_Q35_RMS, (ds4_vk_q35_op){x_addr, l->base + l->norm.offset, qs->norm, 0, qe->width, 0, n}, 1, 0);
    q35_mat_run(l, l->q, qs->norm, qs->q, n, false, 0);
    q35_mat_run(l, l->k, qs->norm, qs->k, n, false, 1);
    if (i == DS4_Q35_NLAYERS || i % 4u == 3u) {
        q35_mat_run(l, l->v, qs->norm, qs->mix, n, false, 1);
        ds4_vk_q35_op_dispatch(DS4_Q35_QUERY, (ds4_vk_q35_op){qs->q, l->base + l->qn.offset, qs->q, 0, 256, pos, n}, 16, 0);
        ds4_vk_q35_op_dispatch(DS4_Q35_KEY, (ds4_vk_q35_op){qs->k, l->base + l->kn.offset, qs->state[i], 0, 256, pos, n}, 4, 1);
        ds4_vk_q35_op_dispatch(DS4_Q35_V_PACK, (ds4_vk_q35_op){qs->mix, 0, qs->history[i], 0, 256, pos, n}, 4, 1);
        ds4_vk_q35_attention((ds4_vk_q35_op){qs->q, qs->state[i], qs->mix, qs->history[i], 256, pos, n}, qs->scores_tmp);
    } else {
        q35_mat_run(l, l->alpha, qs->norm, qs->alpha, n, false, 1);
        q35_mat_run(l, l->beta, qs->norm, qs->beta, n, false, 1);
        if (verify) {
            for (unsigned s = 0; s + 1u < n; s++) {
                ds4_vk_q35_op cop = {qs->q, qs->history[i], qs->snap_history[i][s], 0, 8192, s, 1};
                ds4_vk_q35_op_dispatch(DS4_Q35_CONV_SNAPSHOT, cop, 8192u / (4u * qe->wave), s > 0 ? 1 : 0);
            }
        }
        ds4_vk_q35_gdn_dispatch((ds4_vk_q35_gdn){
            .x = qs->q, .state = qs->history[i], .a = l->base + l->conv.offset,
            .tokens = n, .hk = 1, .dim = 8192, .kernel = 4
        }, 64, 1);
        ds4_vk_q35_gdn_dispatch((ds4_vk_q35_gdn){
            .x = qs->q, .state = l->base + l->decay.offset, .a = qs->alpha, .b = qs->beta,
            .y = l->base + l->bias.offset, .mode = 1, .tokens = n, .hk = 16, .hv = 32, .dim = 128
        }, 32, n);
        ds4_vk_q35_scan_dispatch((ds4_vk_q35_scan){
            qs->q, qs->state[i], qs->alpha, qs->beta, qs->mix,
            verify && n > 1u ? qs->snap_state[i][0] : 0,
            verify && n > 2u ? qs->snap_state[i][1] : 0,
            verify && n > 3u ? qs->snap_state[i][2] : 0, n
        });
        ds4_vk_q35_op_dispatch(DS4_Q35_GATE, (ds4_vk_q35_op){qs->mix, l->base + l->gn.offset, qs->mix, qs->k, 128, 0, n}, 32, 0);
    }
    q35_mat_run(l, l->proj, qs->mix, x_addr, n, true, 0);
    ds4_vk_q35_op_dispatch(DS4_Q35_RMS, (ds4_vk_q35_op){x_addr, l->base + l->post.offset, qs->norm, 0, qe->width, 0, n}, 1, 0);
    if (l->gate.type != l->up.type ||
        !ds4_vk_q35_swiglu_mat((ds4_vk_q35_mat){
            l->base + l->gate.offset, qs->norm, qs->left,
            (uint32_t)l->gate.t->dim[0], (uint32_t)l->gate.t->dim[1],
            n, 0, l->base + l->up.offset
        }, l->gate.type)) {
        q35_mat_run(l, l->gate, qs->norm, qs->left, n, false, 0);
        q35_mat_run(l, l->up, qs->norm, qs->right, n, false, 1);
        ds4_vk_q35_op_dispatch(DS4_Q35_SWIGLU, (ds4_vk_q35_op){qs->left, qs->right, qs->left, 0, qe->ff, 0, n},
                               qe->ff / (4u * qe->wave), 0);
    }
    q35_mat_run(l, l->down, qs->left, x_addr, n, true, 0);
}

static void q35_mtp_step(ds4_qwen35_engine *qe, ds4_qwen35_session *qs,
                         uint64_t hidden, uint64_t tokens, uint64_t dst_x,
                         unsigned pos, unsigned n, unsigned vocab,
                         uint64_t out_id, uint64_t out_gather) {
    const ds4_q35_layer_w *l = &qe->layers[DS4_Q35_NLAYERS];
    ds4_vk_q35_mat_dispatch((ds4_vk_q35_mat){qe->emb_gpu, 0, dst_x, qe->width, n, 1, 0, tokens}, qe->emb_type, 0);
    ds4_vk_q35_op_dispatch(DS4_Q35_RMS_PAIR, (ds4_vk_q35_op){dst_x, l->base + l->enorm.offset, qs->draft_pair, 0, qe->width, 0, n}, 1, 0);
    ds4_vk_q35_op_dispatch(DS4_Q35_RMS_PAIR, (ds4_vk_q35_op){hidden, l->base + l->hnorm.offset, qs->draft_pair + (uint64_t)qe->width * 4u, 0, qe->width, 0, n}, 1, 1);
    q35_mat_run(l, l->eh, qs->draft_pair, dst_x, n, false, 0);
    q35_layer_step(qe, qs, DS4_Q35_NLAYERS, n, dst_x, pos, false);
    if (!vocab) return;
    ds4_vk_q35_op_dispatch(DS4_Q35_RMS, (ds4_vk_q35_op){
        dst_x + (uint64_t)(n - 1u) * qe->width * 4u, l->base + l->shared_norm.offset,
        qs->norm, 0, qe->width, 0, 1
    }, 1, 0);
    ds4_vk_q35_mat_dispatch((ds4_vk_q35_mat){qe->head_gpu, qs->norm, qs->logits, qe->width, vocab, 1, 0, 0}, qe->out_type, 0);
    ds4_vk_q35_select(qs->logits, qs->partial, out_id, vocab, out_gather);
}

static void q35_rollback_to(ds4_qwen35_session *qs, unsigned keep, unsigned rollback_steps) {
    qs->position -= rollback_steps;
    for (unsigned i = 0; i < DS4_Q35_NLAYERS; i++) {
        if (i % 4u == 3u) continue;
        uint64_t st = qs->state[i], hist = qs->history[i];
        qs->state[i] = qs->snap_state[i][keep];
        qs->history[i] = qs->snap_history[i][keep];
        qs->snap_state[i][keep] = st;
        qs->snap_history[i][keep] = hist;
    }
}

static bool q35_forward_chunk(ds4_qwen35_engine *qe, ds4_qwen35_session *qs,
                              const int *ids, unsigned n, bool predict, bool prefill,
                              bool open_cmd) {
    bool verify = !prefill && n >= 2u;
    uint32_t *row_ids = q35_mapped(qs, qs->rows);
    for (unsigned t = 0; t < (verify ? 1u : n); t++) {
        if ((unsigned)ids[t] >= DS4_Q35_VOCAB) return false;
        row_ids[t] = (uint32_t)ids[t];
    }
    if (open_cmd && !ds4_gpu_begin_commands()) return false;
    ds4_vk_q35_mat_dispatch((ds4_vk_q35_mat){qe->emb_gpu, 0, qs->x, qe->width, n, 1, 0, qs->rows}, qe->emb_type, 0);
    for (unsigned i = 0; i < DS4_Q35_NLAYERS; i++)
        q35_layer_step(qe, qs, i, n, qs->x, qs->position, verify);
    if (qe->has_mtp && prefill && n > 1u) {
        /* Shift pairs (x[0..n-2], ids[1..n-1]) into MTP KV at position..position+n-2. */
        unsigned shifted = n - 1u;
        uint32_t *dids = q35_mapped(qs, qs->draft_ids);
        for (unsigned j = 0; j < shifted; j++) {
            if ((unsigned)ids[j + 1u] >= DS4_Q35_VOCAB) return false;
            dids[j] = (uint32_t)ids[j + 1u];
        }
        q35_mtp_step(qe, qs, qs->x, qs->draft_ids, qs->draft_x, qs->position, shifted, 0, 0, 0);
    }
    qs->position += n;
    if (predict) {
        unsigned outputs = verify ? n : 1u;
        ds4_vk_q35_op_dispatch(DS4_Q35_RMS, (ds4_vk_q35_op){
            qs->x + (uint64_t)(n - outputs) * qe->width * 4u, qs->scale, qs->norm, 0, qe->width, 0, outputs
        }, 1, 0);
        ds4_vk_q35_mat_dispatch((ds4_vk_q35_mat){qe->head_gpu, qs->norm, qs->logits, qe->width, DS4_Q35_VOCAB, outputs, 0, 0},
                                qe->out_type, 0);
        for (unsigned j = 0; j < outputs; j++)
            ds4_vk_q35_select(qs->logits + (uint64_t)j * DS4_Q35_VOCAB * 4u,
                              qs->partial, qs->result + (uint64_t)j * 4u, DS4_Q35_VOCAB, 0);
    }
    return ds4_gpu_end_commands();
}

static bool q35_flush_mtp_boundary(ds4_qwen35_engine *qe, ds4_qwen35_session *qs, int next_tok,
                                   unsigned vocab, uint64_t out_id, uint64_t out_gather,
                                   bool submit) {
    unsigned n_catch = qs->pending_mtp_n + 1u;
    uint32_t *dids = q35_mapped(qs, qs->draft_ids);
    for (unsigned j = 0; j < qs->pending_mtp_n; j++) dids[j] = (uint32_t)qs->pending_mtp_ids[j];
    dids[qs->pending_mtp_n] = (uint32_t)next_tok;
    if (submit && !ds4_gpu_begin_commands()) return false;
    q35_mtp_step(qe, qs, qs->last_hidden_buf, qs->draft_ids, qs->draft_x,
                 qs->position - n_catch, n_catch, vocab, out_id, out_gather);
    if (submit && !ds4_gpu_end_commands()) return false;
    return true;
}

static void ds4_qwen35_session_invalidate(ds4_session *s) {
    if (!s || !s->qwen35) return;
    s->qwen35->position = 0;
    s->qwen35->pending_mtp_n = 0;
    s->qwen35->last_hidden_valid = false;
}

static int ds4_qwen35_session_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    ds4_qwen35_engine *qe = s->engine->qwen35;
    ds4_qwen35_session *qs = s->qwen35;
    if (!prompt || prompt->len <= 0) {
        payload_set_err(err, errlen, "empty prompt");
        return 1;
    }
    if ((unsigned)prompt->len > qs->ctx_size) {
        snprintf(err, errlen, "prompt length %d exceeds context %u", prompt->len, qs->ctx_size);
        return 1;
    }
    int common = 0;
    if (s->checkpoint_valid && qs->position == (unsigned)s->checkpoint.len) {
        common = ds4_session_common_prefix(s, prompt);
    }
    if (common == prompt->len && common == (int)qs->position && common > 0) {
        return 0;
    }
    if (common < (int)qs->position || !s->checkpoint_valid) {
        qs->position = 0;
        qs->pending_mtp_n = 0;
        qs->last_hidden_valid = false;
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        if (!ds4_gpu_tensor_fill_f32(qs->workspace, 0.f, qs->state_bytes / 4u)) {
            payload_set_err(err, errlen, "failed to clear Qwen3.5 recurrent state");
            return 1;
        }
        common = 0;
    }

    const int total = prompt->len - common;
    int done = 0;
    while (qs->position < (unsigned)prompt->len) {
        if (s->cancel && s->cancel(s->cancel_ud)) {
            s->checkpoint_valid = false;
            return DS4_SESSION_SYNC_INTERRUPTED;
        }
        unsigned n = (unsigned)prompt->len - qs->position;
        if (n > qs->batch) n = qs->batch;
        bool is_last = qs->position + n == (unsigned)prompt->len;
        /* Pair the prior chunk/prefix boundary hidden state with the first token of this chunk. */
        if (qe->has_mtp && qs->last_hidden_valid && qs->position > 0u) {
            if (!q35_flush_mtp_boundary(qe, qs, prompt->v[qs->position], 0, 0, 0, true)) {
                payload_set_err(err, errlen, "Qwen3.5 MTP boundary catch-up failed");
                s->checkpoint_valid = false;
                return 1;
            }
            qs->pending_mtp_n = 0;
        }
        if (!q35_forward_chunk(qe, qs, prompt->v + qs->position, n, is_last, true, true)) {
            payload_set_err(err, errlen, "Qwen3.5 prefill dispatch failed");
            s->checkpoint_valid = false;
            return 1;
        }
        memcpy(q35_mapped(qs, qs->last_hidden_buf),
               q35_mapped(qs, qs->x + (uint64_t)(n - 1u) * qe->width * 4u),
               (size_t)qe->width * 4u);
        qs->last_hidden_valid = true;
        qs->pending_mtp_n = 0;
        done += (int)n;
        ds4_session_report_progress(s, "prefill", done, total);
    }

    memcpy(s->logits, q35_mapped(qs, qs->logits), (size_t)DS4_Q35_VOCAB * sizeof(float));
    s->checkpoint.len = 0;
    for (int i = 0; i < prompt->len; i++) token_vec_push(&s->checkpoint, prompt->v[i]);
    s->checkpoint_valid = true;
    return 0;
}

static int ds4_qwen35_session_eval(ds4_session *s, int token, char *err, size_t errlen) {
    ds4_qwen35_engine *qe = s->engine->qwen35;
    ds4_qwen35_session *qs = s->qwen35;
    if (!s->checkpoint_valid || qs->position != (unsigned)s->checkpoint.len) {
        payload_set_err(err, errlen, "Qwen3.5 eval requires synchronized checkpoint");
        return 1;
    }
    if (qs->position + 1u > qs->ctx_size) {
        payload_set_err(err, errlen, "Qwen3.5 context exhausted");
        return 1;
    }
    if (qe->has_mtp && qs->last_hidden_valid && qs->position > 0u) {
        if (!ds4_gpu_begin_commands()) {
            payload_set_err(err, errlen, "cannot start Qwen3.5 decode batch");
            return 1;
        }
        q35_flush_mtp_boundary(qe, qs, token, 0, 0, 0, false);
        qs->pending_mtp_n = 0;
        if (!q35_forward_chunk(qe, qs, &token, 1u, true, false, false)) {
            payload_set_err(err, errlen, "Qwen3.5 decode failed");
            s->checkpoint_valid = false;
            return 1;
        }
    } else {
        if (!q35_forward_chunk(qe, qs, &token, 1u, true, false, true)) {
            payload_set_err(err, errlen, "Qwen3.5 decode failed");
            s->checkpoint_valid = false;
            return 1;
        }
    }
    memcpy(q35_mapped(qs, qs->last_hidden_buf), q35_mapped(qs, qs->x), (size_t)qe->width * 4u);
    qs->last_hidden_valid = true;
    qs->pending_mtp_n = 0;
    memcpy(s->logits, q35_mapped(qs, qs->logits), (size_t)DS4_Q35_VOCAB * sizeof(float));
    token_vec_push(&s->checkpoint, token);
    qs->mtp_outside = (qs->mtp_outside << 1) | ((unsigned)token >= 32768u);
    return 0;
}

static int ds4_qwen35_session_spec_cycle(
        ds4_session *s, int first_token, int max_tokens, int eos_token,
        bool ignore_eos, ds4_think_mode think_mode,
        float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
        int *accepted, int accepted_cap, char *err, size_t errlen) {
    ds4_qwen35_engine *qe = s->engine->qwen35;
    ds4_qwen35_session *qs = s->qwen35;
    if (!s->checkpoint_valid || qs->position != (unsigned)s->checkpoint.len) {
        payload_set_err(err, errlen, "Qwen3.5 speculative decode requires synchronized checkpoint");
        return -1;
    }
    if (accepted_cap > max_tokens) accepted_cap = max_tokens;
    unsigned avail_ctx = qs->ctx_size > qs->position ? qs->ctx_size - qs->position : 0u;
    if (!qe->has_mtp || !qs->last_hidden_valid || qs->position == 0u ||
        accepted_cap < 2 || avail_ctx < 2u ||
        (!ignore_eos && first_token == eos_token)) {
        if (ds4_qwen35_session_eval(s, first_token, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }

    unsigned d = qs->mtp_depth;
    if (d < 1u) d = 1u;
    if (d > DS4_Q35_MAX_DRAFT) d = DS4_Q35_MAX_DRAFT;
    if (d > (unsigned)(accepted_cap - 1)) d = (unsigned)(accepted_cap - 1);
    if (d > avail_ctx - 1u) d = avail_ctx - 1u;

    qs->mtp_outside = (qs->mtp_outside << 1) | ((unsigned)first_token >= 32768u);
    unsigned vocab = __builtin_popcount(qs->mtp_outside) >= 12 ? DS4_Q35_VOCAB : 32768u;
    if (!ds4_gpu_begin_commands()) {
        payload_set_err(err, errlen, "cannot start Qwen3.5 MTP batch");
        return -1;
    }
    unsigned n_catch = qs->pending_mtp_n + 1u;
    q35_flush_mtp_boundary(qe, qs, first_token, vocab, qs->draft_result, qs->rows + 4u, false);
    uint64_t h_cur = qs->draft_x + (uint64_t)(n_catch - 1u) * qe->width * 4u;
    for (unsigned step = 1u; step < d; step++) {
        uint64_t dst_x = (step & 1u) ? qs->draft_h : qs->draft_x;
        q35_mtp_step(qe, qs, h_cur, qs->draft_result + (uint64_t)(step - 1u) * 4u,
                     dst_x, qs->position + step - 1u, 1u, vocab,
                     qs->draft_result + (uint64_t)step * 4u,
                     qs->rows + (uint64_t)(step + 1u) * 4u);
        h_cur = dst_x;
    }
    if (!q35_forward_chunk(qe, qs, &first_token, d + 1u, true, false, false)) {
        payload_set_err(err, errlen, "Qwen3.5 MTP verify failed");
        s->checkpoint_valid = false;
        return -1;
    }

    const uint32_t *winners = q35_mapped(qs, qs->result);
    const uint32_t *drafts = q35_mapped(qs, qs->draft_result);
    const float *all_logits = q35_mapped(qs, qs->logits);
    accepted[0] = first_token;
    unsigned acc_k = 0;
    for (unsigned step = 0; step < d; step++) {
        int cand = (int)drafts[step];
        if ((unsigned)cand >= vocab) {
            payload_set_err(err, errlen, "invalid Qwen3.5 MTP draft token");
            s->checkpoint_valid = false;
            return -1;
        }
        const float *row_logits = all_logits + (size_t)step * DS4_Q35_VOCAB;
        bool match = false;
        if (temperature <= 0.0f) {
            if (s->presence_penalty == 0.0f && !ignore_eos) {
                match = ((int)winners[step] == cand);
            } else {
                const float *adj = session_sampling_logits(s, row_logits, accepted, (int)(step + 1u));
                int best = 0;
                if (ignore_eos) {
                    float best_v = -INFINITY;
                    for (unsigned vi = 0; vi < DS4_Q35_VOCAB; vi++) {
                        if (ds4_token_is_stop_for_think_mode(s->engine, (int)vi, think_mode)) continue;
                        if (adj[vi] > best_v) { best_v = adj[vi]; best = (int)vi; }
                    }
                } else {
                    best = sample_argmax(adj, DS4_Q35_VOCAB);
                }
                match = (best == cand);
            }
        } else {
            const float *adj = session_sampling_logits(s, row_logits, accepted, (int)(step + 1u));
            uint64_t after = rng ? *rng : 0;
            int sampled = sample_top_p_min_p(adj, DS4_Q35_VOCAB, temperature, top_k, top_p, min_p,
                                             &after, s->sample_probs);
            if (sampled == cand) {
                if (rng) *rng = after;
                match = true;
            }
        }
        if (!match) break;
        accepted[step + 1u] = cand;
        qs->mtp_outside = (qs->mtp_outside << 1) | ((unsigned)cand >= 32768u);
        acc_k++;
        if (!ignore_eos && (cand == eos_token || ds4_token_is_stop_for_think_mode(s->engine, cand, think_mode)))
            break;
    }

    qs->mtp_tried += d;
    qs->mtp_accepted += acc_k;
    if (acc_k < d) q35_rollback_to(qs, acc_k, d - acc_k);
    if (acc_k == d && qs->mtp_depth < DS4_Q35_MAX_DRAFT) qs->mtp_depth++;
    else if (acc_k < d && qs->mtp_depth > 1u) qs->mtp_depth--;

    memcpy(s->logits, all_logits + (size_t)acc_k * DS4_Q35_VOCAB, (size_t)DS4_Q35_VOCAB * sizeof(float));
    /* Save the acc_k + 1 committed trunk hidden states so the next MTP call overwrites
     * speculative MTP KV rows with true trunk hidden states. */
    memcpy(q35_mapped(qs, qs->last_hidden_buf), q35_mapped(qs, qs->x),
           (size_t)(acc_k + 1u) * qe->width * 4u);
    qs->pending_mtp_n = acc_k;
    for (unsigned j = 0; j < acc_k; j++) qs->pending_mtp_ids[j] = accepted[j + 1u];
    qs->last_hidden_valid = true;

    for (unsigned j = 0; j <= acc_k; j++) token_vec_push(&s->checkpoint, accepted[j]);
    return (int)(acc_k + 1u);
}

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t width;
    uint32_t position;
    uint32_t has_mtp;
    uint32_t pending_mtp_n;
    int32_t pending_mtp_ids[DS4_Q35_MAX_DRAFT];
    uint32_t mtp_depth;
    uint32_t mtp_outside;
} ds4_q35_payload_hdr;

static int ds4_qwen35_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    ds4_qwen35_engine *qe = s->engine->qwen35;
    ds4_qwen35_session *qs = s->qwen35;
    if (!qe || !qs || !s->checkpoint_valid || qs->position != (unsigned)s->checkpoint.len) {
        payload_set_err(err, errlen, "Qwen3.5 session has no valid state to save");
        return 1;
    }
    ds4_q35_payload_hdr hdr = {0};
    memcpy(hdr.magic, "DS4Q35V2", 8);
    hdr.version = 2u;
    hdr.width = qe->width;
    hdr.position = qs->position;
    hdr.has_mtp = qe->has_mtp ? 1u : 0u;
    hdr.pending_mtp_n = qs->pending_mtp_n;
    for (unsigned j = 0; j < DS4_Q35_MAX_DRAFT; j++) hdr.pending_mtp_ids[j] = qs->pending_mtp_ids[j];
    hdr.mtp_depth = qs->mtp_depth;
    hdr.mtp_outside = qs->mtp_outside;
    if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1) goto fail;
    if (qs->position && fwrite(s->checkpoint.v, sizeof(int), qs->position, fp) != qs->position) goto fail;
    for (unsigned i = 0; i < DS4_Q35_NLAYERS; i++) {
        if (i % 4u == 3u) continue;
        if (fwrite(q35_mapped(qs, qs->state[i]), 1, 32u * 128u * 128u * 4u, fp) != 32u * 128u * 128u * 4u) goto fail;
        if (fwrite(q35_mapped(qs, qs->history[i]), 1, 3u * 8192u * 4u, fp) != 3u * 8192u * 4u) goto fail;
    }
    const size_t kv_bytes = (size_t)qs->position * DS4_Q35_KV_TOK_BYTES;
    for (unsigned i = 0; i < DS4_Q35_NLAYERS + (qe->has_mtp ? 1u : 0u); i++) {
        if (i != DS4_Q35_NLAYERS && i % 4u != 3u) continue;
        if (kv_bytes && fwrite(q35_mapped(qs, qs->state[i]), 1, kv_bytes, fp) != kv_bytes) goto fail;
        if (kv_bytes && fwrite(q35_mapped(qs, qs->history[i]), 1, kv_bytes, fp) != kv_bytes) goto fail;
    }
    const size_t h_bytes = (size_t)(DS4_Q35_MAX_DRAFT + 1u) * qe->width * 4u;
    if (fwrite(q35_mapped(qs, qs->last_hidden_buf), 1, h_bytes, fp) != h_bytes) goto fail;
    if (fwrite(s->logits, sizeof(float), DS4_Q35_VOCAB, fp) != DS4_Q35_VOCAB) goto fail;
    return 0;
fail:
    payload_set_err(err, errlen, "Qwen3.5 payload write failed");
    return 1;
}

static int ds4_qwen35_session_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                                           char *err, size_t errlen) {
    (void)payload_bytes;
    ds4_qwen35_engine *qe = s->engine->qwen35;
    ds4_qwen35_session *qs = s->qwen35;
    ds4_q35_payload_hdr hdr;
    if (!qe || !qs || fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        memcmp(hdr.magic, "DS4Q35V2", 8) != 0 || hdr.version != 2u ||
        hdr.width != qe->width || hdr.has_mtp != (qe->has_mtp ? 1u : 0u) ||
        hdr.position > qs->ctx_size || hdr.pending_mtp_n > DS4_Q35_MAX_DRAFT) {
        payload_set_err(err, errlen, "incompatible Qwen3.5 disk KV payload");
        return 1;
    }
    s->checkpoint.len = 0;
    if (hdr.position) {
        int *toks = xmalloc((size_t)hdr.position * sizeof(int));
        if (fread(toks, sizeof(int), hdr.position, fp) != hdr.position) {
            free(toks);
            goto fail;
        }
        for (unsigned j = 0; j < hdr.position; j++) token_vec_push(&s->checkpoint, toks[j]);
        free(toks);
    }
    for (unsigned i = 0; i < DS4_Q35_NLAYERS; i++) {
        if (i % 4u == 3u) continue;
        if (fread(q35_mapped(qs, qs->state[i]), 1, 32u * 128u * 128u * 4u, fp) != 32u * 128u * 128u * 4u) goto fail;
        if (fread(q35_mapped(qs, qs->history[i]), 1, 3u * 8192u * 4u, fp) != 3u * 8192u * 4u) goto fail;
    }
    const size_t kv_bytes = (size_t)hdr.position * DS4_Q35_KV_TOK_BYTES;
    for (unsigned i = 0; i < DS4_Q35_NLAYERS + (qe->has_mtp ? 1u : 0u); i++) {
        if (i != DS4_Q35_NLAYERS && i % 4u != 3u) continue;
        if (kv_bytes && fread(q35_mapped(qs, qs->state[i]), 1, kv_bytes, fp) != kv_bytes) goto fail;
        if (kv_bytes && fread(q35_mapped(qs, qs->history[i]), 1, kv_bytes, fp) != kv_bytes) goto fail;
    }
    const size_t h_bytes = (size_t)(DS4_Q35_MAX_DRAFT + 1u) * qe->width * 4u;
    if (fread(q35_mapped(qs, qs->last_hidden_buf), 1, h_bytes, fp) != h_bytes) goto fail;
    if (fread(s->logits, sizeof(float), DS4_Q35_VOCAB, fp) != DS4_Q35_VOCAB) goto fail;
    qs->position = hdr.position;
    qs->pending_mtp_n = hdr.pending_mtp_n;
    for (unsigned j = 0; j < DS4_Q35_MAX_DRAFT; j++) qs->pending_mtp_ids[j] = hdr.pending_mtp_ids[j];
    qs->mtp_depth = hdr.mtp_depth ? hdr.mtp_depth : 1u;
    qs->mtp_outside = hdr.mtp_outside;
    qs->last_hidden_valid = hdr.position > 0u;
    s->checkpoint_valid = true;
    return 0;
fail:
    ds4_qwen35_session_invalidate(s);
    payload_set_err(err, errlen, "Qwen3.5 payload read failed");
    return 1;
}

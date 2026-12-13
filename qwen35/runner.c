/* Qwen3.5 dense Vulkan backend for DwarfStar. */
/* Reuse the mmap GGUF reader, Qwen BPE/ChatML and sampler. Keep this
 * experiment out of the model selection path used by ds4-server. */
#include "../ds4.c"
#include "backend.h"

enum { NLAYERS = 32, VOCAB = 248320, MAX_BATCH = 64, OUTPUT_TILE = 32768, STAGE = 192 << 20 };
typedef struct {
    ds4_tensor *t;
    size_t offset;
} Weight;
typedef struct {
    Weight norm, post, gate, up, down, q, k, v, proj, qn, kn, alpha, beta, conv, decay, bias, gn;
    size_t bytes;
    addr state, history, base;
} Layer;
typedef struct {
    ds4_gpu_tensor *buf;
    uint8_t *host;
    addr gpu;
} Buffer;
static ds4_model model;
static ds4_engine engine;
static Layer layers[NLAYERS];
static Buffer buffers[NLAYERS + 8], stage[2], workspace, head, embeddings;
static unsigned nbuffers, width, ff, wave, context, batch, position;
static bool streaming;
static ds4_tensor *embedding, *output, *final_norm;
static addr x, norm, q, k, mix, alpha, beta, left, right, logits, rows, scale, partial, result;
static size_t used, state_bytes, stage_bytes;

static Buffer allocate(size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (!t || nbuffers >= sizeof buffers / sizeof *buffers) ds4_die("Vulkan allocation failed");
    return buffers[nbuffers++] = (Buffer){t, ds4_gpu_tensor_contents(t), q35_address(t)};
}
static addr reserve(size_t bytes) {
    size_t off = used;
    used += (bytes + 255) & ~(size_t)255;
    if (used > ds4_gpu_tensor_bytes(workspace.buf)) ds4_die("workspace exhausted");
    return workspace.gpu + off;
}
static void *mapped(addr a) {
    return workspace.host + (a - workspace.gpu);
}

static void check_tensor(ds4_tensor *t, unsigned cols, unsigned nrows, bool quant) {
    if (t->ndim != (nrows ? 2 : 1) || t->dim[0] != cols || (nrows && t->dim[1] != nrows) ||
        (quant ? (t->type < 12 || t->type > 14) : t->type != 0) || t->abs_offset > model.size ||
        t->bytes > model.size - t->abs_offset) {
        fprintf(stderr, "ds4: unsupported tensor %.*s\n", (int)t->name.len, t->name.ptr);
        exit(1);
    }
}
static Weight bind_weight(unsigned i, const char *name, unsigned cols, unsigned nrows, bool quant) {
    Layer *l = &layers[i];
    ds4_tensor *t = required_tensorf(&model, name, i);
    check_tensor(t, cols, nrows, quant);
    Weight w = {t, l->bytes};
    l->bytes += (t->bytes + 31) & ~(size_t)31;
    return w;
}

static void load_model(const char *file) {
    model_open(&model, file, false, false);
    ds4_str arch, pre;
    if (!model_get_string(&model, "general.architecture", &arch) || !ds4_streq(arch, "qwen35") ||
        !model_get_string(&model, "tokenizer.ggml.pre", &pre) || !ds4_streq(pre, "qwen35"))
        ds4_die("expected a Qwen3.5 GGUF with qwen35 tokenizer");
    width = required_u32(&model, "qwen35.embedding_length");
    if (width != 2560 && width != 4096) ds4_die("expected Qwen3.5 4B or 9B");
    ff = width == 2560 ? 9216 : 12288;
#define EXPECT(key, value) config_expect_u32(key, required_u32(&model, "qwen35." key), value)
    EXPECT("block_count", NLAYERS);
    EXPECT("feed_forward_length", ff);
    EXPECT("attention.head_count", 16);
    EXPECT("attention.head_count_kv", 4);
    EXPECT("attention.key_length", 256);
    EXPECT("attention.value_length", 256);
    EXPECT("ssm.conv_kernel", 4);
    EXPECT("ssm.state_size", 128);
    EXPECT("ssm.group_count", 16);
    EXPECT("ssm.time_step_rank", 32);
    EXPECT("ssm.inner_size", 4096);
    EXPECT("full_attention_interval", 4);
    EXPECT("rope.dimension_count", 64);
#undef EXPECT
    config_expect_f32("rope", required_f32(&model, "qwen35.rope.freq_base"), 1e7f);
    config_expect_f32("eps", required_f32(&model, "qwen35.attention.layer_norm_rms_epsilon"), 1e-6f);
    // DS4's Qwen3.8 tokenizer uses the same Qwen3.5 BPE and chat markers.
    g_ds4_shape = (ds4_shape){.family = DS4_MODEL_FAMILY_QWEN4_EXP,
                              .n_vocab = VOCAB,
                              .n_embd = width,
                              .n_layer = NLAYERS,
                              .name = "Qwen3.5"};
    vocab_load(&engine.vocab, &model);
    if (engine.vocab.n_vocab != VOCAB) ds4_die("unexpected vocabulary size");
    embedding = required_tensor(&model, "token_embd.weight");
    output = model_find_tensor(&model, "output.weight");
    if (!output) output = embedding;
    final_norm = required_tensor(&model, "output_norm.weight");
    check_tensor(embedding, width, VOCAB, true);
    check_tensor(output, width, VOCAB, true);
    check_tensor(final_norm, width, 0, false);
    for (unsigned i = 0; i < NLAYERS; i++) {
        Layer *l = &layers[i];
#define W(name, c, r) bind_weight(i, "blk.%u." name ".weight", c, r, true)
#define F(name, c) bind_weight(i, "blk.%u." name, c, 0, false)
        l->norm = F("attn_norm.weight", width);
        l->post = F("post_attention_norm.weight", width);
        l->gate = W("ffn_gate", width, ff);
        l->up = W("ffn_up", width, ff);
        l->down = W("ffn_down", ff, width);
        if (i % 4 == 3) {
            l->q = W("attn_q", width, 8192);
            l->k = W("attn_k", width, 1024);
            l->v = W("attn_v", width, 1024);
            l->qn = F("attn_q_norm.weight", 256);
            l->kn = F("attn_k_norm.weight", 256);
            l->proj = W("attn_output", 4096, width);
        } else {
            l->q = W("attn_qkv", width, 8192);
            l->k = W("attn_gate", width, 4096);
            l->alpha = W("ssm_alpha", width, 32);
            l->beta = W("ssm_beta", width, 32);
            l->conv = bind_weight(i, "blk.%u.ssm_conv1d.weight", 4, 8192, false);
            l->decay = F("ssm_a", 32);
            l->bias = F("ssm_dt.bias", 32);
            l->gn = F("ssm_norm.weight", 128);
            l->proj = W("ssm_out", 4096, width);
        }
#undef W
#undef F
        if (l->bytes > stage_bytes) stage_bytes = l->bytes;
        if (l->bytes > STAGE) ds4_die("layer exceeds staging area");
    }
}

static void upload(Layer *l, Buffer b) {
    Weight ws[] = {l->norm, l->post, l->gate,  l->up,   l->down, l->q,     l->k,    l->v, l->proj,
                   l->qn,   l->kn,   l->alpha, l->beta, l->conv, l->decay, l->bias, l->gn};
    for (size_t j = 0; j < sizeof ws / sizeof *ws; j++) {
        Weight w = ws[j];
        if (w.t) memcpy(b.host + w.offset, tensor_data(&model, w.t), w.t->bytes);
    }
    l->base = b.gpu;
}
static void prepare(void) {
    wave = q35_init();
    if (!wave) ds4_die("requires a physical Vulkan GPU with 32- or 64-lane arithmetic subgroups");
    workspace = allocate((72u << 20) + (size_t)context * 8 * 2048 * 4);
    for (unsigned i = 0; i < NLAYERS; i++) {
        Layer *l = &layers[i];
        if (i % 4 == 3) {
            l->state = reserve(context * 1024 * 4);
            l->history = reserve(context * 1024 * 4);
        } else {
            l->state = reserve(32 * 128 * 128 * 4);
            l->history = reserve(3 * 8192 * 4);
        }
        if (!streaming) upload(l, allocate(l->bytes));
    }
    state_bytes = used;
    if (streaming) {
        size_t slice = OUTPUT_TILE * (output->bytes / VOCAB);
        if (stage_bytes < slice) stage_bytes = slice;
        stage[0] = allocate(stage_bytes);
        stage[1] = allocate(stage_bytes);
        fprintf(stderr, "GPU staging: 2 x %.1f MiB, state and scratch %.1f MiB\n", stage_bytes / 1048576.,
                ds4_gpu_tensor_bytes(workspace.buf) / 1048576.);
    } else {
        head = allocate(output->bytes);
        memcpy(head.host, tensor_data(&model, output), output->bytes);
        embeddings = head;
        if (embedding != output) {
            embeddings = allocate(embedding->bytes);
            memcpy(embeddings.host, tensor_data(&model, embedding), embedding->bytes);
        }
        size_t bytes = 0;
        for (unsigned i = 1; i < nbuffers; i++) bytes += ds4_gpu_tensor_bytes(buffers[i].buf);
        fprintf(stderr, "GPU resident: %.1f MiB weights, %.1f MiB state and scratch\n",
                bytes / 1048576., ds4_gpu_tensor_bytes(workspace.buf) / 1048576.);
    }
    x = reserve(batch * width * 4);
    norm = reserve(batch * width * 4);
    q = reserve(batch * 8192 * 4);
    k = reserve(batch * 4096 * 4);
    mix = reserve(batch * 4096 * 4);
    alpha = reserve(batch * 32 * 4);
    beta = reserve(batch * 32 * 4);
    left = reserve(batch * ff * 4);
    right = reserve(batch * ff * 4);
    logits = reserve(VOCAB * 4);
    partial = reserve(ARGMAX_GROUPS * sizeof(uint32_t));
    result = reserve(sizeof(uint32_t));
    rows = reserve(batch * (streaming ? embedding->bytes / VOCAB : sizeof(uint32_t)));
    scale = reserve(width * 4);
    memcpy(mapped(scale), tensor_data(&model, final_norm), width * 4);
#ifdef MADV_DONTNEED
    // Release file-backed pages after upload. The vocabulary still uses the mapping.
    if (!streaming) madvise((void *)model.map, model.size, MADV_DONTNEED);
#endif
}
static void mat(Layer *l, Weight w, addr src, addr dst, unsigned n, bool add) {
    q35_mat((Mat){l->base + w.offset, src, dst, w.t->dim[0], w.t->dim[1], n, add, 0}, w.t->type);
}
static void layer_step(unsigned i, unsigned n) {
    Layer *l = &layers[i];
    q35_op(RMS, (Op){x, l->base + l->norm.offset, norm, 0, width, 0, n}, 1);
    mat(l, l->q, norm, q, n, false);
    mat(l, l->k, norm, k, n, false);
    if (i % 4 == 3) {
        mat(l, l->v, norm, l->history + position * 4096, n, false);
        q35_op(QUERY, (Op){q, l->base + l->qn.offset, q, 0, 256, position, n}, 16);
        q35_op(KEY, (Op){k, l->base + l->kn.offset, l->state, 0, 256, position, n}, 4);
        q35_op(ATTN, (Op){q, l->state, mix, l->history, 256, position, n}, 16);
    } else {
        mat(l, l->alpha, norm, alpha, n, false);
        mat(l, l->beta, norm, beta, n, false);
        q35_gdn((Gdn){.x = q,
                      .state = l->history,
                      .a = l->base + l->conv.offset,
                      .tokens = n,
                      .hk = 1,
                      .dim = 8192,
                      .kernel = 4},
                64, 1);
        q35_gdn((Gdn){.x = q,
                      .state = l->base + l->decay.offset,
                      .a = alpha,
                      .b = beta,
                      .y = l->base + l->bias.offset,
                      .mode = 1,
                      .tokens = n,
                      .hk = 16,
                      .hv = 32,
                      .dim = 128},
                32, n);
        q35_scan((Scan){q, l->state, alpha, beta, mix, n});
        q35_op(GATE, (Op){mix, l->base + l->gn.offset, mix, k, 128, 0, n}, 32);
    }
    mat(l, l->proj, mix, x, n, true);
    q35_op(RMS, (Op){x, l->base + l->post.offset, norm, 0, width, 0, n}, 1);
    mat(l, l->gate, norm, left, n, false);
    mat(l, l->up, norm, right, n, false);
    q35_op(SWIGLU, (Op){left, right, left, 0, ff, 0, n}, ff / wave);
    mat(l, l->down, left, x, n, true);
}

// One outstanding batch. Copy the following layer into the other buffer
// while this one executes, then fence before recycling the prior buffer.
static void forward(const int *ids, unsigned n, bool predict) {
    size_t stride = embedding->bytes / VOCAB;
    const uint8_t *base = streaming ? tensor_data(&model, embedding) : NULL;
    // After prefill, feed the GPU's previous winner straight into the gather.
    addr indices = ids ? rows : result;
    for (unsigned t = 0; ids && t < n; t++) {
        if ((unsigned)ids[t] >= VOCAB) ds4_die("invalid token");
        if (streaming)
            memcpy((uint8_t *)mapped(rows) + t * stride, base + ids[t] * stride, stride);
        else
            ((uint32_t *)mapped(rows))[t] = ids[t];
    }
    if (!ds4_gpu_begin_commands()) ds4_die("cannot start Vulkan batch");
    q35_mat((Mat){streaming ? rows : embeddings.gpu, 0, x, width, n, 1, 0, streaming ? 0 : indices},
            embedding->type);
    for (unsigned i = 0; i < NLAYERS; i++) {
        if (streaming) {
            upload(&layers[i], stage[i % 2]);
            if (i && !ds4_gpu_synchronize()) ds4_die("layer fence failed");
        }
        layer_step(i, n);
        if (streaming && i + 1 < NLAYERS && !ds4_gpu_flush_commands()) ds4_die("layer submission failed");
    }
    position += n;
    if (predict) {
        q35_op(RMS, (Op){x + (n - 1) * width * 4, scale, norm, 0, width, 0, 1}, 1);
        unsigned step = streaming ? OUTPUT_TILE : VOCAB;
        if (streaming && !ds4_gpu_flush_commands()) ds4_die("final layer submission failed");
        for (unsigned r = 0; r < VOCAB; r += step) {
            Buffer tile = stage[(r / step) % 2];
            unsigned len = VOCAB - r < step ? VOCAB - r : step;
            if (streaming) {
                size_t rb = output->bytes / VOCAB;
                memcpy(tile.host, (const uint8_t *)tensor_data(&model, output) + r * rb, len * rb);
                if (!ds4_gpu_synchronize()) ds4_die("output fence failed");
            }
            q35_mat((Mat){streaming ? tile.gpu : head.gpu, norm, logits + r * 4, width, len, 1, 0, 0},
                    output->type);
            if (r + len < VOCAB && !ds4_gpu_flush_commands()) ds4_die("output submission failed");
        }
        q35_greedy(logits, partial, result, VOCAB);
    }
    if (!ds4_gpu_end_commands()) ds4_die("Vulkan evaluation failed");
}

static double seconds_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static unsigned number(const char *s, unsigned max) {
    char *end;
    unsigned long count = strtoul(s, &end, 10);
    if (*end || !count || count > max) ds4_die("invalid positive integer or value too large");
    return count;
}
static void generate(const char *prompt, unsigned max_tokens, bool think, bool check, FILE *out) {
    ds4_tokens ids = {0};
    encode_chat_prompt(&engine.vocab, NULL, prompt, think ? DS4_THINK_HIGH : DS4_THINK_NONE, &ids);
    if ((unsigned)ids.len + max_tokens > context) ds4_die("prompt and generation exceed --ctx");
    fprintf(stderr, "Qwen3.5 %s, %d prompt tokens, %u context, %s weights\n", width == 2560 ? "4B" : "9B",
            ids.len, context, streaming ? "streamed" : "resident");
    if (check || out) {
        fprintf(stderr, "tokens:");
        for (int i = 0; i < ids.len; i++)
            fprintf(stderr, " %d", ids.v[i]);
        fputc('\n', stderr);
    }
    if (!check) {
        bool cold = !nbuffers;
        if (cold) prepare();
        position = 0;
        if (!ds4_gpu_tensor_fill_f32(workspace.buf, 0.f, state_bytes / 4))
            ds4_die("failed to reset recurrent state and KV cache");
        double begin = seconds_now();
        while (position < (unsigned)ids.len) {
            unsigned n = ids.len - position;
            if (n > batch) n = batch;
            forward(ids.v + position, n, position + n == (unsigned)ids.len);
        }
        double first = seconds_now();
        float *scores = mapped(logits);
        unsigned count = 0;
        uint64_t rng = 1;
        for (;;) {
            int token = *(uint32_t *)mapped(result);
            if ((unsigned)token >= VOCAB) ds4_die("nonfinite logits");
            if (out) {
                if (token != ds4_sample_logits(scores, VOCAB, 0, 1, 1, 0, &rng))
                    ds4_die("GPU and CPU greedy selection disagree");
                if (fwrite(scores, sizeof(float), VOCAB, out) != VOCAB) ds4_die("logit write failed");
            }
            if (token == engine.vocab.im_end_id || token == engine.vocab.endoftext_id) break;
            size_t len;
            char *text = ds4_token_text(&engine, token, &len);
            fwrite(text, 1, len, stdout);
            fflush(stdout);
            free(text);
            if (++count >= max_tokens) break;
            forward(streaming ? &token : NULL, 1, true);
        }
        double end = seconds_now();
        putchar('\n');
        fflush(stdout);
        fprintf(stderr, "prefill %.2f t/s (%s pipelines), decode %u steps in %.3f s",
                ids.len / (first - begin), cold ? "cold" : "warm", position - ids.len, end - first);
        if (position > (unsigned)ids.len)
            fprintf(stderr, " (%.2f t/s)", (position - ids.len) / (end - first));
        fputc('\n', stderr);
    }
    ds4_tokens_free(&ids);
}

static void usage(void) {
    fprintf(stderr, "usage: ds4-qwen35 -m MODEL (-p PROMPT | --stdin) [-n N] [--stream-weights] [--think] "
                    "[--batch 1..64] [--ctx 1..8192] [--logits FILE] [--check]\n");
}
int main(int argc, char **argv) {
    const char *path = NULL, *prompt = NULL, *dump = NULL;
    unsigned max_tokens = 32;
    bool think = false, check = false, lines = false;
    context = 1024;
    batch = 32;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--stream-weights"))
            streaming = true;
        else if (!strcmp(a, "--think"))
            think = true;
        else if (!strcmp(a, "--stdin"))
            lines = true;
        else if (!strcmp(a, "--check"))
            check = true;
        else if (!strcmp(a, "--help")) {
            usage();
            return 0;
        } else if (i + 1 == argc) {
            usage();
            return 2;
        } else if (!strcmp(a, "-m"))
            path = argv[++i];
        else if (!strcmp(a, "-p"))
            prompt = argv[++i];
        else if (!strcmp(a, "--logits"))
            dump = argv[++i];
        else if (!strcmp(a, "-n"))
            max_tokens = number(argv[++i], 8192);
        else if (!strcmp(a, "--ctx"))
            context = number(argv[++i], 8192);
        else if (!strcmp(a, "--batch"))
            batch = number(argv[++i], MAX_BATCH);
        else {
            usage();
            return 2;
        }
    }
    if (!path || lines == (prompt != NULL)) {
        usage();
        return 2;
    }
    load_model(path);
    // Never truncate an existing GGUF or a previous comparison dump.
    FILE *out = dump && !check ? fopen(dump, "wbx") : NULL;
    if (dump && !check && !out) ds4_die_errno("cannot create logits file", dump);
    if (lines) {
        char *line = NULL;
        size_t capacity = 0;
        while (getline(&line, &capacity, stdin) >= 0) {
            line[strcspn(line, "\r\n")] = 0;
            generate(line, max_tokens, think, check, out);
        }
        free(line);
        if (ferror(stdin)) ds4_die("cannot read prompts");
    } else {
        generate(prompt, max_tokens, think, check, out);
    }
    if (out && fclose(out)) ds4_die("cannot flush logits");
    if (nbuffers) {
        while (nbuffers)
            ds4_gpu_tensor_free(buffers[--nbuffers].buf);
        ds4_gpu_cleanup();
    }
    vocab_free(&engine.vocab);
    model_close(&model);
    return 0;
}

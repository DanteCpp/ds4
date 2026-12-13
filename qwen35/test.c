/* Compare the packed Vulkan projection and gather paths with DwarfStar's
 * independent scalar dot products. The last prompt tile is deliberately short. */
#include "../ds4.c"
#include "backend.h"

enum { COLS = 2560, ROWS = 131, TOKENS = 133 };
static float reference(unsigned type, const uint8_t *row, const float *x) {
    if (type == 8) {
        float total = 0;
        for (unsigned i = 0; i < COLS; i += 32, row += 34) {
            uint16_t scale;
            memcpy(&scale, row, 2);
            for (unsigned j = 0; j < 32; j++)
                total += f16_to_f32(scale) * (int8_t)row[j + 2] * x[i + j];
        }
        return total;
    }
    return type == 12 ? ds4_vec_dot_q4_K_f32(COLS, (const block_q4_K *)row, x)
                      : ds4_vec_dot_q5_q6_K_f32(type, COLS, row, x);
}

static void run_type(unsigned type) {
    unsigned block = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    unsigned rb = COLS / (type == 8 ? 32 : 256) * block;
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(rb * ROWS);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(COLS * TOKENS * 4);
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc(COLS * ROWS * 4);
    if (!w || !x || !y) ds4_die("failed to allocate test tensors");
    // Keep CPU reference reads off the uncached device mappings.
    unsigned char *data = malloc(rb * ROWS);
    float *inputs = malloc(COLS * TOKENS * sizeof(float));
    if (!data || !inputs) ds4_die("failed to allocate reference tensors");
    for (unsigned i = 0; i < rb * ROWS; i++)
        data[i] = rand() & 255;
    for (unsigned i = 0; i < rb * ROWS; i += block) {
        uint16_t scale = f32_to_f16(.0001f);
        memcpy(data + i + (type == 14 ? 208 : 0), &scale, 2);
        if (type == 12 || type == 13) memcpy(data + i + 2, &scale, 2);
    }
    for (unsigned i = 0; i < COLS * TOKENS; i++)
        inputs[i] = (rand() % 101 - 50) / 50.f;
    memcpy(ds4_gpu_tensor_contents(w), data, rb * ROWS);
    memcpy(ds4_gpu_tensor_contents(x), inputs, COLS * TOKENS * sizeof(float));
    float worst = 0;
    const unsigned counts[] = {1, 2, 13, 64, 77, TOKENS};
    for (unsigned trial = 0; trial < sizeof counts / sizeof *counts; trial++) {
        unsigned n = counts[trial];
        float *out = ds4_gpu_tensor_contents(y);
        double errors = 0, energy = 0;
        bool add = n == 77 || n == TOKENS;
        if (add)
            for (unsigned i = 0; i < n * ROWS; i++) out[i] = 0.25f;
        q35_mat((Mat){q35_address(w), q35_address(x), q35_address(y), COLS, ROWS, n, add, 0}, type);
        for (unsigned j = 0; j < n; j++)
            for (unsigned i = 0; i < ROWS; i++) {
                const uint8_t *row = data + i * rb;
                float cpu = reference(type, row, inputs + j * COLS);
                float diff = fabsf(cpu + (add ? 0.25f : 0.f) - out[j * ROWS + i]);
                if (!isfinite(diff) || (n < 96 && diff > 0.0002f)) ds4_die("projection mismatch");
                errors += (double)diff * diff;
                energy += (double)cpu * cpu;
                worst = fmaxf(worst, diff);
            }
        if (n == TOKENS) {
            // The wide Vega tile uses FP16 partial sums. Bound error relative
            // to the CPU projection norm, including both ragged edges.
            double rel = sqrt(errors / energy);
            if (!isfinite(rel) || rel > 0.002) ds4_die("wide projection mismatch");
            fprintf(stderr, "Wide tile relative RMS error %g\n", rel);
        }
    }
    uint32_t *ids = ds4_gpu_tensor_contents(x);
    for (unsigned i = 0; i < ROWS; i++) ids[i] = ROWS - 1 - i;
    q35_mat((Mat){q35_address(w), 0, q35_address(y), COLS, ROWS, 1, 0, q35_address(x)}, type);
    float *out = (float *)ds4_gpu_tensor_contents(y) + (ROWS - 1) * COLS;
    memset(inputs, 0, COLS * 4);
    for (unsigned i = 0; i < COLS; i++) {
        inputs[i] = 1;
        float cpu = reference(type, data, inputs);
        if (!isfinite(out[i]) || fabsf(cpu - out[i]) > 1e-6f) ds4_die("embedding mismatch");
        inputs[i] = 0;
    }
    const char *name = type == 8 ? "Q8_0" : type == 12 ? "Q4_K" : type == 13 ? "Q5_K" : "Q6_K";
    fprintf(stderr, "%s projection and gather passed, max dot error %g\n", name, worst);
    free(inputs);
    free(data);
    ds4_gpu_tensor_free(y);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(w);
}

static void test_greedy(void) {
    enum { N = 248320 };
    ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc((N + ARGMAX_GROUPS + 1) * 4);
    if (!buf) ds4_die("failed to allocate greedy test");
    float *scores = ds4_gpu_tensor_contents(buf);
    addr base = q35_address(buf), partial = base + N * 4, result = partial + ARGMAX_GROUPS * 4;
    uint32_t *winner = (uint32_t *)(scores + N + ARGMAX_GROUPS);
    for (unsigned i = 0; i < N; i++) scores[i] = -20.f;
    q35_greedy(base, partial, result, 1);
    if (*winner != 0) ds4_die("argmax failed on a single draft row");
    scores[N - 1] = -2.f;
    q35_greedy(base, partial, result, N);
    if (*winner != N - 1) ds4_die("argmax missed last token");
    // Make the lower ID land in a later workgroup than the other winner.
    scores[N - 1] = -20.f;
    scores[7900] = scores[16384] = -1.f;
    q35_greedy(base, partial, result, N);
    if (*winner != 7900) ds4_die("argmax tie mismatch");
    scores[0] = NAN;
    q35_greedy(base, partial, result, N);
    if (*winner != N) ds4_die("argmax missed NaN");
    scores[0] = -INFINITY;
    q35_greedy(base, partial, result, N);
    if (*winner != N) ds4_die("argmax missed infinity");
    ds4_gpu_tensor_free(buf);
    fprintf(stderr, "GPU greedy selection, ties and invalid logits passed\n");
}

// Compare both attention paths with the original causal online softmax.
// Exercise a partially populated KV block and an incomplete query tile.
static void test_attention(void) {
    enum { POS = 139, N = 35, STRIDE = 192, SIZE = N * 4096 };
    unsigned nf = N * 8192 + 2 * STRIDE * 1024 + 2 * SIZE + N * 16 * STRIDE;
    ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc(nf * 4);
    if (!buf) ds4_die("failed to allocate attention test");
    float *data = ds4_gpu_tensor_contents(buf);
    for (unsigned i = 0; i < nf; i++) data[i] = (rand() % 101 - 50) / 25.f;
    addr q = q35_address(buf), k = q + N * 8192 * 4, v = k + STRIDE * 1024 * 4;
    addr ref = v + STRIDE * 1024 * 4, dst = ref + SIZE * 4, scratch = dst + SIZE * 4;
    float *expected = data + (ref - q) / 4, *actual = expected + SIZE;
    const unsigned counts[] = {1, 2, N};
    float worst = 0;
    for (unsigned i = 0; i < sizeof counts / sizeof *counts; i++) {
        unsigned n = counts[i];
        q35_op(ATTN, (Op){q, k, ref, v, 256, POS, n}, 16);
        q35_attention((Op){q, k, dst, v, 256, POS, n}, scratch);
        for (unsigned j = 0; j < n * 4096; j++) {
            float diff = fabsf(expected[j] - actual[j]);
            if (!isfinite(diff) || diff > 0.00002f) ds4_die("attention mismatch");
            worst = fmaxf(worst, diff);
        }
    }
    fprintf(stderr, "Grouped KV attention passed, max error %g\n", worst);
    ds4_gpu_tensor_free(buf);
}

int main(void) {
    unsigned wave = q35_init();
    if (!wave) return 1;
    if (wave == 64) test_attention();
    run_type(8);
    for (unsigned type = 12; type <= 14; type++)
        run_type(type);
    test_greedy();
    ds4_gpu_cleanup();
    return 0;
}

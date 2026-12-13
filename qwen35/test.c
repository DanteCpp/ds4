/* Compare the packed Vulkan projection and gather paths with DwarfStar's
 * independent scalar dot products. The last prompt tile is deliberately short. */
#include "../ds4.c"
#include "backend.h"

enum { COLS = 2560, ROWS = 7, TOKENS = 13 };
static void run_type(unsigned type) {
    unsigned block = type == 12 ? 144 : type == 13 ? 176 : 210;
    unsigned rb = COLS / 256 * block;
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(rb * ROWS);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(COLS * TOKENS * 4);
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc(COLS * ROWS * 4);
    if (!w || !x || !y) ds4_die("failed to allocate test tensors");
    unsigned char *data = ds4_gpu_tensor_contents(w);
    float *inputs = ds4_gpu_tensor_contents(x);
    for (unsigned i = 0; i < rb * ROWS; i++)
        data[i] = rand() & 255;
    for (unsigned i = 0; i < rb * ROWS; i += block) {
        uint16_t scale = f32_to_f16(.0001f);
        memcpy(data + i + (type == 14 ? 208 : 0), &scale, 2);
        if (type != 14) memcpy(data + i + 2, &scale, 2);
    }
    for (unsigned i = 0; i < COLS * TOKENS; i++)
        inputs[i] = (rand() % 101 - 50) / 50.f;
    float worst = 0;
    for (unsigned n = 1; n <= TOKENS; n += TOKENS - 1) {
        q35_mat((Mat){q35_address(w), q35_address(x), q35_address(y), COLS, ROWS, n, 0, 0}, type);
        float *out = ds4_gpu_tensor_contents(y);
        for (unsigned j = 0; j < n; j++)
            for (unsigned i = 0; i < ROWS; i++) {
                const uint8_t *row = data + i * rb;
                float cpu = type == 12
                                ? ds4_vec_dot_q4_K_f32(COLS, (const block_q4_K *)row, inputs + j * COLS)
                                : ds4_vec_dot_q5_q6_K_f32(type, COLS, row, inputs + j * COLS);
                float diff = fabsf(cpu - out[j * ROWS + i]);
                if (!isfinite(diff) || diff > 0.0002f) ds4_die("projection mismatch");
                worst = fmaxf(worst, diff);
            }
    }
    uint32_t *ids = (uint32_t *)inputs;
    for (unsigned i = 0; i < ROWS; i++) ids[i] = ROWS - 1 - i;
    q35_mat((Mat){q35_address(w), 0, q35_address(y), COLS, ROWS, 1, 0, q35_address(x)}, type);
    float *out = (float *)ds4_gpu_tensor_contents(y) + (ROWS - 1) * COLS;
    memset(inputs, 0, COLS * 4);
    for (unsigned i = 0; i < COLS; i++) {
        inputs[i] = 1;
        float cpu = type == 12 ? ds4_vec_dot_q4_K_f32(COLS, (const block_q4_K *)data, inputs)
                               : ds4_vec_dot_q5_q6_K_f32(type, COLS, data, inputs);
        if (!isfinite(out[i]) || fabsf(cpu - out[i]) > 1e-6f) ds4_die("embedding mismatch");
        inputs[i] = 0;
    }
    fprintf(stderr, "Q%u_K projection and gather passed, max dot error %g\n", type - 8, worst);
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

int main(void) {
    if (!q35_init()) return 1;
    for (unsigned type = 12; type <= 14; type++)
        run_type(type);
    test_greedy();
    ds4_gpu_cleanup();
    return 0;
}

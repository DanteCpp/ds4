/* Repack one expert without padding or quantization, including partial tiles.
 * Each byte gives the low/high lookup indices for four consecutive weights. */
static void pack_q2_rows(unsigned char *dst, const unsigned char *src,
                         unsigned rows, unsigned cols) {
    unsigned blocks = cols / 256;
    for (unsigned row = 0; row < rows; row += 16) {
        unsigned valid = rows - row < 16 ? rows - row : 16;
        for (unsigned b = 0; b < blocks; b++) {
            unsigned char *tile = dst + ((size_t)row * blocks + b * valid) * 84;
            for (unsigned r = 0; r < valid; r++) {
                const unsigned char *w = src + ((size_t)(row+r) * blocks + b) * 84;
                memcpy(tile + r * 4, w + 80, 4);
                for (unsigned g = 0; g < 16; g++) {
                    unsigned i = g * valid + r;
                    tile[4 * valid + i] = w[g];
                    for (unsigned j = 0; j < 4; j++) {
                        unsigned index = 0;
                        for (unsigned k = 0; k < 4; k++) {
                            unsigned col = g * 16 + j * 4 + k;
                            unsigned q = w[16 + (col / 128) * 32 + col % 32] >> (col / 32 % 4 * 2);
                            index |= ((q & 1) | ((q & 2) << 3)) << k;
                        }
                        tile[20 * valid + 4 * i + j] = index;
                    }
                }
            }
        }
    }
}

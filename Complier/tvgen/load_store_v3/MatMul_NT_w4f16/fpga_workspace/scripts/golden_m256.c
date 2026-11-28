// golden_m256.c — M=256 (down_pre) w4f16 golden 复刻器，与生成器逐位一致。
// 复刻对象: op::MatmulNtW4f16Op::compute_bank2_golden_kchunk (op.cpp:1375)
//          + MatmulNtW4f16LsuOp::generate_golden_for_smc M=256 路径 (lsu_op.cpp:1137)
//
// 语义（ per tile, per SMC s, 全部 f32 顺序舍入；编译禁 FMA 收缩/重排 ）:
//   acc7[1024] = 0
//   for kb in 0..K/32-1:                              // kGoldenKChunk=32, 344 块
//     g2 = kb*32/128 = kb/4                           // extract_zp_scale_cols 组号
//     for gg in 0..31, row in 0..7, n in 0..3:
//       col = col_base + 4s + n
//       partial = Σ_{k=kb*32}^{+32} f32( f16(A[8gg+row][k]) * f32(q[k][col]-zp[g2][col]) )
//       c = f32(partial * f16(scale[g2][col]))
//       acc7[(gg*8+row)*4 + (3-n)] += c       // blk 偏移 4n = c[3-n]
//   输出: 每 SMC 一个文件 <outdir>/<tile>/bank6_smc<s>.f32 = acc7 原始 f32 LE (4096B)
//   f16 打包与 hex 由 Python 侧完成（struct '<e' RNE 已验证与 app::float32_to_float16 逐位一致）。
//
// 输入 A 必须是「f16 值化」的 f32（调用方负责 fp16_roundtrip；链式 A 天然满足）。
// 用法: golden_m256 <a.bin> <bq.bin> <scale.bin> <zp.bin> <K> <N> <tile> <outdir>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {                       // 零/次正规: f = man * 2^-24（精确）
        if (man == 0u) {
            bits = sign;
            float f; memcpy(&f, &bits, 4); return f;
        }
        float f = (float)man * 0x1p-24f;
        return sign ? -f : f;
    }
    if (exp == 31u) {                      // inf/nan
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

int main(int argc, char** argv) {
    if (argc != 9) {
        fprintf(stderr, "usage: golden_m256 <a.bin> <bq.bin> <scale.bin> <zp.bin> <K> <N> <tile> <outdir>\n");
        return 2;
    }
    const char* a_path = argv[1];
    const char* bq_path = argv[2];
    const char* sc_path = argv[3];
    const char* zp_path = argv[4];
    const int K = atoi(argv[5]);
    const int N = atoi(argv[6]);
    const int tile = atoi(argv[7]);
    const char* outdir = argv[8];
    const int col_base = 32 * tile;
    const int NKB = K / 32;
    const int G = K / 128;

    float* a = malloc((size_t)256 * K * sizeof(float));
    uint8_t* bq = malloc((size_t)K * N);
    uint16_t* sc = malloc((size_t)G * N * 2);
    uint8_t* zp = malloc((size_t)G * N);
    if (!a || !bq || !sc || !zp) { fprintf(stderr, "oom\n"); return 1; }
    FILE* f;
    if (!(f = fopen(a_path, "rb")) || fread(a, sizeof(float), (size_t)256 * K, f) != (size_t)256 * K) { fprintf(stderr, "a read fail\n"); return 1; } fclose(f);
    if (!(f = fopen(bq_path, "rb")) || fread(bq, 1, (size_t)K * N, f) != (size_t)K * N) { fprintf(stderr, "bq read fail\n"); return 1; } fclose(f);
    if (!(f = fopen(sc_path, "rb")) || fread(sc, 2, (size_t)G * N, f) != (size_t)G * N) { fprintf(stderr, "sc read fail\n"); return 1; } fclose(f);
    if (!(f = fopen(zp_path, "rb")) || fread(zp, 1, (size_t)G * N, f) != (size_t)G * N) { fprintf(stderr, "zp read fail\n"); return 1; } fclose(f);

    char path[4096];
    snprintf(path, sizeof(path), "mkdir -p %s/%04d", outdir, tile);
    if (system(path) != 0) { fprintf(stderr, "mkdir fail\n"); return 1; }

    for (int s = 0; s < 8; ++s) {
        float acc7[1024];
        memset(acc7, 0, sizeof(acc7));
        for (int kb = 0; kb < NKB; ++kb) {
            const int g2 = (kb * 32) / 128;   // 首组（与 extract_zp_scale_cols 一致）
            for (int gg = 0; gg < 32; ++gg) {
                for (int row = 0; row < 8; ++row) {
                    const int r = gg * 8 + row;
                    for (int n = 0; n < 4; ++n) {
                        const int col = col_base + 4 * s + n;
                        const int zpv = zp[(size_t)g2 * N + col] & 0xF;
                        float partial = 0.0f;
                        const float* arow = &a[(size_t)r * K + (size_t)kb * 32];
                        const uint8_t* bcol = &bq[(size_t)kb * 32 * N + col];
                        for (int k = 0; k < 32; ++k) {
                            const float diff = (float)((int)(bcol[(size_t)k * N] & 0xFu) - zpv);
                            partial += arow[k] * diff;
                        }
                        const float c = partial * f16_to_f32(sc[(size_t)g2 * N + col]);
                        acc7[r * 4 + (3 - n)] += c;
                    }
                }
            }
        }
        snprintf(path, sizeof(path), "%s/%04d/bank6_smc%d.f32", outdir, tile, s);
        if (!(f = fopen(path, "wb")) || fwrite(acc7, 4, 1024, f) != 1024) { fprintf(stderr, "write fail %s\n", path); return 1; }
        fclose(f);
    }
    printf("TILE_OK %d\n", tile);
    return 0;
}

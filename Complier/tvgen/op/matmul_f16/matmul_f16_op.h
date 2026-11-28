#ifndef MATMUL_F16_OP_H
#define MATMUL_F16_OP_H

#include <random>
#include <string>
#include <vector>

#include "../../app/app_json_parser.h"
#include "../common/op_base.h"
#include "../common/op_instructions_base.h"
#include "../common/op_registry.h"

namespace aiacc {
namespace op {

struct MatmulF16Instructions : public OpInstructionsBase {
    std::vector<IqInstructionFile> para_iq_files;
    uint32_t para_total_steps{1};
    uint32_t para_total_elements{1};

    std::vector<IqInstructionFile> get_iq_files() const override { return para_iq_files; }
    std::string get_operator_name() const override { return "MatMul_f16"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override { return {}; }
};

struct MatmulF16Params {
    uint8_t para_a_bank{0};
    uint8_t para_b_bank{1};
    uint8_t para_out_bank{2};
    uint8_t para_a_addr{0};
    uint8_t para_b_addr{0};
    uint8_t para_out_addr{0};
    uint32_t para_K{64};
    uint32_t para_num_smc{8};
    /** 1 = decode GEMV（1×K_tile）；8 = 现网 GEMM tile */
    uint32_t para_M{8};
    /** M=1 外层 K 块，契约为 256；M=8 微内核仍为 32 */
    uint32_t para_K_tile{32};
    /** MatMul_f16：固定 fp16×fp16（parse_request 恒置 false，不读任何参数/环境变量）。 */
    bool para_quantized{false};
};

/** M=1 契约常量（见 MM_M1_PLAN.md） */
constexpr uint32_t kMatmulF16M1KTile = 256u;
constexpr uint32_t kMatmulF16M1NTile = 32u;
constexpr uint32_t kMatmulF16M8KChunk = 32u;

// S5 统一算子入口（A 走链路 + B 本地 + MAC）。
// 由单一 compile 统一产出 S4 + S3 的 IQ 时间轴。
class MatmulF16Op : public OpBase {
public:
    std::string get_name() const override;
    OpInstructionsBase* compile(const app::AppOperatorRequest& req) override;
    bool calculate_golden(const app::AppOperatorRequest& req,
                          std::vector<uint8_t>& golden_bin) override;
    bool generate_data(const app::AppOperatorRequest& req,
                       std::vector<uint8_t>& input_bin,
                       std::vector<uint8_t>& other_bin,
                       std::vector<uint8_t>& alpha_bin) override;
    void fill_random_request(app::AppOperatorRequest& req,
                             std::mt19937& rng,
                             std::uniform_real_distribution<float>& data_dist,
                             const std::string& dtype_str) override;

    // LSU LDB：按 K 块切片打包（k_block=0 → K[0:32]，k_block=1 → K[32:64]）
    static void pack_a_per_smc_kblock(const std::vector<float>& a,
                                      uint32_t num_smc,
                                      uint32_t words_per_smc,
                                      uint32_t k_block,
                                      std::vector<std::vector<uint8_t>>& smc_banks);
    static void pack_bq_u4_per_smc_kblock(const std::vector<uint8_t>& bq_u4,
                                          uint32_t num_smc,
                                          uint32_t k_block,
                                          std::vector<std::vector<uint8_t>>& smc_banks);

    // 新布局（写 DDR/HBM）：A→Aᵀ / B→Bᵀ 行主序密铺 + 2-word 块轮流分发到各 SMC。
    static void pack_a_dense_interleave_kblock(const std::vector<float>& a,
                                               uint32_t num_smc,
                                               uint32_t words_per_smc,
                                               uint32_t k_block,
                                               std::vector<std::vector<uint8_t>>& smc_banks);
    static void pack_bq_dense_interleave_kblock(const std::vector<uint8_t>& bq_u4,
                                                uint32_t num_smc,
                                                uint32_t words_per_smc,
                                                uint32_t k_block,
                                                std::vector<std::vector<uint8_t>>& smc_banks);

    // ---- M=1（A 1×256 reshape→假 8×32 / B 8×K32 叠放）----
    // HBM：与 M=8 相同的转置密铺 + 2-word 间插；A 4 word/SMC，B 32 word/SMC（8 段×4）。
    // compute：ds→bank3 回放；第 r 轮乘 B 段 r；Phase B 累加 8 行→1 word。
    static void pack_a_m1_dense_interleave_kblock(const std::vector<float>& a,
                                                  uint32_t num_smc,
                                                  uint32_t words_per_smc,
                                                  uint32_t k_block,
                                                  std::vector<std::vector<uint8_t>>& smc_banks,
                                                  bool replicate = false);
    static void pack_bq_m1_dense_interleave_kblock(const std::vector<uint8_t>& bq_u4,
                                                   uint32_t num_smc,
                                                   uint32_t words_per_smc,
                                                   uint32_t k_block,
                                                   std::vector<std::vector<uint8_t>>& smc_banks);

    /** M=1：单 K_tile=256 的 1 word（4×fp32 = 该 SMC 4 列 ×scale，供 bank7 累加）。
     *  zp_col/scale_col 可为单组(64)或多组平铺(num_groups×64)；group_size=0 表示整 tile 共用单组。 */
    static bool compute_bank2_golden_m1_ktile(uint8_t smc_id,
                                              const std::vector<float>& a,
                                              const std::vector<uint8_t>& bq_u4,
                                              const std::vector<uint8_t>& zp_col,
                                              const std::vector<float>& scale_col,
                                              uint32_t k_block,
                                              std::vector<uint8_t>& bank2_out);
    static bool compute_bank2_golden_m1_ktile(uint8_t smc_id,
                                              const std::vector<float>& a,
                                              const std::vector<uint8_t>& bq_u4,
                                              const std::vector<uint8_t>& zp_all,
                                              const std::vector<float>& scale_all,
                                              uint32_t k_block,
                                              uint32_t group_size,
                                              std::vector<uint8_t>& bank2_out);

    // zp/scale 打包（路线A）：per-列复制成整字（zp:u8×16 / scale:fp16×8）+ 与 B 相同的
    // 2-word 间插分发到各 SMC。供 LSU 写 HBM，LDB 原样搬进 bank4(zp)/bank5(scale)。
    static void pack_zp_dense_interleave(const std::vector<uint8_t>& zp_col,
                                         uint32_t num_smc,
                                         uint32_t words_per_smc,
                                         std::vector<std::vector<uint8_t>>& smc_banks);
    static void pack_scale_dense_interleave(const std::vector<float>& scale_col,
                                            uint32_t num_smc,
                                            uint32_t words_per_smc,
                                            std::vector<std::vector<uint8_t>>& smc_banks);

    // 参考模型：单 K_chunk=32 的 bank2 前 4 word（每 word 4×fp32，addr 对应 row 0~3）。
    // k_block=0 → K[0:32]；与 fpadd RMW 写回 layout 一致（Phase-1 RTL 单趟 compute）。
    static bool compute_bank2_golden_kchunk(uint8_t smc_id,
                                            const std::vector<float>& a,
                                            const std::vector<uint8_t>& bq_u4,
                                            const std::vector<uint8_t>& zp_col,
                                            const std::vector<float>& scale_col,
                                            uint32_t k_block,
                                            std::vector<uint8_t>& bank2_out);

    // ---- fp16×fp16 ----
    // B：32×32 fp16 → 每 SMC 16×128b word（INT4 路径的 4×）；无 zp/scale。
    // 打包后经 32-word 块置换，每 SMC 拿连续 4 列 {4s..4s+3}，本地槽 n = 列 4s+(3-n)
    // （写回后字内字节升序 = 列升序）。n_stride/col_base：B 全图列宽与本 tile 列窗起点。
    static void pack_b_fp16_dense_interleave_kblock(const std::vector<uint16_t>& b_fp16,
                                                    uint32_t num_smc,
                                                    uint32_t words_per_smc,
                                                    uint32_t k_block,
                                                    std::vector<std::vector<uint8_t>>& smc_banks,
                                                    size_t n_stride = 64u,
                                                    size_t col_base = 0u);
    // M=1 fp16：B K_tile×32 = 8 段 K32 叠放（每段 128 word 全图）→ 2-word 间插 → 128 word/SMC。
    // n_stride/col_base：B 全图列宽与本 tile 列窗起点（LM-head N 切 tile 用）。
    static void pack_b_fp16_m1_dense_interleave_kblock(
        const std::vector<uint16_t>& b_fp16,
        uint32_t num_smc,
        uint32_t words_per_smc,
        uint32_t k_block,
        std::vector<std::vector<uint8_t>>& smc_banks,
        size_t n_stride = 64u,
        size_t col_base = 0u);
    /** M=8 fp16：8×32 tile 的 bank7 golden（word w = 行 w，字内 4 列 = 4s+(3-p)，字节升序）。
     *  列归属必须与 pack_b_fp16_dense_interleave_kblock 的置换一致。 */
    static bool compute_bank2_golden_fp16_kchunk(uint8_t smc_id,
                                                 const std::vector<float>& a,
                                                 const std::vector<float>& b,
                                                 uint32_t k_block,
                                                 std::vector<uint8_t>& bank2_out,
                                                 size_t n_stride = 64u,
                                                 size_t col_base = 0u);
    /** M=1 fp16：单 K_tile=256 的 1 word（4×fp32 = 该 SMC 4 列的 256-K 归约）。 */
    static bool compute_bank2_golden_fp16_m1_ktile(uint8_t smc_id,
                                                   const std::vector<float>& a,
                                                   const std::vector<float>& b,
                                                   uint32_t k_block,
                                                   std::vector<uint8_t>& bank2_out,
                                                   size_t n_stride = 64u,
                                                   size_t col_base = 0u);
    // A1（env MM_M1_GEMV_A1=1，仅 fp16 M=1）：tile 64 列，每 SMC 8 列 = 2 全真 out word。
    // B K_tile×64 = 8 段 ×(K32×64) 叠放（每段 256 word 全图）→ 64-word 块置换
    // → 2-word 间插 → 256 word/SMC；本地槽 n = 列 8s+4*(n/4)+(3-n%4)。
    static void pack_b_fp16_m1_a1_dense_interleave_kblock(
        const std::vector<uint16_t>& b_fp16,
        uint32_t num_smc,
        uint32_t words_per_smc,
        uint32_t k_block,
        std::vector<std::vector<uint8_t>>& smc_banks,
        size_t n_stride = 64u,
        size_t col_base = 0u);
    /** A1 M=1 fp16：单 K_tile=256 的 2 word（2×4×fp32 = 该 SMC 8 列的 256-K 归约，
     *  word j 第 m 个 fp32 = 列 8s+4j+m，无补零 pad）。 */
    static bool compute_bank2_golden_fp16_m1_a1_ktile(uint8_t smc_id,
                                                      const std::vector<float>& a,
                                                      const std::vector<float>& b,
                                                      uint32_t k_block,
                                                      std::vector<uint8_t>& bank2_out,
                                                      size_t n_stride = 64u,
                                                      size_t col_base = 0u);

private:
    MatmulF16Params parse_request(const app::AppOperatorRequest& req) const;
    static void validate_k(uint32_t k);
    OpInstructionsBase* compile_gemv_m1(const app::AppOperatorRequest& req, const MatmulF16Params& p);
    /** fp16×fp16：复用链路一/三，旁路链路二与 Phase B×scale（第一版仅 M=8）。 */
    OpInstructionsBase* compile_fp16_gemm(const app::AppOperatorRequest& req, const MatmulF16Params& p);
    /** GPTQ / fp16 共用 IQ 时间轴；由 para_quantized 分支链路二与 Phase B。 */
    OpInstructionsBase* compile_core(const app::AppOperatorRequest& req, const MatmulF16Params& p);
};

}  // namespace op
}  // namespace aiacc

#endif


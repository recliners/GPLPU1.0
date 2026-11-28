#ifndef MM_OP_H
#define MM_OP_H

#include <random>
#include <string>
#include <vector>

#include "../../app/app_json_parser.h"
#include "../common/op_base.h"
#include "../common/op_instructions_base.h"
#include "../common/op_registry.h"

namespace aiacc {
namespace op {

struct MmInstructions : public OpInstructionsBase {
    std::vector<IqInstructionFile> para_iq_files;
    uint32_t para_total_steps{1};
    uint32_t para_total_elements{1};

    std::vector<IqInstructionFile> get_iq_files() const override { return para_iq_files; }
    std::string get_operator_name() const override { return "Mm"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override { return {}; }
};

struct MmParams {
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
    /**
     * true  = GPTQ INT4（默认，现路径）
     * false = fp16×fp16（attention QKᵀ/PV / 将来 lm_head；无 zp/scale）
     * 请求参数 quantized / quant_mode，或环境变量 MM_QUANT=fp16|gptq
     */
    bool para_quantized{true};
};

/** M=1 契约常量（见 MM_M1_PLAN.md） */
constexpr uint32_t kMmM1KTile = 256u;
constexpr uint32_t kMmM1NTile = 32u;
constexpr uint32_t kMmM8KChunk = 32u;

// S5 统一算子入口（A 走链路 + B 本地 + MAC）。
// 由单一 compile 统一产出 S4 + S3 的 IQ 时间轴。
class MmOp : public OpBase {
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

    // ---- fp16×fp16（骨架；IQ 时间轴后续填）----
    // B：32×32 fp16 → 每 SMC 16×128b word（INT4 路径的 4×）；无 zp/scale。
    static void pack_b_fp16_dense_interleave_kblock(const std::vector<uint16_t>& b_fp16,
                                                    uint32_t num_smc,
                                                    uint32_t words_per_smc,
                                                    uint32_t k_block,
                                                    std::vector<std::vector<uint8_t>>& smc_banks);
    static bool compute_bank2_golden_fp16_kchunk(uint8_t smc_id,
                                                 const std::vector<float>& a,
                                                 const std::vector<float>& b,
                                                 uint32_t k_block,
                                                 std::vector<uint8_t>& bank2_out);

private:
    MmParams parse_request(const app::AppOperatorRequest& req) const;
    static void validate_k(uint32_t k);
    OpInstructionsBase* compile_gemv_m1(const app::AppOperatorRequest& req, const MmParams& p);
    /** fp16×fp16：复用链路一/三，旁路链路二与 Phase B×scale（第一版仅 M=8）。 */
    OpInstructionsBase* compile_fp16_gemm(const app::AppOperatorRequest& req, const MmParams& p);
    /** GPTQ / fp16 共用 IQ 时间轴；由 para_quantized 分支链路二与 Phase B。 */
    OpInstructionsBase* compile_mm_core(const app::AppOperatorRequest& req, const MmParams& p);
};

}  // namespace op
}  // namespace aiacc

#endif


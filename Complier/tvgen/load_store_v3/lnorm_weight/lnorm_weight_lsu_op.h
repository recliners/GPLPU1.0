#ifndef LNORM_WEIGHT_LSU_OP_H
#define LNORM_WEIGHT_LSU_OP_H

#include "../lsu_op_base.h"
#include "../../op/mul/mul_op.h"

namespace aiacc {
namespace lsu {

// lnorm_weight (RMSNorm 权重乘, aten::mul, FP16):out[r,c] = self[r,c] * weight[c]
//   每一行(4096)乘同一个 weight[4096];weight 跨行复用(广播)。
// 驻留连续布局:一片 DDR = [input区(M tile 紧排) | other区(weight 全 512w,只存一份) | output区]。
//   tile = 半行 = 2048 fp16 = 256 word(满 bank,不跨 bank);一行 = 2 tile。
//   global tile gt: row=gt/2, col_seg=gt%2;tile 乘 weight[col_seg*2048 : +2048]。
//   tile j 固定读 other 区第 (j%2) 段。M=126 为偶数、每次 base 递增 8*M 也是偶数，
//   因此所有 SMC 都有 global col_seg=gt%2 == j%2；weight 始终保持原始前/后半顺序。
// 广播实现:weight 只存一份(512w),M 个 tile 的 other-load 都指向这块共享区按 col_seg 索引,不展开。
class LnormWeightLsuOp : public LsuOpBase {
public:
    LnormWeightLsuOp() = default;
    ~LnormWeightLsuOp() override = default;

    std::string get_name() const override { return "lnorm_weight"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    static constexpr uint32_t FP16_PER_WORD  = 8;
    static constexpr uint16_t WORDS_PER_TILE = 256;                            // 满 bank
    static constexpr uint32_t FP16_PER_TILE  = WORDS_PER_TILE * FP16_PER_WORD; // 2048 = 半行
    static constexpr uint32_t DIM            = 4096;
    static constexpr uint32_t TILES_PER_ROW  = DIM / FP16_PER_TILE;            // 2
    static constexpr uint16_t OTHER_SEG_WORDS   = WORDS_PER_TILE;              // 256(半 weight)
    static constexpr uint32_t OTHER_CYCLE       = TILES_PER_ROW;               // 2
    static constexpr uint32_t OTHER_REGION_WORDS= DIM / FP16_PER_WORD;         // 512(全 weight)
    static constexpr uint32_t ROWS           = 1147;
    static constexpr uint32_t TOTAL_TILES    = ROWS * TILES_PER_ROW;           // 2294
};

} // namespace lsu
} // namespace aiacc

#endif // LNORM_WEIGHT_LSU_OP_H

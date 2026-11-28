#ifndef LNORM_RSQRT_LSU_OP_H
#define LNORM_RSQRT_LSU_OP_H

#include "../lsu_op_base.h"
#include "../../op/mul/mul_op.h"

namespace aiacc {
namespace lsu {

// LayerNorm ×rsqrt 的逐元素乘(FP32):out[gt] = self[gt] * other[row],row = gt / TILES_PER_ROW。
// 一个 tile = 256 word = 1024 fp32(满 bank);一行(4096 fp32)=4 tile,
// 同一行内所有 tile 乘同一个标量 other[row]。
// 实现:把行标量在 HBM 的 other 段里铺满1024份 → 纯逐元素乘,不用片上广播。
// 布局(bulk,每段 4KB=256 行对齐):input@0 / other@256 / output@512,tile_stride=768 word。
// 多-tile:一次仿真 K 个 tile,global tile gt = base_tile + smc*K + j。
class LnormRsqrtLsuOp : public LsuOpBase {
public:
    LnormRsqrtLsuOp() = default;
    ~LnormRsqrtLsuOp() override = default;

    std::string get_name() const override { return "lnorm_rsqrt"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    static constexpr uint16_t WORDS_PER_TILE = 256;                 // 满 bank
    static constexpr uint32_t FP32_PER_WORD  = 4;
    static constexpr uint32_t FP32_PER_TILE  = WORDS_PER_TILE * FP32_PER_WORD;  // 1024
    static constexpr uint32_t DIM            = 4096;
    static constexpr uint32_t TILES_PER_ROW  = DIM / FP32_PER_TILE;            // 4
    static constexpr uint32_t TOTAL_TILES    = 1147 * TILES_PER_ROW;           // 4588
};

} // namespace lsu
} // namespace aiacc

#endif // LNORM_RSQRT_LSU_OP_H

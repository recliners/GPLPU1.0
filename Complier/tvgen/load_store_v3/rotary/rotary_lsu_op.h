#ifndef ROTARY_LSU_OP_H
#define ROTARY_LSU_OP_H

#include "../lsu_op_base.h"
#include "../../op/mul/mul_op.h"

namespace aiacc {
namespace lsu {

// rotary (RoPE 的 aten::mul, FP16):out[t,h,d] = self[t,h,d] * other[t,d]
//   other 的 64 维在 32 个 head 上广播(片上 EMBED 重复读实现,period=8 word)。
// self[1147, 32head*64] = 1147*2048 fp16;other[1147,64] fp16。
// tile = 一个完整 token = 32 head*64 = 2048 fp16 = 256 word(满 bank)。
//   一个 token = 1 tile;global tile gt 就是 token。
//
// 驻留连续布局(一片 DDR):
//   [input区(M*256w 紧排) | other区(M*8w 紧排,每 tile 一份) | output区(M*256w 紧排)]
//   tile j: input @ j*256; other @ M*256 + j*8; output @ M*256 + M*8 + j*256。
// 广播:other 在 HBM 只存 8 word/tile,片上 para_other_bcast_period=8。
class RotaryLsuOp : public LsuOpBase {
public:
    RotaryLsuOp() = default;
    ~RotaryLsuOp() override = default;

    std::string get_name() const override { return "rotary"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    static constexpr uint32_t FP16_PER_WORD  = 8;
    static constexpr uint32_t HEAD_DIM       = 64;
    static constexpr uint32_t HEADS_PER_TILE = 32;                            // 完整 token
    static constexpr uint16_t WORDS_PER_TILE = HEADS_PER_TILE * HEAD_DIM / FP16_PER_WORD; // 256
    static constexpr uint32_t FP16_PER_TILE  = HEADS_PER_TILE * HEAD_DIM;      // 2048
    static constexpr uint16_t OTHER_WORDS    = HEAD_DIM / FP16_PER_WORD;       // 8 (64 fp16)
    static constexpr uint16_t BCAST_PERIOD   = OTHER_WORDS;                    // 8:每 8 word 回绕
    static constexpr uint32_t TILES_PER_TOKEN= 1;
    static constexpr uint32_t TOKENS         = 1147;
    static constexpr uint32_t TOTAL_TILES    = TOKENS * TILES_PER_TOKEN;       // 1147
    static constexpr uint32_t FP16_PER_TOKEN = 2048;
};

} // namespace lsu
} // namespace aiacc

#endif // ROTARY_LSU_OP_H

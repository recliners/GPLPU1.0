#ifndef LNORM_RSQRT_BCAST_LSU_OP_H
#define LNORM_RSQRT_BCAST_LSU_OP_H

#include "../lsu_op_base.h"
#include "../../op/mul/mul_op.h"

namespace aiacc {
namespace lsu {

// self[1147,4096] FP32 * other[1147] FP32, row-scalar broadcast.
// A full-bank tile contains 1024 FP32 (256 words), so each row is four tiles.
// The scalar is replicated into the four FP32 lanes of one 128-bit word.
//
// 驻留连续布局(一片 DDR):
//   [input(M*256w) | other(M*2w 紧排) | output(M*256w)]
//   tile j other @ M*256 + j*2 (2w: word0=标量×4lane, word1=LDBAXI padding)
class LnormRsqrtBcastLsuOp : public LsuOpBase {
public:
    std::string get_name() const override { return "lnorm_rsqrt_bcast"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;
    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    static constexpr uint16_t WORDS_PER_TILE = 256;
    static constexpr uint32_t FP32_PER_TILE = WORDS_PER_TILE * 4; // 1024
    static constexpr uint32_t DIM = 4096;
    static constexpr uint32_t TILES_PER_ROW = DIM / FP32_PER_TILE; // 4
    static constexpr uint32_t TOTAL_TILES = 1147 * TILES_PER_ROW;  // 4588
    // LDBAXI cannot complete a one-beat transfer in this RTL. Transfer two
    // words, but bcast_period=1 / scalar_loop makes compute repeatedly read only word 0.
    // Word 1 is transport padding and is never consumed by MulOp.
    static constexpr uint16_t OTHER_WORDS = 2;
    static constexpr uint16_t BCAST_PERIOD = 1;
};

} // namespace lsu
} // namespace aiacc

#endif

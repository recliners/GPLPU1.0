#ifndef ACT_FN_LSU_OP_H
#define ACT_FN_LSU_OP_H

#include "../lsu_op_base.h"
#include "../../op/mul/mul_op.h"

namespace aiacc {
namespace lsu {

// act_fn (SiluAndMul 的逐元素乘, aten::mul, FP16):out = self * other,两操作数都是全张量。
// 张量 [1147,11008] = 12626176 fp16,扁平逐元素;golden = fp16(f32(self)*f32(other)) = return.bin。
// 一个 tile = 256 word = 2048 fp16(满 bank)。
//
// 驻留连续布局(一片 DDR):
//   [input区(M*256w) | other区(M*256w) | output区(M*256w)]
//   tile j: input/other/output 各 @ j*256(相对本区基址)。
// 尾 tile 不足 2048 元素时补 0;verify 只比有效元素。
class ActFnLsuOp : public LsuOpBase {
public:
    ActFnLsuOp() = default;
    ~ActFnLsuOp() override = default;

    std::string get_name() const override { return "act_fn"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    static constexpr uint16_t WORDS_PER_TILE = 256;                 // 满 bank
    static constexpr uint32_t FP16_PER_WORD  = 8;
    static constexpr uint32_t FP16_PER_TILE  = WORDS_PER_TILE * FP16_PER_WORD;  // 2048
    static constexpr uint64_t TOTAL_ELEMS    = 12626176ULL;                     // 1147*11008
    static constexpr uint32_t TOTAL_TILES    = (TOTAL_ELEMS + FP16_PER_TILE - 1) / FP16_PER_TILE;  // 6166
};

} // namespace lsu
} // namespace aiacc

#endif // ACT_FN_LSU_OP_H

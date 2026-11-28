#ifndef ROTATE_HALF_OP_H
#define ROTATE_HALF_OP_H

/**
 * @file rotate_half_op.h
 * @brief RotateHalf 算子（RoPE 的旋转半区置换 + 符号翻转，FP16）
 *
 * 语义：对每 row（128 fp16 = 16 word，前 8 word=X1，后 8 word=X2）
 *   Y = cat(-X2, X1)
 *
 * 实现划分：
 *   - 半区交换（cat 置换）：在 LSU load 阶段用 LDB 分段寻址完成
 *     （DDR 高半 -> UR 低半，DDR 低半 -> UR 高半），见 load_store_v3/rotate_half。
 *   - 符号翻转：本层 compute，UR 线性读出后与掩码表做 LOGIC XOR
 *     （掩码低半 = 0x8000/lane -> 翻符号位；高半 = 0x0000 -> 不变）。
 *
 * 因此本层发出的 compute 指令流是完全线性的（与 mul_scalar v4.22 同构，
 * 只是把 FPMUL 换成 LOGIC）：UR_R0/R1 -> VIN0/VIN1 -> LOGIC -> VOUT0 -> UR_W0。
 *
 * 注意：本层只发 compute 段 IQ（UR_R0/UR_R1/VIN0/VIN1/VOUT0/rtovr×6/LOGIC/UR_W0），
 * load/store 段由 load_store_v3 的 RotateHalfLsuOp 生成。
 */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../../iq/modules/logical_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../common/op_instructions_base.h"
#include "rotate_half_op_constants.h"

namespace aiacc {
namespace op {

struct RotateHalfOpParams {
    // 每 tile（每 SMC）处理的 word 数；必须是 RH_ROW_WORDS(16) 的整数倍，<=256。
    uint32_t para_total_words{256};

    uint8_t para_input_bank{0};
    uint8_t para_input_addr{0};

    uint8_t para_mask_bank{1};
    uint8_t para_mask_addr{0};

    uint8_t para_output_bank{2};
    uint8_t para_output_addr{0};

    uint8_t para_smc_id_en{0};

    uint32_t para_compute_start_delay_insts{0};

    uint32_t rows() const { return para_total_words / RH_ROW_WORDS; }
};

struct RotateHalfOpInstructions : public OpInstructionsBase {
    std::vector<iq::UrCru> para_ur_read_crus;
    std::vector<iq::UrCru> para_ur_write_crus;

    // (target_port, src_id)
    std::vector<std::pair<uint8_t, uint8_t>> para_rtovr_routes;

    uint16_t para_logical_inst{0};
    uint8_t para_smc_id_en{0};

    uint32_t para_total_steps{0};
    uint32_t para_total_elements{0};
    uint32_t para_total_cycles{0};
    RotateHalfOpParams para_params;

    std::vector<IqInstructionFile> get_iq_files() const override;
    std::string get_operator_name() const override { return "RotateHalf"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override;
};

class RotateHalfOp {
public:
    std::string get_name() const { return "RotateHalf"; }
    RotateHalfOpInstructions compile(const RotateHalfOpParams& params);
};

void print_rotate_half_instructions(const RotateHalfOpInstructions& insts);

} // namespace op
} // namespace aiacc

#endif // ROTATE_HALF_OP_H

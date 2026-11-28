#ifndef MUL_OP_BANK_CONFLICT_H
#define MUL_OP_BANK_CONFLICT_H

/**
 * @file mul_op_bank_conflict.h
 * @brief Mul 算子 Bank 冲突解决模块
 *
 * Mul 有 2 个读端口（input/other）和 1 个写端口（output），共 3 个端口。
 * 使用图着色法（与 add 对齐）分配时间槽（Slot），避免同 Bank 同周期访问。
 */

#include <cstdint>
#include <vector>
#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

// 前向声明
struct MulOpParams;

// Bank 冲突信息结构（保留兼容）
struct MulBankConflictInfo {
    bool output_input_cf{false};
    bool input_other_cf{false};
    uint32_t read_phases_per_step{1};
};

MulBankConflictInfo analyze_bank_conflicts(const MulOpParams& params);
bool has_any_bank_conflict(const MulBankConflictInfo& info);

// ==========================================
// Slot 分配（与 add 对齐的图着色方案）
// ==========================================

// Bank 访问统计
struct MulBankAccessInfo {
    uint8_t bank{0};
    std::vector<uint8_t> tensor_ids;  // 0=input(r0), 1=other(r1), 2=output(w0)
};

// Slot 分配结果（Mul 专用，3 端口，无 alpha）
struct MulSlotAccess {
    uint8_t input_slot{0xFF};   // input 在哪个 slot 被读（0xFF=不读）
    uint8_t other_slot{0xFF};   // other 在哪个 slot 被读（0xFF=不读）
    uint8_t output_slot{0xFF};  // output 在哪个 slot 被写（0xFF=不写）
    bool has_compute{false};    // 该 slot 是否执行计算
};

/**
 * @brief 图着色法分配 Slot（与 add 对齐）
 * @param params      Mul 算子参数
 * @param slot_accesses 输出：每个 slot 的访问信息
 * @param port_slots    输出：每个端口的 slot 分配 [r0, r1, w0]
 * @return num_slots（1=无冲突，2-3=有冲突）
 */
uint8_t compute_slot_allocation_mul(const MulOpParams& params,
                                     std::vector<MulSlotAccess>& slot_accesses,
                                     uint8_t port_slots[3]);

} // namespace op
} // namespace aiacc

#endif // MUL_OP_BANK_CONFLICT_H

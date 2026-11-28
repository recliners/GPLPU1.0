#ifndef BITWISE_AND_OP_BANK_CONFLICT_H
#define BITWISE_AND_OP_BANK_CONFLICT_H

/**
 * @file bitwise_and_op_bank_conflict.h
 * @brief BitwiseAnd 算子 Bank 冲突解决模块
 *
 * BitwiseAnd 有 2 个读端口（input/scalar）和 1 个写端口（output），共 3 个端口。
 * 使用图着色法分配时间槽（Slot），避免同 Bank 同周期访问。
 * 与 Mul 完全一致。
 */

#include <cstdint>
#include <vector>
#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

// 前向声明
struct BitwiseAndParams;

// Bank 冲突信息结构
struct BitwiseAndBankConflictInfo {
    bool output_input_cf{false};
    bool input_scalar_cf{false};
    uint32_t read_phases_per_step{1};
};

BitwiseAndBankConflictInfo analyze_bank_conflicts(const BitwiseAndParams& params);
bool has_any_bank_conflict(const BitwiseAndBankConflictInfo& info);

// ==========================================
// Slot 分配
// ==========================================

struct BitwiseAndBankAccessInfo {
    uint8_t bank{0};
    std::vector<uint8_t> tensor_ids;  // 0=input(r0), 1=scalar(r1), 2=output(w0)
};

struct BitwiseAndSlotAccess {
    uint8_t input_slot{0xFF};
    uint8_t scalar_slot{0xFF};
    uint8_t output_slot{0xFF};
    bool has_compute{false};
};

/**
 * @brief 图着色法分配 Slot
 * @param params      BitwiseAnd 算子参数
 * @param slot_accesses 输出：每个 slot 的访问信息
 * @param port_slots    输出：每个端口的 slot 分配 [r0, r1, w0]
 * @return num_slots（1=无冲突，2-3=有冲突）
 */
uint8_t compute_slot_allocation_bwa(const BitwiseAndParams& params,
                                     std::vector<BitwiseAndSlotAccess>& slot_accesses,
                                     uint8_t port_slots[3]);

} // namespace op
} // namespace aiacc

#endif // BITWISE_AND_OP_BANK_CONFLICT_H

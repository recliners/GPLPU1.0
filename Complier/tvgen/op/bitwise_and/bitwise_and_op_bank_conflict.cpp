#include "bitwise_and_op_bank_conflict.h"
#include "bitwise_and_op.h"
#include <iostream>

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// Bank 冲突分析
// -----------------------------------------------------------------------------

BitwiseAndBankConflictInfo analyze_bank_conflicts(const BitwiseAndParams& params) {
    BitwiseAndBankConflictInfo info;
    info.output_input_cf = (params.para_output_bank == params.para_input_bank ||
                            params.para_output_bank == params.para_scalar_bank);
    info.input_scalar_cf = (params.para_input_bank == params.para_scalar_bank);
    info.read_phases_per_step = info.input_scalar_cf ? 2u : 1u;
    return info;
}

bool has_any_bank_conflict(const BitwiseAndBankConflictInfo& info) {
    return info.output_input_cf || info.input_scalar_cf;
}

// -----------------------------------------------------------------------------
// 图着色法 Slot 分配（从 Mul 移植，适配 BitwiseAnd 的 3 端口）
// -----------------------------------------------------------------------------

uint8_t compute_slot_allocation_bwa(const BitwiseAndParams& params,
                                     std::vector<BitwiseAndSlotAccess>& slot_accesses,
                                     uint8_t port_slots[3]) {
    slot_accesses.clear();

    // 初始化 port_slots：默认全在 slot 0
    for (int i = 0; i < 3; ++i) port_slots[i] = 0;

    // 统计每个 bank 的访问
    // tensor_id: 0=input(r0), 1=scalar(r1), 2=output(w0)
    std::vector<BitwiseAndBankAccessInfo> bank_accesses(8);
    for (uint8_t i = 0; i < 8; ++i) {
        bank_accesses[i].bank = i;
    }
    bank_accesses[params.para_input_bank].tensor_ids.push_back(0);
    bank_accesses[params.para_scalar_bank].tensor_ids.push_back(1);
    bank_accesses[params.para_output_bank].tensor_ids.push_back(2);

    // =====================================================================
    // 图着色：同一 Bank 的端口必须在不同 Slot
    // =====================================================================

    // Step 1: 构建冲突图（3×3 邻接矩阵）
    bool conflicts[3][3] = {};
    for (const auto& info : bank_accesses) {
        for (size_t i = 0; i < info.tensor_ids.size(); ++i) {
            for (size_t j = i + 1; j < info.tensor_ids.size(); ++j) {
                uint8_t a = info.tensor_ids[i];
                uint8_t b = info.tensor_ids[j];
                conflicts[a][b] = true;
                conflicts[b][a] = true;
            }
        }
    }

    // 检查是否有冲突
    bool has_conflict = false;
    for (int i = 0; i < 3 && !has_conflict; ++i)
        for (int j = i + 1; j < 3 && !has_conflict; ++j)
            if (conflicts[i][j]) has_conflict = true;

    if (!has_conflict) {
        // 无冲突：单 slot
        BitwiseAndSlotAccess slot0;
        slot0.input_slot = 0;
        slot0.scalar_slot = 0;
        slot0.output_slot = 0;
        slot0.has_compute = true;
        slot_accesses.push_back(slot0);
        return 1;
    }

    // Step 2: 贪心着色
    for (int p = 0; p < 3; ++p) {
        std::vector<bool> used(3, false);
        for (int q = 0; q < p; ++q) {
            if (conflicts[p][q]) {
                used[port_slots[q]] = true;
            }
        }
        uint8_t s = 0;
        while (s < 3 && used[s]) s++;
        port_slots[p] = s;
    }

    // Step 3: 计算 num_slots
    uint8_t max_slot = 0;
    for (int p = 0; p < 3; ++p) {
        if (port_slots[p] > max_slot) max_slot = port_slots[p];
    }
    uint8_t num_slots = max_slot + 1;

    // 构建 slot_accesses
    slot_accesses.resize(num_slots);
    for (auto& slot : slot_accesses) {
        slot.input_slot = 0xFF;
        slot.scalar_slot = 0xFF;
        slot.output_slot = 0xFF;
        slot.has_compute = false;
    }

    slot_accesses[port_slots[0]].input_slot = port_slots[0];
    slot_accesses[port_slots[1]].scalar_slot = port_slots[1];
    if (port_slots[2] < num_slots) {
        slot_accesses[port_slots[2]].output_slot = port_slots[2];
    }

    // 计算放在最后一个读 slot
    uint8_t max_read_slot = 0;
    for (int i = 0; i < 2; ++i) {
        if (port_slots[i] > max_read_slot) max_read_slot = port_slots[i];
    }
    slot_accesses[max_read_slot].has_compute = true;

    std::cout << "[Info] BitwiseAnd bank conflict: num_slots=" << (int)num_slots
              << ", port_slots=[r0=" << (int)port_slots[0]
              << ", r1=" << (int)port_slots[1]
              << ", w0=" << (int)port_slots[2] << "]\n";

    return num_slots;
}

} // namespace op
} // namespace aiacc

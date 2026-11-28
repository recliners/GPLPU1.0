#ifndef SUB_OP_BANK_CONFLICT_H
#define SUB_OP_BANK_CONFLICT_H

/**
 * @file sub_op_bank_conflict.h
 * @brief Sub operator bank conflict resolution module
 *
 * Detects and resolves UR bank access conflicts via multi-slot scheduling.
 */

#include <cstdint>
#include <vector>
#include "sub_op.h"

namespace aiacc {
namespace op {

// Bank access info structure
struct BankAccessInfo {
    uint8_t bank;
    std::vector<uint8_t> tensor_ids;  // 0=input, 1=other, 2=alpha, 3=output
};

/**
 * @brief Count accesses per bank
 * @param params Sub operator parameters
 * @param bank_accesses Output: per-bank access statistics
 */
void sub_count_bank_accesses(const SubOpParams& params,
                         std::vector<BankAccessInfo>& bank_accesses);

/**
 * @brief Compute the slot allocation that resolves bank conflicts
 * @param params Sub operator parameters
 * @param slot_accesses Output: per-slot access assignment
 * @param port_slots Output: per-port slot assignment [r0,r1,r2,w0]
 * @return Number of slots needed (1 = no conflict; 2-4 = conflicts, multi-slot required)
 */
uint8_t sub_compute_slot_allocation(const SubOpParams& params,
                                std::vector<SubOpInstructions::SlotAccess>& slot_accesses,
                                uint8_t port_slots[4]);

} // namespace op
} // namespace aiacc

#endif // SUB_OP_BANK_CONFLICT_H

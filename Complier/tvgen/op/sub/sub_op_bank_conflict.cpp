#include "sub_op_bank_conflict.h"
#include "sub_op.h"
#include <iostream>

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// Bank conflict resolution: conflict detection removed; conflict-free
// pass-through only
// -----------------------------------------------------------------------------

void sub_count_bank_accesses(const SubOpParams& params,
                         std::vector<BankAccessInfo>& bank_accesses) {
    // Statistics skipped; bank conflict checking is no longer performed
    bank_accesses.clear();
}

uint8_t sub_compute_slot_allocation(const SubOpParams& params,
                                std::vector<SubOpInstructions::SlotAccess>& slot_accesses,
                                uint8_t port_slots[4]) {

    // Initialize port_slots: everything defaults to slot 0
    for (int i = 0; i < 4; ++i) port_slots[i] = 0;

    // Force conflict-free: single slot
    slot_accesses.clear();
    SubOpInstructions::SlotAccess slot0;
    slot0.input_slot = 0;
    slot0.other_slot = 0;
    slot0.alpha_slot = 0;
    slot0.output_slot = 0;
    slot0.has_compute = true;
    slot_accesses.push_back(slot0);

    return 1;
}

} // namespace op
} // namespace aiacc

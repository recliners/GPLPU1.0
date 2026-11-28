#ifndef SUB_OP_UR_INST_H
#define SUB_OP_UR_INST_H

/**
 * @file sub_op_ur_inst.h
 * @brief Sub operator UR micro-instruction generation module
 *
 * Generates UR (Unified Register) read/write micro-instructions.
 */

#include <cstdint>
#include "../../iq/modules/ur_iq.h"
#include "sub_op.h"

namespace aiacc {
namespace op {

/**
 * @brief Generate a UR read instruction (single-slot mode)
 * @param para_params Sub operator parameters
 * @param para_step Current step index
 * @param para_cru Output: UR CRU structure
 */
void sub_gen_ur_read_inst(const SubOpParams& para_params,
                      uint32_t para_step,
                      iq::UrCru& para_cru);

/**
 * @brief Generate a UR read instruction (multi-slot mode)
 * @param para_params Sub operator parameters
 * @param para_step Current step index
 * @param slot_id Slot number
 * @param slot_access Access info of this slot
 * @param para_cru Output: UR CRU structure
 */
void sub_gen_ur_read_inst_slot(const SubOpParams& para_params,
                           uint32_t para_step,
                           uint8_t slot_id,
                           const SubOpInstructions::SlotAccess& slot_access,
                           iq::UrCru& para_cru);

/**
 * @brief Generate a UR write instruction (single-slot mode)
 * @param para_params Sub operator parameters
 * @param para_step Current step index
 * @param para_cru Output: UR CRU structure
 */
void sub_gen_ur_write_inst(const SubOpParams& para_params,
                       uint32_t para_step,
                       iq::UrCru& para_cru);

/**
 * @brief Generate a UR write instruction (multi-slot mode)
 * @param para_params Sub operator parameters
 * @param para_step Current step index
 * @param slot_id Slot number
 * @param slot_access Access info of this slot
 * @param para_cru Output: UR CRU structure
 */
void sub_gen_ur_write_inst_slot(const SubOpParams& para_params,
                            uint32_t para_step,
                            uint8_t slot_id,
                            const SubOpInstructions::SlotAccess& slot_access,
                            iq::UrCru& para_cru);

} // namespace op
} // namespace aiacc

#endif // SUB_OP_UR_INST_H

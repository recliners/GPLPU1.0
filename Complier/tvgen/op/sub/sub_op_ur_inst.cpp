#include "sub_op_ur_inst.h"
#include "sub_op.h"

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// UR micro-instruction generation (read / write)
// -----------------------------------------------------------------------------

void sub_gen_ur_read_inst(const SubOpParams& para_params,
                      uint32_t para_step,
                      iq::UrCru& para_cru) {
    para_cru.para_vld = true;

    // alpha broadcast: always read the same address
    const uint32_t alpha_step = 0;

    // Read port 0: input
    para_cru.para_raddr[0].bank = para_params.para_input_bank;
    para_cru.para_raddr[0].addr_word = para_params.para_input_addr + para_step;
    para_cru.para_re[0] = true;

    // Read port 1: other
    para_cru.para_raddr[1].bank = para_params.para_other_bank;
    para_cru.para_raddr[1].addr_word = para_params.para_other_addr + para_step;
    para_cru.para_re[1] = true;

    // Read port 2: alpha (broadcast)
    para_cru.para_raddr[2].bank = para_params.para_alpha_bank;
    para_cru.para_raddr[2].addr_word = para_params.para_alpha_addr + alpha_step;
    para_cru.para_re[2] = true;

    // Read port 3: unused
    para_cru.para_re[3] = false;

    // Write ports: unused (read instruction)
    para_cru.para_we[0] = false;
    para_cru.para_we[1] = false;
    para_cru.para_we[2] = false;
    para_cru.para_we[3] = false;
}

void sub_gen_ur_read_inst_slot(const SubOpParams& para_params,
                           uint32_t para_step,
                           uint8_t slot_id,
                           const SubOpInstructions::SlotAccess& slot_access,
                           iq::UrCru& para_cru) {
    para_cru.para_vld = true;

    // Invalidate all ports first
    para_cru.para_re[0] = false;
    para_cru.para_re[1] = false;
    para_cru.para_re[2] = false;
    para_cru.para_re[3] = false;
    para_cru.para_we[0] = false;
    para_cru.para_we[1] = false;
    para_cru.para_we[2] = false;
    para_cru.para_we[3] = false;

    // Enable only the read ports this slot needs, per slot_access
    // alpha broadcast: always read the same address
    const uint32_t alpha_step = 0;

    // Read port 0: input (if this slot reads input)
    if (slot_access.input_slot == slot_id) {
        para_cru.para_raddr[0].bank = para_params.para_input_bank;
        para_cru.para_raddr[0].addr_word = para_params.para_input_addr + para_step;
        para_cru.para_re[0] = true;
    }

    // Read port 1: other (if this slot reads other)
    if (slot_access.other_slot == slot_id) {
        para_cru.para_raddr[1].bank = para_params.para_other_bank;
        para_cru.para_raddr[1].addr_word = para_params.para_other_addr + para_step;
        para_cru.para_re[1] = true;
    }

    // Read port 2: alpha (if this slot reads alpha)
    if (slot_access.alpha_slot == slot_id) {
        para_cru.para_raddr[2].bank = para_params.para_alpha_bank;
        para_cru.para_raddr[2].addr_word = para_params.para_alpha_addr + alpha_step;
        para_cru.para_re[2] = true;
    }
}

void sub_gen_ur_write_inst(const SubOpParams& para_params,
                       uint32_t para_step,
                       iq::UrCru& para_cru) {
    para_cru.para_vld = true;

    // Read ports: unused (pure write instruction)
    para_cru.para_re[0] = false;
    para_cru.para_re[1] = false;
    para_cru.para_re[2] = false;
    para_cru.para_re[3] = false;

    // Write port 0: output
    para_cru.para_waddr[0].bank = para_params.para_output_bank;
    para_cru.para_waddr[0].addr_word = para_params.para_output_addr + para_step;
    para_cru.para_we[0] = true;
    para_cru.para_wbe[0] = 0xFFFF;  // all byte-enables set

    // Write ports 1/2/3: unused
    para_cru.para_we[1] = false;
    para_cru.para_we[2] = false;
    para_cru.para_we[3] = false;
}

void sub_gen_ur_write_inst_slot(const SubOpParams& para_params,
                            uint32_t para_step,
                            uint8_t slot_id,
                            const SubOpInstructions::SlotAccess& slot_access,
                            iq::UrCru& para_cru) {
    para_cru.para_vld = true;

    // Invalidate all ports first
    para_cru.para_re[0] = false;
    para_cru.para_re[1] = false;
    para_cru.para_re[2] = false;
    para_cru.para_re[3] = false;
    para_cru.para_we[0] = false;
    para_cru.para_we[1] = false;
    para_cru.para_we[2] = false;
    para_cru.para_we[3] = false;

    // Enable only the write ports this slot needs, per slot_access
    // Write port 0: output (if this slot writes output)
    if (slot_access.output_slot == slot_id) {
        para_cru.para_waddr[0].bank = para_params.para_output_bank;
        para_cru.para_waddr[0].addr_word = para_params.para_output_addr + para_step;
        para_cru.para_we[0] = true;
        para_cru.para_wbe[0] = 0xFFFF;  // all byte-enables set
    }
}

} // namespace op
} // namespace aiacc

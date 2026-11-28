#include "rotate_half_op_compute_inst.h"

#include "rotate_half_op.h"

namespace aiacc {
namespace op {

void rh_gen_logical_inst(const RotateHalfOpParams& params,
                         iq::LogicalCru& cru) {
    cru.para_inst_valid = true;
    cru.para_precision_32b = false;          // 16-bit：8 个 fp16 lane
    cru.para_opcode = iq::LogicalOp::XOR;    // 与 0x8000/0x0000 掩码异或
    cru.para_smc_id_en = params.para_smc_id_en;
}

} // namespace op
} // namespace aiacc

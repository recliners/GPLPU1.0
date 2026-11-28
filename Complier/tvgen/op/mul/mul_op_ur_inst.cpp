#include "mul_op_ur_inst.h"
#include "mul_op.h"

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// UR 微指令生成（读 / 写）
// -----------------------------------------------------------------------------

void gen_ur_read_inst(const MulOpParams& params,
                      uint32_t step,
                      iq::UrCru& cru) {
    cru.para_vld = true;

    // 读端口 0: input
    cru.para_raddr[0].bank      = params.para_input_bank;
    cru.para_raddr[0].addr_word = params.para_input_addr + step;
    cru.para_re[0] = true;

    // 读端口 1: other
    cru.para_raddr[1].bank      = params.para_other_bank;
    cru.para_raddr[1].addr_word = params.para_other_addr + step;
    cru.para_re[1] = true;

    // 读端口 2/3: 不使用
    cru.para_re[2] = false;
    cru.para_re[3] = false;

    // 写端口: 不使用（纯读指令）
    cru.para_we[0] = cru.para_we[1] = cru.para_we[2] = cru.para_we[3] = false;
}

void gen_ur_write_inst(const MulOpParams& params,
                       uint32_t step,
                       iq::UrCru& cru) {
    cru.para_vld = true;

    // 读端口: 不使用（纯写指令）
    cru.para_re[0] = cru.para_re[1] = cru.para_re[2] = cru.para_re[3] = false;

    // 写端口 0: output
    cru.para_waddr[0].bank      = params.para_output_bank;
    cru.para_waddr[0].addr_word = params.para_output_addr + step;
    cru.para_we[0] = true;
    cru.para_wbe[0] = 0xFFFF;  // 全字节使能

    // 写端口 1/2/3: 不使用
    cru.para_we[1] = cru.para_we[2] = cru.para_we[3] = false;
}

} // namespace op
} // namespace aiacc

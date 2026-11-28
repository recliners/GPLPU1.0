#include "rsqrt_op_ur_inst.h"
#include "rsqrt_op.h"
#include "rsqrt_op_constants.h"

namespace aiacc {
namespace op {

using namespace rsqrt;

// -----------------------------------------------------------------------------
// 读端口 0: input x（每步每迭代读 1 次）
// -----------------------------------------------------------------------------
void rsqrt_gen_ur_read_port0(const RsqrtOpParams& params,
                              uint32_t step,
                              iq::UrCru& cru) {
    cru = {};
    cru.para_vld = true;
    cru.para_raddr[0].bank = params.para_x_bank;
    cru.para_raddr[0].addr_word = params.para_x_addr + step;
    cru.para_re[0] = true;
    cru.para_re[1] = false;
    cru.para_re[2] = false;
    cru.para_re[3] = false;
    cru.para_we[0] = false;
    cru.para_we[1] = false;
    cru.para_we[2] = false;
    cru.para_we[3] = false;
}

// -----------------------------------------------------------------------------
// 读端口 1: y（当前估计值）
// -----------------------------------------------------------------------------
void rsqrt_gen_ur_read_port1(uint8_t bank, uint32_t addr,
                              iq::UrCru& cru) {
    cru = {};
    cru.para_vld = true;
    cru.para_re[0] = false;
    cru.para_raddr[1].bank = bank;
    cru.para_raddr[1].addr_word = addr;
    cru.para_re[1] = true;
    cru.para_re[2] = false;
    cru.para_re[3] = false;
    cru.para_we[0] = false;
    cru.para_we[1] = false;
    cru.para_we[2] = false;
    cru.para_we[3] = false;
}

// -----------------------------------------------------------------------------
// 读端口 2: 常数（1.5 或 0.5）
// -----------------------------------------------------------------------------
void rsqrt_gen_ur_read_port2(uint8_t bank, uint32_t addr,
                              iq::UrCru& cru) {
    cru = {};
    cru.para_vld = true;
    cru.para_re[0] = false;
    cru.para_re[1] = false;
    cru.para_raddr[2].bank = bank;
    cru.para_raddr[2].addr_word = addr;
    cru.para_re[2] = true;
    cru.para_re[3] = false;
    cru.para_we[0] = false;
    cru.para_we[1] = false;
    cru.para_we[2] = false;
    cru.para_we[3] = false;
}

// -----------------------------------------------------------------------------
// 写端口 0: y_next / output
// -----------------------------------------------------------------------------
void rsqrt_gen_ur_write_port0(uint8_t bank, uint32_t addr,
                               iq::UrCru& cru) {
    cru = {};
    cru.para_vld = true;
    cru.para_re[0] = false;
    cru.para_re[1] = false;
    cru.para_re[2] = false;
    cru.para_re[3] = false;

    cru.para_waddr[0].bank = bank;
    cru.para_waddr[0].addr_word = addr;
    cru.para_we[0] = true;
    cru.para_wbe[0] = 0xFFFF;

    cru.para_we[1] = false;
    cru.para_we[2] = false;
    cru.para_we[3] = false;
}

} // namespace op
} // namespace aiacc

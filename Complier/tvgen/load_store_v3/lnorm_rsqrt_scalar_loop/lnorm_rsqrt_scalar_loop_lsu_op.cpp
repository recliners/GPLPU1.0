#include "lnorm_rsqrt_scalar_loop_lsu_op.h"

namespace aiacc {
namespace lsu {

std::vector<op::IqInstructionFile>
LnormRsqrtScalarLoopLsuOp::generate_compute_iq_files() const {
    op::MulOpParams params;
    params.para_n = 1;
    params.para_c = 1;
    params.para_h = 1;
    params.para_w = FP32_PER_TILE;
    params.para_dtype = op::MulDataType::FP32;
    params.para_input_bank = desc_.inputs.at("input").bank;
    params.para_input_addr =
        static_cast<uint8_t>(desc_.inputs.at("input").word_offset);
    params.para_other_bank = desc_.inputs.at("other").bank;
    params.para_other_addr =
        static_cast<uint8_t>(desc_.inputs.at("other").word_offset);
    params.para_output_bank = desc_.output.bank;
    params.para_output_addr =
        static_cast<uint8_t>(desc_.output.word_offset);

    params.para_other_bcast_period = 0;
    params.para_other_scalar_repeat = true;

    op::MulOp mul_op;
    return mul_op.compile(params).get_iq_files();
}

} // namespace lsu
} // namespace aiacc

#include "div_scalar_op_compute_inst.h"
#include "div_scalar_op_constants.h"

namespace aiacc {
namespace op {

void ds_gen_fpmul_inst(const DivScalarParams& params, iq::FpMulCru& cru) {
    cru.para_inst_valid = true;
    cru.para_src_precision_is_32b = (params.para_dtype == DivScalarDataType::FP32);
    cru.para_dst_precision_is_32b = (params.para_dtype == DivScalarDataType::FP32);
}

} // namespace op
} // namespace aiacc

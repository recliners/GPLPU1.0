#include "mul_op_compute_inst.h"
#include "mul_op.h"

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// 计算单元微指令生成（FPMUL）
// -----------------------------------------------------------------------------

void gen_fpmul_inst(const MulOpParams& params, iq::FpMulCru& cru) {
    cru.para_inst_valid = true;
    // 根据数据类型选择 32b / 16b 精度
    bool is_32b = (params.para_dtype == MulDataType::FP32);
    cru.para_src_precision_is_32b = is_32b;
    cru.para_dst_precision_is_32b = is_32b;
}

} // namespace op
} // namespace aiacc

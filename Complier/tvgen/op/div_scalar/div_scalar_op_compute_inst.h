#ifndef DIV_SCALAR_OP_COMPUTE_INST_H
#define DIV_SCALAR_OP_COMPUTE_INST_H

#include "div_scalar_op.h"

namespace aiacc {
namespace op {

/**
 * @brief 生成 FPMUL 计算指令
 */
void ds_gen_fpmul_inst(const DivScalarParams& params, iq::FpMulCru& cru);

} // namespace op
} // namespace aiacc

#endif // DIV_SCALAR_OP_COMPUTE_INST_H

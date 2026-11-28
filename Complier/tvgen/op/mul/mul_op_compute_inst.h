#ifndef MUL_OP_COMPUTE_INST_H
#define MUL_OP_COMPUTE_INST_H

/**
 * @file mul_op_compute_inst.h
 * @brief Mul 算子计算单元微指令生成模块
 *
 * 负责生成计算单元（FPMUL）的微指令。
 * Mul 仅使用 FPMUL（无 FPADD）。
 */

#include "../../iq/modules/fpmul_iq.h"

namespace aiacc {
namespace op {

// 前向声明
struct MulOpParams;

/**
 * @brief 生成 FPMUL 指令（浮点乘法）
 * @param params Mul 算子参数（用于判断 FP32/FP16 精度）
 * @param cru    输出的 FpMul CRU 结构
 */
void gen_fpmul_inst(const MulOpParams& params, iq::FpMulCru& cru);

} // namespace op
} // namespace aiacc

#endif // MUL_OP_COMPUTE_INST_H

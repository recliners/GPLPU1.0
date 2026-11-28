#ifndef MUL_OP_RTOVR_INST_H
#define MUL_OP_RTOVR_INST_H

/**
 * @file mul_op_rtovr_inst.h
 * @brief Mul 算子 RtoVR 路由微指令生成模块
 *
 * 负责生成 RtoVR（Register to Vector Register）路由微指令。
 *
 * 数据流：
 *   阶段1: input(UR_RDATA_0) → FPMUL_S0, other(UR_RDATA_1) → FPMUL_S1
 *   阶段2: fpmul_d(DR_FPMUL_D) → UVR_WDATA_0
 */

#include "../../iq/modules/rtovr_iq.h"
#include "mul_op_constants.h"

namespace aiacc {
namespace op {

/**
 * @brief 生成 RtoVR 路由：input, other → FPMUL（阶段1）
 * @param cru 输出的 RtoVR CRU 结构
 */
void mul_gen_rtovr_to_fpmul(iq::RtoVrCru& cru);

/**
 * @brief 生成 RtoVR 路由：fpmul_d → UVR_WDATA_0（阶段2）
 * @param cru 输出的 RtoVR CRU 结构
 */
void mul_gen_rtovr_fpmul_to_ur(iq::RtoVrCru& cru);

} // namespace op
} // namespace aiacc

#endif // MUL_OP_RTOVR_INST_H

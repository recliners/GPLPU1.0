#ifndef BITWISE_AND_OP_RTOVR_INST_H
#define BITWISE_AND_OP_RTOVR_INST_H

/**
 * @file bitwise_and_op_rtovr_inst.h
 * @brief BitwiseAnd 算子 RtoVR 路由微指令生成模块
 *
 * 数据流：
 *   阶段1: input(UR_RDATA_0) → LOGIC_S0, scalar(UR_RDATA_1) → LOGIC_S1
 *   阶段2: logic_d(DR_LOGIC_D) → UVR_WDATA_0
 */

#include "../../iq/modules/rtovr_iq.h"
#include "bitwise_and_op_constants.h"

namespace aiacc {
namespace op {

/**
 * @brief 生成 RtoVR 路由：input, scalar → LOGICAL（阶段1）
 * @param cru 输出的 RtoVR CRU 结构
 */
void bwa_gen_rtovr_to_logic(iq::RtoVrCru& cru);

/**
 * @brief 生成 RtoVR 路由：logic_d → UVR_WDATA_0（阶段2）
 * @param cru 输出的 RtoVR CRU 结构
 */
void bwa_gen_rtovr_logic_to_ur(iq::RtoVrCru& cru);

} // namespace op
} // namespace aiacc

#endif // BITWISE_AND_OP_RTOVR_INST_H

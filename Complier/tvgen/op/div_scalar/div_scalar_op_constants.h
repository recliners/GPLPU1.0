#ifndef DIV_SCALAR_OP_CONSTANTS_H
#define DIV_SCALAR_OP_CONSTANTS_H

/**
 * @file div_scalar_op_constants.h
 * @brief DivScalar 算子常量定义：RtoVR 端口编号映射
 */

#include <cstdint>

namespace aiacc {
namespace op {

// 输入编号 (DR/UR → RtoVR) - 共64路输入
constexpr uint8_t DIV_SCALAR_RTOVR_IN_DR_FPMUL_D  = 3;   // FPMUL 结果 (DR_FPMUL_D=3)
constexpr uint8_t DIV_SCALAR_RTOVR_IN_UR_RDATA_0  = 30;  // UR_RDATA_0 (Tensor input)
constexpr uint8_t DIV_SCALAR_RTOVR_IN_UR_RDATA_1  = 31;  // UR_RDATA_1 (Scalar inv_D)

// 输出编号 (RtoVR → DVR/UVR) - 共40路输出
constexpr uint8_t DIV_SCALAR_RTOVR_OUT_DVR_FPMUL_S0  = 3;   // → FPMUL s0 (Tensor)
constexpr uint8_t DIV_SCALAR_RTOVR_OUT_DVR_FPMUL_S1  = 4;   // → FPMUL s1 (Scalar)
constexpr uint8_t DIV_SCALAR_RTOVR_OUT_UVR_WDATA_0   = 35;  // → UR 写回

// 流水线参数
constexpr uint32_t DIV_SCALAR_FPMUL_LATENCY = 4;

} // namespace op
} // namespace aiacc

#endif // DIV_SCALAR_OP_CONSTANTS_H

#ifndef BITWISE_AND_OP_CONSTANTS_H
#define BITWISE_AND_OP_CONSTANTS_H

/**
 * @file bitwise_and_op_constants.h
 * @brief BitwiseAnd 算子常量定义：RtoVR 端口编号映射
 *
 * 定义硬件文档中的端口编号到软件枚举的映射关系
 * 必须与 smc_simulator/datapath/constants.py 中的枚举保持一致
 */

#include <cstdint>

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// RtoVR 端口编号：硬件文档到软件枚举的映射
// -----------------------------------------------------------------------------

// 输入编号 (DR/UR → RtoVR) - 共64路输入
constexpr uint8_t BWA_RTOVR_IN_DR_LOGIC_D  = 10;  // LOGICAL 输出 (DR_LOGIC_D=10, from constants.py)
constexpr uint8_t BWA_RTOVR_IN_DR_VIN0_D   = 11;  // VIN0 流水寄存器输出
constexpr uint8_t BWA_RTOVR_IN_DR_VIN1_D   = 12;  // VIN1 流水寄存器输出
constexpr uint8_t BWA_RTOVR_IN_DR_VOUT0_D  = 13;  // VOUT0 流水寄存器输出
constexpr uint8_t BWA_RTOVR_IN_UR_RDATA_0  = 30;  // UR_RDATA_0 (Tensor input)
constexpr uint8_t BWA_RTOVR_IN_UR_RDATA_1  = 31;  // UR_RDATA_1 (Scalar, 广播后)

// 输出编号 (RtoVR → DVR/UVR) - 共40路输出
constexpr uint8_t BWA_RTOVR_OUT_DVR_LOGIC_S0  = 11;  // → LOGICAL s0 (Tensor)
constexpr uint8_t BWA_RTOVR_OUT_DVR_LOGIC_S1  = 12;  // → LOGICAL s1 (Scalar)
constexpr uint8_t BWA_RTOVR_OUT_DVR_VIN0_S    = 14;  // VIN0 输入侧
constexpr uint8_t BWA_RTOVR_OUT_DVR_VIN1_S    = 15;  // VIN1 输入侧
constexpr uint8_t BWA_RTOVR_OUT_DVR_VOUT0_S   = 16;  // VOUT0 输入侧
constexpr uint8_t BWA_RTOVR_OUT_UVR_WDATA_0   = 35;  // → UR 写回

// VIN0/VIN1/VOUT0 的使能 IQ 编号 68/69/70 为 v4.17 RTL 固定映射，
// 统一定义在公共头 iq/iq_id_defs.h（aiacc::iq::IQ_ID_VIN0/VIN1/VOUT0），
// 本文件不重复定义（与 sub/mul 的做法一致）。VIN CRU 为 {smc_id_en, vld}。

} // namespace op
} // namespace aiacc

#endif // BITWISE_AND_OP_CONSTANTS_H

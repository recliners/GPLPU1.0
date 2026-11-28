#ifndef MUL_OP_CONSTANTS_H
#define MUL_OP_CONSTANTS_H

/**
 * @file mul_op_constants.h
 * @brief Mul 算子常量定义：RtoVR 端口编号映射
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
// 必须与 smc_simulator/datapath/constants.py 中的 RtoVRInputSource 保持一致：
//   DR_FPMUL_D = 3, DR_VIN0_D = 11, DR_VIN1_D = 12, DR_VOUT0_D = 13,
//   UR_RDATA_0 = 30, UR_RDATA_1 = 31.
constexpr uint8_t RTOVR_IN_DR_FPMUL_D  = 3;   // FPMUL 输出
constexpr uint8_t RTOVR_IN_DR_VIN0_D   = 11;  // VIN0 流水寄存器输出
constexpr uint8_t RTOVR_IN_DR_VIN1_D   = 12;  // VIN1 流水寄存器输出
constexpr uint8_t RTOVR_IN_DR_VOUT0_D  = 13;  // VOUT0 流水寄存器输出
constexpr uint8_t RTOVR_IN_UR_RDATA_0  = 30;  // UR_RDATA_0 (input)
constexpr uint8_t RTOVR_IN_UR_RDATA_1  = 31;  // UR_RDATA_1 (other)

// 输出编号 (RtoVR → DVR/UVR) - 共40路输出
// 必须与 smc_simulator/datapath/constants.py 中的 RtoVROutput 保持一致：
//   DVR_FPMUL_S0 = 3, DVR_FPMUL_S1 = 4,
//   DVR_VIN0_S = 14, DVR_VIN1_S = 15, DVR_VOUT0_S = 16,
//   UVR_WDATA_0 = 35.
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S0  = 3;   // DVR_FPMUL_S0 (input)
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S1  = 4;   // DVR_FPMUL_S1 (other)
constexpr uint8_t RTOVR_OUT_DVR_VIN0_S    = 14;  // VIN0 输入侧
constexpr uint8_t RTOVR_OUT_DVR_VIN1_S    = 15;  // VIN1 输入侧
constexpr uint8_t RTOVR_OUT_DVR_VOUT0_S   = 16;  // VOUT0 输入侧
constexpr uint8_t RTOVR_OUT_UVR_WDATA_0   = 35;  // UVR_WDATA_0

// VIN0/VIN1/VOUT0 的使能 IQ 编号 68/69/70 为 v4.17 RTL 固定映射，
// 统一定义在公共头 iq/iq_id_defs.h（aiacc::iq::IQ_ID_VIN0/VIN1/VOUT0），
// 本文件不再重复定义（与 sub_op_constants.h 的做法一致）。VIN CRU 为 {smc_id_en, vld}。

} // namespace op
} // namespace aiacc

#endif // MUL_OP_CONSTANTS_H

#ifndef SUB_OP_CONSTANTS_H
#define SUB_OP_CONSTANTS_H

/**
 * @file sub_op_constants.h
 * @brief Sub operator constants: RtoVR port number mapping
 *
 * Maps the port numbers from the hardware documentation to software enums.
 */

#include <cstdint>

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// RtoVR port numbers: hardware documentation to software enum mapping
// -----------------------------------------------------------------------------

// Input numbers (DR/UR -> RtoVR) - 64 input lanes total
// Must stay consistent with RtoVRInputSource in smc_simulator/datapath/constants.py:
//   DR_FPMUL_D = 3, DR_FPADD_D = 4,
//   UR_RDATA_0 = 30, UR_RDATA_1 = 31, UR_RDATA_2 = 32, UR_RDATA_3 = 33.
constexpr uint8_t RTOVR_IN_DR_FPMUL_D  = 3;   // DR_FPMUL_D
constexpr uint8_t RTOVR_IN_DR_FPADD_D  = 4;   // DR_FPADD_D
constexpr uint8_t RTOVR_IN_DR_VIN0_D   = 11;  // VIN0 pipeline reg
constexpr uint8_t RTOVR_IN_DR_VIN1_D   = 12;  // VIN1 pipeline reg
constexpr uint8_t RTOVR_IN_DR_VOUT0_D  = 13;  // VOUT0 pipeline reg
constexpr uint8_t RTOVR_IN_UR_RDATA_0  = 30;  // UR_RDATA_0 (input)
constexpr uint8_t RTOVR_IN_UR_RDATA_1  = 31;  // UR_RDATA_1 (other / tmp)
constexpr uint8_t RTOVR_IN_UR_RDATA_2  = 32;  // UR_RDATA_2 (alpha)

// Output numbers (RtoVR -> DVR/UVR) - 40 output lanes total
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S0  = 3;   // DVR_FPMUL_S0
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S1  = 4;   // DVR_FPMUL_S1
constexpr uint8_t RTOVR_OUT_DVR_FPADD_S0  = 5;   // DVR_FPADD_S0
constexpr uint8_t RTOVR_OUT_DVR_FPADD_S1  = 6;   // DVR_FPADD_S1
constexpr uint8_t RTOVR_OUT_DVR_VIN0_S    = 14;  // VIN0
constexpr uint8_t RTOVR_OUT_DVR_VIN1_S    = 15;  // VIN1
constexpr uint8_t RTOVR_OUT_DVR_VOUT0_S   = 16;  // VOUT0
constexpr uint8_t RTOVR_OUT_UVR_WDATA_0   = 35;  // UVR_WDATA_0

// VIN0/VIN1/VOUT0 的 IQ 编号 68/69/70 为 v4.17 RTL 固定映射，
// 统一定义在公共头 iq/iq_id_defs.h（aiacc::iq::IQ_ID_VIN0/VIN1/VOUT0），
// 本文件不再重复定义。VIN CRU 为 {smc_id_en, vld}。
constexpr uint8_t  SUB_TMP_BANK    = 4;  // alpha*other staging bank (sparse 2-VIN limit)

} // namespace op
} // namespace aiacc

#endif // SUB_OP_CONSTANTS_H

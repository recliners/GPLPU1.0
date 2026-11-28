#ifndef POW_OP_CONSTANTS_H
#define POW_OP_CONSTANTS_H

#include <cstdint>

namespace aiacc {
namespace op {

// RtoVR 输入编号（src_id）
constexpr uint8_t RTOVR_IN_DR_FPMUL_D = 3;   // FPMUL 输出
constexpr uint8_t RTOVR_IN_UR_RDATA_0 = 30;  // UR 读端口 0
constexpr uint8_t RTOVR_IN_DR_VIN0_D = 11;   // VIN0 输出
constexpr uint8_t RTOVR_IN_DR_VIN1_D = 12;   // VIN1 输出
constexpr uint8_t RTOVR_IN_DR_VOUT0_D = 13;  // VOUT0 输出

// RtoVR 输出编号（目标端口）
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S0 = 3;   // FPMUL src0
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S1 = 4;   // FPMUL src1
constexpr uint8_t RTOVR_OUT_UVR_WDATA_0  = 35;  // UR 写端口 0
constexpr uint8_t RTOVR_OUT_DVR_VIN0_S = 14;    // VIN0 输入
constexpr uint8_t RTOVR_OUT_DVR_VIN1_S = 15;    // VIN1 输入
constexpr uint8_t RTOVR_OUT_DVR_VOUT0_S = 16;   // VOUT0 输入

}  // namespace op
}  // namespace aiacc

#endif  // POW_OP_CONSTANTS_H

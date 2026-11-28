#ifndef ROTATE_HALF_OP_CONSTANTS_H
#define ROTATE_HALF_OP_CONSTANTS_H

/**
 * @file rotate_half_op_constants.h
 * @brief RotateHalf 算子常量：RtoVR 端口编号（对齐 v4.22 稀疏连接矩阵）
 *
 * 稀疏连接（以 run/sub-v422 的 RtoVR.v 为准，USE_FPGA_IP 分支）：
 *   DVR_VIN0_S/VIN1_S  只接受 UR_RDATA_0..3          (EN_14/15 = 0x03C0000000)
 *   DVR_LOGIC_S0/S1    接受 DR_VIN0_D(11)/DR_VIN1_D(12) 等 (EN_11/12 = 0x1FDB)
 *   DVR_VOUT0_S        接受全部计算单元 DR，含 DR_LOGIC_D(10) (EN_16 = 0x07FF)
 *   UVR_WDATA_0..3     接受 DR_VOUT0_D(13)/ADDTREE8/SHIFTUP   (EN_35..38)
 *
 * 因此数据通路必须是：
 *   UR_RDATA -> VIN0/VIN1 -> LOGIC -> VOUT0 -> UVR_WDATA
 * （UR 直连 LOGIC、LOGIC 直连 UVR 在稀疏矩阵下均非法。）
 */

#include <cstdint>

namespace aiacc {
namespace op {

// 输入编号 (DR/UR → RtoVR)：与 v422 RtoVR.v IN_IDX 一致
constexpr uint8_t RH_RTOVR_IN_DR_LOGIC_D  = 10;  // DR_LOGIC_D
constexpr uint8_t RH_RTOVR_IN_DR_VIN0_D   = 11;  // DR_VIN0_D
constexpr uint8_t RH_RTOVR_IN_DR_VIN1_D   = 12;  // DR_VIN1_D
constexpr uint8_t RH_RTOVR_IN_DR_VOUT0_D  = 13;  // DR_VOUT0_D
constexpr uint8_t RH_RTOVR_IN_UR_RDATA_0  = 30;  // UR_RDATA_0 (input，load 时已做半区交换)
constexpr uint8_t RH_RTOVR_IN_UR_RDATA_1  = 31;  // UR_RDATA_1 (mask：低半 0x8000/高半 0x0000)

// 输出编号 (RtoVR → DVR/UVR)：与 v422 RtoVR.v OUT_IDX 一致
constexpr uint8_t RH_RTOVR_OUT_DVR_LOGIC_S0 = 11;  // DVR_LOGIC_S0
constexpr uint8_t RH_RTOVR_OUT_DVR_LOGIC_S1 = 12;  // DVR_LOGIC_S1
constexpr uint8_t RH_RTOVR_OUT_DVR_VIN0_S   = 14;  // DVR_VIN0_S
constexpr uint8_t RH_RTOVR_OUT_DVR_VIN1_S   = 15;  // DVR_VIN1_S
constexpr uint8_t RH_RTOVR_OUT_DVR_VOUT0_S  = 16;  // DVR_VOUT0_S
constexpr uint8_t RH_RTOVR_OUT_UVR_WDATA_0  = 35;  // UVR_WDATA_0

// v4.22 把原保留 IQ 槽位映射为 VIN/VOUT 控制（同 mul_scalar）
constexpr uint32_t RH_IQ_ID_VIN0  = 68;
constexpr uint32_t RH_IQ_ID_VIN1  = 69;
constexpr uint32_t RH_IQ_ID_VOUT0 = 70;
constexpr uint16_t RH_VIN_VOUT_CODE_BITS = 7;

// 一个 row = head_dim 128 fp16 = 16 word；半区 = 8 word
constexpr uint32_t RH_ROW_WORDS  = 16;
constexpr uint32_t RH_HALF_WORDS = 8;

} // namespace op
} // namespace aiacc

#endif // ROTATE_HALF_OP_CONSTANTS_H

#ifndef RSQRT_OP_CONSTANTS_H
#define RSQRT_OP_CONSTANTS_H

/**
 * @file rsqrt_op_constants.h
 * @brief Rsqrt 算子常量定义：RtoVR 端口编号和调度参数
 */

#include <cstdint>

namespace aiacc {
namespace op {
namespace rsqrt {

// 本地 8bit code 上的有效标志
constexpr uint8_t VLD_BIT = 0x80;

// 输入编号 (DR/UR → RtoVR)
constexpr uint8_t RTOVR_IN_DR_FPMUL_D   = 3;   // FPMUL 结果
constexpr uint8_t RTOVR_IN_DR_FPADD_D   = 4;   // FPADD 结果
constexpr uint8_t RTOVR_IN_UR_RDATA_0   = 30;  // UR 读端口 0 (input x)
constexpr uint8_t RTOVR_IN_UR_RDATA_1   = 31;  // UR 读端口 1 (y)
constexpr uint8_t RTOVR_IN_UR_RDATA_2   = 32;  // UR 读端口 2 (const 1.5/0.5)

// 输出编号 (RtoVR → DVR/UVR)
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S0   = 3;   // FPMUL src0
constexpr uint8_t RTOVR_OUT_DVR_FPMUL_S1   = 4;   // FPMUL src1
constexpr uint8_t RTOVR_OUT_DVR_FPADD_S0   = 5;   // FPADD src0
constexpr uint8_t RTOVR_OUT_DVR_FPADD_S1   = 6;   // FPADD src1
constexpr uint8_t RTOVR_OUT_UVR_WDATA_0    = 35;  // UR 写端口 0

// 调度参数。
// 已包含 IQ 发射、RtoVR、DVR/UVR 寄存和计算流水的
constexpr uint32_t FPMUL_LATENCY  = 4;
constexpr uint32_t FPADD_LATENCY  = 4;
constexpr uint32_t BATCH          = 1;   // 每次处理 1 个 128-bit word

// 单次牛顿迭代块长度。有效计算到 B+28，末尾留 2 拍给原地写回后再读。
constexpr uint32_t CYCLES_PER_ITERATION = 31;

// 默认牛顿迭代次数
constexpr uint32_t DEFAULT_NEWTON_ITERS = 3;

// 计算一个 step 内所有迭代的总周期数
inline uint32_t compute_total_cycles(uint32_t iters) {
    if (iters == 0) iters = DEFAULT_NEWTON_ITERS;
    return iters * CYCLES_PER_ITERATION;
}

} // namespace rsqrt
} // namespace op
} // namespace aiacc

#endif // RSQRT_OP_CONSTANTS_H

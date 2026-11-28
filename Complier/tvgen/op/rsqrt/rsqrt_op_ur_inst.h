#ifndef RSQRT_OP_UR_INST_H
#define RSQRT_OP_UR_INST_H

/**
 * @file rsqrt_op_ur_inst.h
 * @brief Rsqrt UR 微指令生成（读端口0/1/2、写端口0）
 *
 * 读端口分配：
 *   port 0: input x（每步每迭代读 1 次）
 *   port 1: y（当前估计值，每步每迭代读 1 次）
 *   port 2: 常数 1.5 / 0.5（迭代内读 2 次）
 *
 * 写端口分配：
 *   port 0: y_next（写回下一次迭代的估计值 / 最终输出）
 */

#include <cstdint>
#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

struct RsqrtOpParams;

// 读端口 0: input x
void rsqrt_gen_ur_read_port0(const RsqrtOpParams& params,
                              uint32_t step,
                              iq::UrCru& cru);

// 读端口 1: y（当前估计值）
void rsqrt_gen_ur_read_port1(uint8_t bank, uint32_t addr,
                              iq::UrCru& cru);

// 读端口 2: 常数（1.5 或 0.5）
void rsqrt_gen_ur_read_port2(uint8_t bank, uint32_t addr,
                              iq::UrCru& cru);

// 写端口 0: y_next / output
void rsqrt_gen_ur_write_port0(uint8_t bank, uint32_t addr,
                               iq::UrCru& cru);

} // namespace op
} // namespace aiacc

#endif // RSQRT_OP_UR_INST_H

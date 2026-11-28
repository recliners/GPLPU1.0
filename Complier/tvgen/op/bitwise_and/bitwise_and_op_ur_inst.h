#ifndef BITWISE_AND_OP_UR_INST_H
#define BITWISE_AND_OP_UR_INST_H

/**
 * @file bitwise_and_op_ur_inst.h
 * @brief BitwiseAnd 算子 UR 微指令生成模块
 *
 * 负责生成 UR（Unified Register）的读写微指令。
 * BitwiseAnd 使用：
 *   - 读端口 0 (r0): input tensor
 *   - 读端口 1 (r1): scalar（广播，地址固定）
 *   - 写端口 0 (w0): output
 */

#include <cstdint>
#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

// 前向声明
struct BitwiseAndParams;

/**
 * @brief 生成 UR 读指令（同时读 input/scalar）
 *
 * 关键差异：scalar 端口的 addr 不随 step 递增（INC=0 广播）
 *
 * @param params BitwiseAnd 算子参数
 * @param step   当前 step 索引
 * @param cru    输出的 UR CRU 结构
 */
void bwa_gen_ur_read_inst(const BitwiseAndParams& params,
                          uint32_t step,
                          iq::UrCru& cru);

/**
 * @brief 生成 UR 写指令
 * @param params BitwiseAnd 算子参数
 * @param step   当前 step 索引
 * @param cru    输出的 UR CRU 结构
 */
void bwa_gen_ur_write_inst(const BitwiseAndParams& params,
                           uint32_t step,
                           iq::UrCru& cru);

} // namespace op
} // namespace aiacc

#endif // BITWISE_AND_OP_UR_INST_H

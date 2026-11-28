#ifndef BITWISE_AND_OP_COMPUTE_INST_H
#define BITWISE_AND_OP_COMPUTE_INST_H

/**
 * @file bitwise_and_op_compute_inst.h
 * @brief BitwiseAnd 算子计算单元微指令生成模块
 *
 * 负责生成 LOGICAL 单元的微指令。
 * 使用 OP_AND (opcode=0x0)，单周期完成。
 */

#include "../../iq/modules/logical_iq.h"

namespace aiacc {
namespace op {

// 前向声明
struct BitwiseAndParams;

/**
 * @brief 生成 LOGICAL 指令（按位与）
 * @param params BitwiseAnd 算子参数（用于判断 INT32/INT16 精度）
 * @param cru    输出的 Logical CRU 结构
 */
void bwa_gen_logical_inst(const BitwiseAndParams& params, iq::LogicalCru& cru);

} // namespace op
} // namespace aiacc

#endif // BITWISE_AND_OP_COMPUTE_INST_H

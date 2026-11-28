#ifndef MUL_OP_UR_INST_H
#define MUL_OP_UR_INST_H

/**
 * @file mul_op_ur_inst.h
 * @brief Mul 算子 UR 微指令生成模块
 *
 * 负责生成 UR（Unified Register）的读写微指令。
 * Mul 仅使用：
 *   - 读端口 0 (r0): input
 *   - 读端口 1 (r1): other
 *   - 写端口 0 (w0): output
 */

#include <cstdint>
#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

// 前向声明
struct MulOpParams;

/**
 * @brief 生成 UR 读指令（同时读 input/other，无输入-输入冲突时使用）
 * @param params Mul 算子参数
 * @param step   当前 step 索引
 * @param cru    输出的 UR CRU 结构
 */
void gen_ur_read_inst(const MulOpParams& params,
                      uint32_t step,
                      iq::UrCru& cru);

/**
 * @brief 生成 UR 写指令
 * @param params Mul 算子参数
 * @param step   当前 step 索引
 * @param cru    输出的 UR CRU 结构
 */
void gen_ur_write_inst(const MulOpParams& params,
                       uint32_t step,
                       iq::UrCru& cru);

} // namespace op
} // namespace aiacc

#endif // MUL_OP_UR_INST_H

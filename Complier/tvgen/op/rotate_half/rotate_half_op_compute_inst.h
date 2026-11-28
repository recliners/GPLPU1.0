#ifndef ROTATE_HALF_OP_COMPUTE_INST_H
#define ROTATE_HALF_OP_COMPUTE_INST_H

#include "../../iq/modules/logical_iq.h"

namespace aiacc {
namespace op {

struct RotateHalfOpParams;

// LOGIC 配置：XOR + 16-bit 精度（8 个 fp16 lane）。
// 与 0x8000 掩码异或 = fp16 符号位翻转（对 denorm/NaN 也是位精确的 -x）。
void rh_gen_logical_inst(const RotateHalfOpParams& params,
                         iq::LogicalCru& cru);

} // namespace op
} // namespace aiacc

#endif // ROTATE_HALF_OP_COMPUTE_INST_H

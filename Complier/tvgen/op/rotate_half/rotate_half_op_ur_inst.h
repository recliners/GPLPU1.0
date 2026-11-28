#ifndef ROTATE_HALF_OP_UR_INST_H
#define ROTATE_HALF_OP_UR_INST_H

#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

struct RotateHalfOpParams;

// UR 读/写都是线性基址（step 由 IQ 外壳 inc 字段推进，与 mul_scalar 相同）。
// 半区交换已在 load 段完成，compute 不需要非线性寻址。
void rh_gen_ur_read_inst(const RotateHalfOpParams& params,
                         uint32_t step,
                         iq::UrCru& cru);

void rh_gen_ur_write_inst(const RotateHalfOpParams& params,
                          uint32_t step,
                          iq::UrCru& cru);

} // namespace op
} // namespace aiacc

#endif // ROTATE_HALF_OP_UR_INST_H

#include "bitwise_and_op_compute_inst.h"
#include "bitwise_and_op.h"

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// 计算单元微指令生成（LOGICAL OP_AND）
// -----------------------------------------------------------------------------

void bwa_gen_logical_inst(const BitwiseAndParams& params, iq::LogicalCru& cru) {
    cru.para_inst_valid = true;
    cru.para_opcode = iq::LogicalOp::AND;  // OP_AND = 0x0
    // 根据数据类型选择精度模式
    cru.para_precision_32b = (params.para_dtype == BitwiseAndDataType::INT32);
}

} // namespace op
} // namespace aiacc

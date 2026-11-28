#ifndef POW_OP_BANK_CONFLICT_H
#define POW_OP_BANK_CONFLICT_H

#include <cstdint>

namespace aiacc {
namespace op {

struct PowOpParams;

// 第一阶段占位实现：只支持无 bank 冲突，固定返回 1 slot。
uint8_t compute_slot_allocation_pow(const PowOpParams& params);

}  // namespace op
}  // namespace aiacc

#endif  // POW_OP_BANK_CONFLICT_H

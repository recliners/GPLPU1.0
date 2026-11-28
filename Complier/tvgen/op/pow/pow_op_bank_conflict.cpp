#include "pow_op_bank_conflict.h"

#include <stdexcept>

#include "pow_op.h"

namespace aiacc {
namespace op {

uint8_t compute_slot_allocation_pow(const PowOpParams& params) {
    if (params.is_same_bank()) {
        throw std::runtime_error("Pow(x^2): bank_conflict path is not implemented in phase-1");
    }
    return 1;
}

}  // namespace op
}  // namespace aiacc

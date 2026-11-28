#ifndef POW_OP_COMPUTE_INST_H
#define POW_OP_COMPUTE_INST_H

#include "../../iq/modules/fpmul_iq.h"

namespace aiacc {
namespace op {

struct PowOpParams;

void gen_fpmul_inst(const PowOpParams& params, iq::FpMulCru& cru);

}  // namespace op
}  // namespace aiacc

#endif  // POW_OP_COMPUTE_INST_H

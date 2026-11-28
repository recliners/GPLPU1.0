#include "pow_op_compute_inst.h"

#include "pow_op.h"

namespace aiacc {
namespace op {

void gen_fpmul_inst(const PowOpParams& params, iq::FpMulCru& cru) {
    cru.para_inst_valid = true;
    cru.para_src_precision_is_32b = true;
    cru.para_dst_precision_is_32b = true;
    cru.para_smc_id_en = params.para_smc_id_en;
}

}  // namespace op
}  // namespace aiacc

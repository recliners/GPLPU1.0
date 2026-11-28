#ifndef LNORM_RSQRT_SCALAR_LOOP_LSU_OP_H
#define LNORM_RSQRT_SCALAR_LOOP_LSU_OP_H

#include "../lnorm_rsqrt_bcast/lnorm_rsqrt_bcast_lsu_op.h"

namespace aiacc {
namespace lsu {

// Experimental row-scalar broadcast using a single normal UR_RDATA1 LOOP:
// LOOPS=255, INC=0.  No EMBED and no EMBED timing compensation.
// HBM layout: resident contiguous (inherited generate_hbm_data from bcast).
class LnormRsqrtScalarLoopLsuOp : public LnormRsqrtBcastLsuOp {
public:
    std::string get_name() const override {
        return "lnorm_rsqrt_scalar_loop";
    }

    std::vector<op::IqInstructionFile>
    generate_compute_iq_files() const override;

    static LsuComputeDesc default_compute_desc() {
        return LnormRsqrtBcastLsuOp::default_compute_desc();
    }
};

} // namespace lsu
} // namespace aiacc

#endif

#include "rsqrt_op_compute_inst.h"
#include "rsqrt_op.h"
#include "rsqrt_op_constants.h"

namespace aiacc {
namespace op {

void rsqrt_gen_fpmul_inst(const RsqrtOpParams& params, iq::FpMulCru& cru) {
    cru.para_inst_valid = true;
    cru.para_src_precision_is_32b = (params.para_dtype == 0);
    cru.para_dst_precision_is_32b = (params.para_dtype == 0);
}

void rsqrt_gen_fpadd_sub_inst(const RsqrtOpParams& params, iq::FpAddCru& cru) {
    cru.para_inst_valid = true;
    cru.para_mode_is_32b = (params.para_dtype == 0);
    cru.para_update_st = false;
    cru.para_is_sub = true;  // rsqrt 使用 1.5 - t3 (减法)
}

void rsqrt_init_rtovr_cru(iq::RtoVrCru& cru) {
    cru.para_vld = true;
    for (int i = 0; i < 40; ++i) {
        cru.para_out[i].para_valid = false;
        cru.para_out[i].para_select = 0;
    }
}

void rsqrt_pack_rtovr_config(iq::RtoVrCru& cru, std::vector<uint32_t>& words) {
    words.resize(10);
    iq::RtoVrIq::pack_cru_rtovr_words(cru, words.data());
    // NOTE: Do NOT set words[0] bit 31 as "global VLD" — it overlaps with
    // port 35 (UVR_WDATA_0) SELECT field (bits 28-34) and corrupts the
    // source routing.  Per-port VLD is already encoded in each port's
    // 7-bit code as bit 0, and the IQ header has its own VLD field.
}

} // namespace op
} // namespace aiacc

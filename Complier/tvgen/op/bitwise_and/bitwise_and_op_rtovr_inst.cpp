#include "bitwise_and_op_rtovr_inst.h"
#include "bitwise_and_op_constants.h"

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// RtoVR 路由微指令生成
// -----------------------------------------------------------------------------

void bwa_gen_rtovr_to_logic(iq::RtoVrCru& cru) {
    cru.para_vld = true;

    // 默认所有输出无效
    for (int i = 0; i < 40; ++i) {
        cru.para_out[i].para_valid  = false;
        cru.para_out[i].para_select = 0;
    }

    // input(UR_RDATA_0) → LOGIC_S0
    cru.para_out[BWA_RTOVR_OUT_DVR_LOGIC_S0].para_valid  = true;
    cru.para_out[BWA_RTOVR_OUT_DVR_LOGIC_S0].para_select = BWA_RTOVR_IN_UR_RDATA_0;

    // scalar(UR_RDATA_1) → LOGIC_S1
    cru.para_out[BWA_RTOVR_OUT_DVR_LOGIC_S1].para_valid  = true;
    cru.para_out[BWA_RTOVR_OUT_DVR_LOGIC_S1].para_select = BWA_RTOVR_IN_UR_RDATA_1;
}

void bwa_gen_rtovr_logic_to_ur(iq::RtoVrCru& cru) {
    cru.para_vld = true;

    for (int i = 0; i < 40; ++i) {
        cru.para_out[i].para_valid  = false;
        cru.para_out[i].para_select = 0;
    }

    // logic_d(DR_LOGIC_D) → UVR_WDATA_0
    cru.para_out[BWA_RTOVR_OUT_UVR_WDATA_0].para_valid  = true;
    cru.para_out[BWA_RTOVR_OUT_UVR_WDATA_0].para_select = BWA_RTOVR_IN_DR_LOGIC_D;
}

} // namespace op
} // namespace aiacc

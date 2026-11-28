#include "add_op_rtovr_inst.h"
#include "add_op_constants.h"

namespace aiacc {
namespace op {

// -----------------------------------------------------------------------------
// RtoVR 路由微指令生成
// -----------------------------------------------------------------------------

void gen_rtovr_to_fpmul(iq::RtoVrCru& para_cru) {
    para_cru.para_vld = true;
    
    // 默认所有输出无效，后面只打开需要的路由
    for (int i = 0; i < 40; ++i) {
        para_cru.para_out[i].para_valid = false;
        para_cru.para_out[i].para_select = 0;
    }
    
    // alpha(UR_RDATA_1) → VIN0.  VIN0_D is routed to FPMUL in the
    // following micro-step; direct UR_RDATA → FPMUL is masked in FPGA RTL.
    para_cru.para_out[RTOVR_OUT_DVR_VIN0_S].para_valid = true;
    para_cru.para_out[RTOVR_OUT_DVR_VIN0_S].para_select = RTOVR_IN_UR_RDATA_1;
    
    // other(UR_RDATA_2) → VIN1.
    para_cru.para_out[RTOVR_OUT_DVR_VIN1_S].para_valid = true;
    para_cru.para_out[RTOVR_OUT_DVR_VIN1_S].para_select = RTOVR_IN_UR_RDATA_2;
}

void gen_rtovr_to_fpadd(iq::RtoVrCru& para_cru) {
    para_cru.para_vld = true;
    
    for (int i = 0; i < 40; ++i) {
        para_cru.para_out[i].para_valid = false;
        para_cru.para_out[i].para_select = 0;
    }
    
    // input has already crossed VIN0, so only VIN0_D may drive FPADD_S0.
    para_cru.para_out[RTOVR_OUT_DVR_FPADD_S0].para_valid = true;
    para_cru.para_out[RTOVR_OUT_DVR_FPADD_S0].para_select = RTOVR_IN_DR_VIN0_D;
    
    // fpmul_d(DR_FPMUL_D) → FPADD_S1
    para_cru.para_out[RTOVR_OUT_DVR_FPADD_S1].para_valid = true;
    para_cru.para_out[RTOVR_OUT_DVR_FPADD_S1].para_select = RTOVR_IN_DR_FPMUL_D;
}

void gen_rtovr_fpadd_to_ur(iq::RtoVrCru& para_cru) {
    para_cru.para_vld = true;
    
    for (int i = 0; i < 40; ++i) {
        para_cru.para_out[i].para_valid = false;
        para_cru.para_out[i].para_select = 0;
    }
    
    // FPADD_D must first cross VOUT0; VOUT0_D then drives UVR_WDATA_0.
    para_cru.para_out[RTOVR_OUT_DVR_VOUT0_S].para_valid = true;
    para_cru.para_out[RTOVR_OUT_DVR_VOUT0_S].para_select = RTOVR_IN_DR_FPADD_D;
}

} // namespace op
} // namespace aiacc

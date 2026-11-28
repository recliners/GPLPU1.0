#ifndef RSQRT_OP_COMPUTE_INST_H
#define RSQRT_OP_COMPUTE_INST_H

/**
 * @file rsqrt_op_compute_inst.h
 * @brief Rsqrt 计算单元微指令生成（FPMUL, FPADD_SUB, RtoVR helpers）
 */

#include <cstdint>
#include <vector>
#include "../../iq/modules/fpmul_iq.h"
#include "../../iq/modules/fpadd_iq.h"
#include "../../iq/modules/rtovr_iq.h"

namespace aiacc {
namespace op {

struct RsqrtOpParams;

void rsqrt_gen_fpmul_inst(const RsqrtOpParams& params, iq::FpMulCru& cru);
void rsqrt_gen_fpadd_sub_inst(const RsqrtOpParams& params, iq::FpAddCru& cru);
void rsqrt_init_rtovr_cru(iq::RtoVrCru& cru);
void rsqrt_pack_rtovr_config(iq::RtoVrCru& cru, std::vector<uint32_t>& words);

} // namespace op
} // namespace aiacc

#endif // RSQRT_OP_COMPUTE_INST_H

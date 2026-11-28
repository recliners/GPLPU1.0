#ifndef SUB_OP_RTOVR_INST_H
#define SUB_OP_RTOVR_INST_H

/**
 * @file sub_op_rtovr_inst.h
 * @brief Sub operator RtoVR routing micro-instruction generation module
 *
 * Generates RtoVR (Register to Vector Register) routing micro-instructions.
 */

#include "../../iq/modules/rtovr_iq.h"
#include "sub_op_constants.h"

namespace aiacc {
namespace op {

/**
 * @brief Generate RtoVR route: alpha, other -> FPMUL (floating-point mode, stage 1)
 */
void sub_gen_rtovr_to_fpmul(iq::RtoVrCru& para_cru);

/**
 * @brief Generate RtoVR route: input, fpmul_d -> FPADD (floating-point mode, stage 2)
 */
void sub_gen_rtovr_to_fpadd(iq::RtoVrCru& para_cru);

/**
 * @brief Generate RtoVR route: fpadd_d -> UVR_WDATA (floating-point mode, stage 3)
 */
void sub_gen_rtovr_fpadd_to_ur(iq::RtoVrCru& para_cru);

} // namespace op
} // namespace aiacc

#endif // SUB_OP_RTOVR_INST_H

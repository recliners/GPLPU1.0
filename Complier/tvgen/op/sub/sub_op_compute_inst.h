#ifndef SUB_OP_COMPUTE_INST_H
#define SUB_OP_COMPUTE_INST_H

/**
 * @file sub_op_compute_inst.h
 * @brief Sub operator compute-unit micro-instruction generation module
 *
 * Generates micro-instructions for the compute units (FPMUL, FPADD).
 */

#include "../../iq/modules/fpmul_iq.h"
#include "../../iq/modules/fpadd_iq.h"
#include "sub_op.h"

namespace aiacc {
namespace op {

/**
 * @brief Generate the FPMUL instruction (floating-point multiply)
 */
void sub_gen_fpmul_inst(const SubOpParams& para_params, iq::FpMulCru& para_cru);

/**
 * @brief Generate the FPADD instruction (floating-point add)
 */
void sub_gen_fpadd_inst(const SubOpParams& para_params, iq::FpAddCru& para_cru);

} // namespace op
} // namespace aiacc

#endif // SUB_OP_COMPUTE_INST_H

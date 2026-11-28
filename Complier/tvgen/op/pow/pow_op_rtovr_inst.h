#ifndef POW_OP_RTOVR_INST_H
#define POW_OP_RTOVR_INST_H

#include "../../iq/modules/rtovr_iq.h"

namespace aiacc {
namespace op {

void pow_gen_rtovr_to_fpmul(iq::RtoVrCru& cru);
void pow_gen_rtovr_fpmul_to_ur(iq::RtoVrCru& cru);

}  // namespace op
}  // namespace aiacc

#endif  // POW_OP_RTOVR_INST_H

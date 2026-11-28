#ifndef POW_OP_UR_INST_H
#define POW_OP_UR_INST_H

#include <cstdint>

#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

struct PowOpParams;

void gen_ur_read_inst(const PowOpParams& params, uint32_t step, iq::UrCru& cru);
void gen_ur_write_inst(const PowOpParams& params, uint32_t step, iq::UrCru& cru);

}  // namespace op
}  // namespace aiacc

#endif  // POW_OP_UR_INST_H

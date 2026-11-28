#ifndef ROTATE_HALF_OP_RTOVR_INST_H
#define ROTATE_HALF_OP_RTOVR_INST_H

#include <cstdint>

namespace aiacc {
namespace op {

// RtoVR 7-bit 路由码：{src_id[5:0], vld}
uint32_t rh_encode_rtovr_source(uint8_t source_id);

} // namespace op
} // namespace aiacc

#endif // ROTATE_HALF_OP_RTOVR_INST_H

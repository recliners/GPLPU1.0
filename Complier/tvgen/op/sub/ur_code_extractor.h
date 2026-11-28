#ifndef UR_CODE_EXTRACTOR_H
#define UR_CODE_EXTRACTOR_H

/**
 * @file ur_code_extractor.h
 * @brief UR instruction CODE field extraction utilities
 */

#include <cstdint>
#include <stdexcept>
#include "../../iq/modules/ur_iq.h"

namespace aiacc {
namespace op {

// ==========================================
// UR read port CODE extraction (4 read ports)
// ==========================================

// Extract the read-port CODE (17 bits) from an UrCru.
// Note: this directly generates the LSB-first bit order expected by the simulator.
// Simulator decode_ur_ctrl convention:
//   [0]    = re
//   [3:1]  = bank
//   [11:4] = addr
inline uint32_t extract_ur_read_port_code(const iq::UrCru& cru, int port) {
    if (port < 0 || port >= 4) {
        throw std::out_of_range("extract_ur_read_port_code: port must be in [0, 3]");
    }
    const uint32_t bank = cru.para_raddr[port].bank & 0x7u;
    const uint32_t addr = cru.para_raddr[port].addr_word & 0xFFu;
    const uint32_t re   = cru.para_re[port] ? 1u : 0u;

    const uint32_t smc_id_en = 31u;

    uint32_t code = 0;
    code |= re;                  // bit 0
    code |= (bank << 1);         // bits 3:1
    code |= (addr << 4);         // bits 11:4
    code |= (smc_id_en << 12);   // bits 16:12
    return code;
}

// Convenience function: extract read port 0 CODE
inline uint32_t extract_ur_read_port0_code(const iq::UrCru& cru) {
    return extract_ur_read_port_code(cru, 0);
}

// Convenience function: extract read port 1 CODE
inline uint32_t extract_ur_read_port1_code(const iq::UrCru& cru) {
    return extract_ur_read_port_code(cru, 1);
}

// Convenience function: extract read port 2 CODE
inline uint32_t extract_ur_read_port2_code(const iq::UrCru& cru) {
    return extract_ur_read_port_code(cru, 2);
}

// Convenience function: extract read port 3 CODE
inline uint32_t extract_ur_read_port3_code(const iq::UrCru& cru) {
    return extract_ur_read_port_code(cru, 3);
}

// ==========================================
// UR write port CODE extraction (4 write ports)
// ==========================================

// Extract the write-port CODE (33 bits) from an UrCru.
// Note: this directly generates the LSB-first bit order expected by the simulator,
// not the SMI_IQ internal bit order.
// Simulator decode_ur_write_ctrl convention:
//   [0]    = we
//   [3:1]  = bank
//   [11:4] = addr
//   [27:12]= wbe
inline uint64_t extract_ur_write_port_code(const iq::UrCru& cru, int port) {
    if (port < 0 || port >= 4) {
        throw std::out_of_range("extract_ur_write_port_code: port must be in [0, 3]");
    }
    const uint64_t bank = cru.para_waddr[port].bank & 0x7u;
    const uint64_t addr = cru.para_waddr[port].addr_word & 0xFFu;
    const uint64_t we   = cru.para_we[port] ? 1u : 0u;
    const uint64_t wbe  = cru.para_wbe[port] & 0xFFFFu;

    const uint64_t smc_id_en = 31u;

    uint64_t code = 0;
    code |= we;                 // bit 0
    code |= (bank << 1);        // bits 3:1
    code |= (addr << 4);        // bits 11:4
    code |= (wbe << 12);        // bits 27:12
    code |= (smc_id_en << 28);  // bits 32:28
    return code;
}

// Convenience function: extract write port 0 CODE
inline uint64_t extract_ur_write_port0_code(const iq::UrCru& cru) {
    return extract_ur_write_port_code(cru, 0);
}

// Convenience function: extract write port 1 CODE
inline uint64_t extract_ur_write_port1_code(const iq::UrCru& cru) {
    return extract_ur_write_port_code(cru, 1);
}

// Convenience function: extract write port 2 CODE
inline uint64_t extract_ur_write_port2_code(const iq::UrCru& cru) {
    return extract_ur_write_port_code(cru, 2);
}

// Convenience function: extract write port 3 CODE
inline uint64_t extract_ur_write_port3_code(const iq::UrCru& cru) {
    return extract_ur_write_port_code(cru, 3);
}

} // namespace op
} // namespace aiacc

#endif // UR_CODE_EXTRACTOR_H

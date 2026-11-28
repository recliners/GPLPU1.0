/**
 * @file sub_op.cpp
 * @brief Sub operator implementation
 * Computes out = input - alpha * other
 */
#include "sub_op.h"
#include <iostream>
#include <iomanip>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <map>
#include <set>
#include "../../iq/iq_id_defs.h"
#include "../../app/fp16_utils.h"
#include "ur_code_extractor.h"

#include "sub_op_constants.h"
#include "sub_op_bank_conflict.h"
#include "sub_op_ur_inst.h"
#include "sub_op_rtovr_inst.h"
#include "sub_op_compute_inst.h"

namespace aiacc {
namespace op {

/**
 * @brief Internal constants/helpers for instruction packing.
 */
namespace {
constexpr uint8_t kMaxDlyField = 7;  ///< 3-bit DLY field max value
constexpr uint8_t kDefaultSmcIdEn = 31;  ///< GPLPU V1.0: enable SMC0..SMC31
constexpr uint32_t kRtovrPorts = 40;
constexpr uint32_t kRtovrBitsPerPort = 7;
constexpr uint32_t kRtovrTotalBits = kRtovrPorts * kRtovrBitsPerPort;  // 280
constexpr uint32_t kRtovrMsbBitIndex = kRtovrTotalBits - 1;            // 279
constexpr uint8_t kNoEmbed = 7;  // 3'b111 bypasses smi_iq_iic EMBED mode.
constexpr uint8_t kLdbDoneCond = 26;  // RTL ir_ready_bus[26] is LDB completion after UR writes.

// Cycle model of the RtoVR data path, expressed relative to the cycle on
// which a route CRU is latched: the consumer of the routed data can use it
// on that same cycle; a result travelling back to UR arrives 3 cycles later.
inline uint32_t rtovr_consumer_cycle(uint32_t route_latch_cycle) {
    return route_latch_cycle;
}

inline uint32_t rtovr_writeback_cycle(uint32_t route_latch_cycle) {
    return route_latch_cycle + 3;
}

struct SubSteadyStateSchedule {
    static constexpr uint32_t kPipelineDrain = 13;

    SubSteadyStateSchedule() {
        // UR read data is visible one cycle after the read CRU. RtoVR outputs
        // are registered, and FP pipes produce D four cycles after launch.
        ur_r1 = 0; // other
        ur_r2 = 0; // alpha
        rtovr_fpmul_s0 = 1;
        rtovr_fpmul_s1 = 1;
        fpmul = 2;

        ur_r0 = 5;
        rtovr_fpadd_s0 = 5;
        rtovr_fpadd_s1 = 5;
        fpadd = 9;

        rtovr_uwr0 = 8;
        rtovr_wave2_uwr0 = 12;
        ur_w0 = 11;
    }

    uint32_t ur_r1;
    uint32_t ur_r2;
    uint32_t rtovr_fpmul_s0;
    uint32_t rtovr_fpmul_s1;
    uint32_t fpmul;
    uint32_t ur_r0;
    uint32_t rtovr_fpadd_s0;
    uint32_t rtovr_fpadd_s1;
    uint32_t fpadd;
    uint32_t rtovr_uwr0;
    uint32_t rtovr_wave2_uwr0;
    uint32_t ur_w0;
};

// The header DLY field is only 3 bits (max 7), so a delay longer than 7
// cycles is burned by emitting dummy instructions: each dummy spends 8
// cycles (DLY=7 plus its own issue cycle). Returns the residual delay the
// caller's next real instruction must still carry.
template <typename EmitDummyFn>
uint8_t emit_dummy_for_long_delay(uint32_t& total_dly, EmitDummyFn&& emit_dummy) {
    while (total_dly > kMaxDlyField) {
        emit_dummy();
        total_dly -= 8;
    }
    return static_cast<uint8_t>(total_dly);
}

// Consume a startup delay entirely with dummy instructions: 8-cycle dummies
// for the bulk, then one precise dummy carrying the remainder minus one.
// Afterwards the caller's next instruction can issue with DLY=0.
template <typename EmitLongDummyFn, typename EmitPreciseDummyFn>
void consume_startup_delay(uint32_t& total_dly,
                           EmitLongDummyFn&& emit_long_dummy,
                           EmitPreciseDummyFn&& emit_precise_dummy) {
    emit_dummy_for_long_delay(total_dly, std::forward<EmitLongDummyFn>(emit_long_dummy));
    if (total_dly > 0) {
        emit_precise_dummy(static_cast<uint8_t>(total_dly - 1));
        total_dly = 0;
    }
}

// Residual delay for one instruction, expressed as header fields: the
// instruction waits for readiness bit COND, then counts down DLY cycles.
struct GatedDelay {
    uint8_t cond;
    uint8_t dly;
};

// Burn a long delay with NOPs while preserving the gating condition: the
// first NOP carries start_cond (e.g. kLdbDoneCond), later NOPs are
// unconditional because the condition, once met, stays set. The residual
// {cond, dly} goes onto the caller's first real instruction.
template <typename EmitDummyFn>
GatedDelay emit_gated_delay(uint32_t& total_dly, uint8_t start_cond, EmitDummyFn&& emit_dummy) {
    if (total_dly > kMaxDlyField) {
        emit_dummy(start_cond, kMaxDlyField);
        total_dly -= 8;
        while (total_dly > kMaxDlyField) {
            emit_dummy(0, kMaxDlyField);
            total_dly -= 8;
        }
        return {0, static_cast<uint8_t>(total_dly)};
    }
    return {start_cond, static_cast<uint8_t>(total_dly)};
}

// Variant of consume_startup_delay that also gates the first dummy on a
// readiness condition. Returns the condition the caller's next instruction
// should use (0 when a dummy already consumed start_cond).
template <typename EmitLongDummyFn, typename EmitPreciseDummyFn>
uint8_t consume_gated_startup_delay(uint32_t& total_dly, uint8_t start_cond,
                                    EmitLongDummyFn&& emit_long_dummy,
                                    EmitPreciseDummyFn&& emit_precise_dummy) {
    bool cond_used = false;
    while (total_dly > kMaxDlyField) {
        emit_long_dummy(cond_used ? 0 : start_cond, kMaxDlyField);
        cond_used = true;
        total_dly -= 8;
    }
    if (total_dly > 0) {
        emit_precise_dummy(cond_used ? 0 : start_cond, static_cast<uint8_t>(total_dly - 1));
        cond_used = true;
        total_dly = 0;
    }
    return cond_used ? 0 : start_cond;
}

// Advance the word-address field (bits [11:4]) of a packed UR read port
// code by delta_words, leaving bank and enable bits untouched.
inline uint32_t advance_ur_read_code(uint32_t code, uint32_t delta_words) {
    const uint32_t addr = ((code >> 4) + delta_words) & 0xFFu;
    return (code & ~(0xFFu << 4)) | (addr << 4);
}

// Same address advance for a packed UR write port code (same field position).
inline uint64_t advance_ur_write_code(uint64_t code, uint32_t delta_words) {
    const uint64_t addr = ((code >> 4) + delta_words) & 0xFFull;
    return (code & ~(0xFFull << 4)) | (addr << 4);
}
} // namespace

static void sub_gen_ur_insts_impl(const SubOpParams& params, SubOpInstructions& result) {
    if (result.para_num_slots == 1) {
        // Single-slot mode (no bank conflict)
        iq::UrCru ur_read_cru;
        sub_gen_ur_read_inst(params, 0, ur_read_cru);
        result.para_ur_read_crus.push_back(ur_read_cru);

        iq::UrCru ur_write_cru;
        sub_gen_ur_write_inst(params, 0, ur_write_cru);
        result.para_ur_write_crus.push_back(ur_write_cru);
    } else {
        // Multi-slot mode (bank conflict present)
        {
            iq::UrCru ur_read_cru;
            sub_gen_ur_read_inst(params, 0, ur_read_cru);
            result.para_ur_read_crus.push_back(ur_read_cru);

            iq::UrCru ur_write_cru;
            sub_gen_ur_write_inst(params, 0, ur_write_cru);
            result.para_ur_write_crus.push_back(ur_write_cru);
        }
    }
}

static void gen_float_compute_impl(const SubOpParams& params, SubOpInstructions& result) {
    // Stage1: alpha, other -> FPMUL
    {
        iq::RtoVrCru rtovr_cru;
        sub_gen_rtovr_to_fpmul(rtovr_cru);
        uint32_t rtovr_words[10];
        iq::RtoVrIq::pack_cru_rtovr_words(rtovr_cru, rtovr_words);
        result.para_rtovr_stage1.assign(rtovr_words, rtovr_words + 9);
    }

    // Stage2: input, fpmul_d -> FPADD
    {
        iq::RtoVrCru rtovr_cru;
        sub_gen_rtovr_to_fpadd(rtovr_cru);
        uint32_t rtovr_words[10];
        iq::RtoVrIq::pack_cru_rtovr_words(rtovr_cru, rtovr_words);
        result.para_rtovr_stage2.assign(rtovr_words, rtovr_words + 9);
    }

    // Stage3: fpadd_d -> UVR_WDATA
    {
        iq::RtoVrCru rtovr_cru;
        sub_gen_rtovr_fpadd_to_ur(rtovr_cru);
        uint32_t rtovr_words[10];
        iq::RtoVrIq::pack_cru_rtovr_words(rtovr_cru, rtovr_words);
        result.para_rtovr_stage3.assign(rtovr_words, rtovr_words + 9);
    }

    // Generate FPMUL and FPADD instruction CRUs
    {
        iq::FpMulCru fpmul_cru;
        sub_gen_fpmul_inst(params, fpmul_cru);
        result.para_fpmul_inst = static_cast<uint16_t>(iq::FpMulIq::pack_cru_fpmul(fpmul_cru)) |
                                 (static_cast<uint16_t>(kDefaultSmcIdEn & 0x1Fu) << 3);
    }
    {
        iq::FpAddCru fpadd_cru;
        sub_gen_fpadd_inst(params, fpadd_cru);
        result.para_fpadd_inst = static_cast<uint16_t>(iq::FpAddIq::pack_cru_fpadd(fpadd_cru)) |
                                 (static_cast<uint16_t>(kDefaultSmcIdEn & 0x1Fu) << 5);
    }
}

SubOpInstructions SubOp::compile(const SubOpParams& para_params) {
    SubOpInstructions result;
    result.para_dtype = para_params.para_dtype;

    // ========================================================================
    // 1. Bank conflict detection / slot allocation
    // ========================================================================
    result.para_num_slots = aiacc::op::sub_compute_slot_allocation(
        para_params, result.para_slot_accesses, result.para_port_slots);

    if (result.para_num_slots > 1) {
        std::cout << "[Info] Bank conflict detected (num_slots="
                  << (int)result.para_num_slots
                  << "), using EMBED nested-loop scheduling.\n";
    }

    // 2. Compute step counts
    const uint32_t total_elems = para_params.para_n * para_params.para_c *
                                 para_params.para_h * para_params.para_w;
    const uint32_t elems_per_word = para_params.get_elems_per_word();
    const uint32_t total_steps = (total_elems + elems_per_word - 1) / elems_per_word;

    result.para_total_steps = total_steps;
    result.para_total_elements = total_elems;

    // Outer loop = N*C*H, inner loop = W
    const uint32_t w_steps = (para_params.para_w + elems_per_word - 1) / elems_per_word;
    const uint32_t outer_loops = para_params.para_n * para_params.para_c * para_params.para_h;
    result.para_embed_loops = outer_loops;
    result.para_inner_loops = w_steps;

    // 3. Generate UR micro-instructions
    sub_gen_ur_insts_impl(para_params, result);

    // 4. Generate compute micro-instructions
    gen_float_compute_impl(para_params, result);

    return result;
}

// Serialize the compiled sub operator into one instruction stream per IQ.
// Every stream follows the same shape:
//   1. dummy NOPs that absorb the stream's startup delay (the first NOP --
//      or the first real instruction when the delay is short -- waits on
//      kLdbDoneCond so nothing starts before LDB has filled UR);
//   2. the first real instruction (step 0);
//   3. one looped instruction repeating the remaining steps (INC=1 makes the
//      hardware auto-increment the UR address per iteration);
//   4. a terminating entry (VLD=0, JUMP=1) where the stream needs one.
// All delays come from a single steady-state cycle schedule so the queues
// advance in lockstep through wave 1 (alpha*other -> TMP bank) and wave 2
// (input - tmp -> output bank).
std::vector<IqInstructionFile> SubOpInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;

    // Pack the 41-bit instruction header (LSB-first field order):
    //   INC_EMBED(6) INC(4) DLY(3) COND(7) LOOPS(10) EMBED_END(6) EMBED(3) JUMP(1) VLD(1)
    // EMBED_END/INC_EMBED only apply to non-embed streams, so they are
    // forced to 0 whenever EMBED mode is selected.
    auto serialize_header_bits = [](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                    uint8_t cond, uint8_t dly, uint8_t inc,
                                    uint8_t embed_end_bits, uint8_t inc_embed_bits) -> uint64_t {
        uint64_t bits = 0;
        uint32_t pos = 0;
        uint8_t embed_end = (embed == 0) ? (embed_end_bits & 0x3Fu) : 0u;
        uint8_t inc_embed = (embed == 0) ? (inc_embed_bits & 0x3Fu) : 0u;
        bits |= (uint64_t)(inc_embed & 0x3Fu) << pos; pos += 6;
        bits |= (uint64_t)(inc & 0xFu) << pos; pos += 4;
        bits |= (uint64_t)(dly & 0x7u) << pos; pos += 3;
        bits |= (uint64_t)(cond & 0x7Fu) << pos; pos += 7;
        bits |= (uint64_t)(loops & 0x3FFu) << pos; pos += 10;
        bits |= (uint64_t)(embed_end & 0x3Fu) << pos; pos += 6;
        bits |= (uint64_t)(embed & 0x7u) << pos; pos += 3;
        bits |= (uint64_t)(jump & 1u) << pos; pos += 1;
        bits |= (uint64_t)(vld & 1u) << pos; pos += 1;
        return bits;
    };

    // Serialize a code field MSB-first, rounding up to whole bytes.
    auto serialize_code = [](uint64_t code, uint16_t code_bits) -> std::vector<uint8_t> {
        std::vector<uint8_t> bytes;
        uint16_t num_bytes = (code_bits + 7) / 8;
        for (int i = num_bytes - 1; i >= 0; --i) bytes.push_back((code >> (i * 8)) & 0xFF);
        return bytes;
    };

    // Serialize the 41-bit header alone into 6 bytes, MSB-first.
    auto serialize_header = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, uint8_t inc,
                                uint8_t embed_end_bits, uint8_t inc_embed_bits) -> std::vector<uint8_t> {
        uint64_t bits = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
        std::vector<uint8_t> bytes;
        for (int i = 5; i >= 0; --i)
            bytes.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFF));
        return bytes;
    };

    // Assemble one instruction. When header (41 bits) + code fit in 64 bits
    // (code_bits <= 23) they are packed together and emitted MSB-first;
    // wider codes are emitted as header bytes followed by code bytes.
    auto make_instruction = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, int8_t inc,
                                uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                const std::vector<uint8_t>& code_bytes,
                                int code_bits) -> std::vector<uint8_t> {
        if (code_bits > 0 && code_bits <= 23) {
            uint64_t h = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
            uint64_t c = 0;
            for (uint8_t b : code_bytes) {
                c = (c << 8) | b;
            }
            if (code_bits < 64) {
                c &= ((1ULL << code_bits) - 1);
            }
            uint64_t total = (h << code_bits) | c;
            int total_width = 41 + code_bits;
            int num_bytes = (total_width + 7) / 8;
            std::vector<uint8_t> ret;
            for (int i = num_bytes - 1; i >= 0; --i) {
                ret.push_back(static_cast<uint8_t>((total >> (i * 8)) & 0xFF));
            }
            return ret;
        } else {
            auto header_bytes = serialize_header(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
            header_bytes.insert(header_bytes.end(), code_bytes.begin(), code_bytes.end());
            return header_bytes;
        }
    };

    // ---- Timing parameters shared by every stream -------------------------
    const SubSteadyStateSchedule schedule{};
    // Optional extra delay (cycles) for the whole compute phase, e.g. to wait
    // for the LSU when operands come from HBM instead of LDB.
    const uint32_t lsu_start_delay = []() -> uint32_t {
        if (const char* e = std::getenv("SUB_COMPUTE_START_DELAY")) {
            return static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
        }
        return 0u;
    }();
    const uint16_t loops_inner = (para_total_steps >= 1) ? (para_total_steps - 1) : 0;
    // Read/compute streams must keep running while the pipeline drains.
    const uint16_t loops_drain = loops_inner + SubSteadyStateSchedule::kPipelineDrain;
    const uint8_t inc_inner = 1u;  // UR address auto-increment per loop iteration
    // Sparse RtoVR only has VIN0/VIN1 as UR->compute hops. Fused
    // input-alpha-other needs 3 UR streams, so emit two waves:
    //   wave1: alpha*other -> UR bank4
    //   wave2: input - tmp  -> UR output bank
    // Cycle at which wave 2 starts: wave 1's last UR write plus the loop
    // drain, with 8 cycles of margin.
    const uint32_t wave2_off = schedule.ur_w0 + static_cast<uint32_t>(loops_drain) + 8u;
    // Wave-2 entries share their IQ with wave-1 entries, so a wave-2
    // instruction scheduled at wave2_cycle must additionally wait for the
    // wave-1 tail (wave1_cycle + wave1_span) already queued ahead of it.
    auto merged_queue_delay = [](uint32_t wave2_cycle,
                                 uint32_t wave1_cycle,
                                 uint32_t wave1_span) -> uint32_t {
        const uint32_t queue_cycle = wave1_cycle + wave1_span;
        return (wave2_cycle > queue_cycle) ? (wave2_cycle - queue_cycle) : 0u;
    };
    // Patch the bank field (bits [3:1]) of a packed UR read/write code,
    // keeping address and enable bits.
    auto with_read_bank = [](uint32_t code, uint8_t bank) -> uint32_t {
        return (code & ~0xEu) | (static_cast<uint32_t>(bank & 0x7u) << 1);
    };
    auto with_write_bank = [](uint64_t code, uint8_t bank) -> uint64_t {
        return (code & ~0xEu) | (static_cast<uint64_t>(bank & 0x7u) << 1);
    };
    // VIN register CRU: {smc_id_en[4:0], vld=1} opens the vld-gated VIN
    // staging latch on all 32 SMCs.
    const uint8_t vin_code = static_cast<uint8_t>(((kDefaultSmcIdEn & 0x1Fu) << 1) | 1u);

    // 1. UR-R0 (wave 2: input stream, hence delayed by wave2_off)
    {
        IqInstructionFile file;
        file.para_iq_id = 14; file.para_iq_name = "ur-r0"; file.para_width_bits = 41 + 17;
        uint32_t code = extract_ur_read_port0_code(para_ur_read_crus[0]);
        auto code_bytes = serialize_code(code, 17);
        auto zero_code = serialize_code(0, 17);
        uint32_t total_dly = lsu_start_delay + wave2_off + schedule.ur_r0;
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond, [&](uint8_t cond, uint8_t dly) {
            auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 17);
            file.para_data.insert(file.para_data.end(), nop.begin(), nop.end());
        });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 17);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        if (loops_drain > 0) {
            auto rest_code = serialize_code(advance_ur_read_code(code, 1), 17);
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(loops_drain - 1), 0, 0, inc_inner, 0u, 0u, rest_code, 17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_code = serialize_code(0, 17);
        auto end_inst = make_instruction(0, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // 2. UR-R1 (wave 1: other stream)
    {
        IqInstructionFile file;
        file.para_iq_id = 15; file.para_iq_name = "ur-r1"; file.para_width_bits = 41 + 17;
        uint32_t code = extract_ur_read_port1_code(para_ur_read_crus[0]);
        auto code_bytes = serialize_code(code, 17);
        auto zero_code = serialize_code(0, 17);
        uint32_t total_dly = lsu_start_delay + schedule.ur_r1;
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond, [&](uint8_t cond, uint8_t dly) {
            auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 17);
            file.para_data.insert(file.para_data.end(), nop.begin(), nop.end());
        });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 17);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        if (loops_drain > 0) {
            auto rest_code = serialize_code(advance_ur_read_code(code, 1), 17);
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(loops_drain - 1), 0, 0, inc_inner, 0u, 0u, rest_code, 17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        files.push_back(file);
    }

    // 2b. UR-R1 wave2 reads alpha*other from TMP bank
    {
        IqInstructionFile file;
        file.para_iq_id = 15; file.para_iq_name = "ur-r1"; file.para_width_bits = 41 + 17;
        uint32_t code = with_read_bank(extract_ur_read_port1_code(para_ur_read_crus[0]), SUB_TMP_BANK);
        auto code_bytes = serialize_code(code, 17);
        auto zero_code = serialize_code(0, 17);
        uint32_t total_dly = merged_queue_delay(
            wave2_off + schedule.ur_r1, schedule.ur_r1, loops_drain) + 4u;  // +4 cycle margin behind the queued wave-1 reads
        const GatedDelay gate = emit_gated_delay(total_dly, 0, [&](uint8_t cond, uint8_t dly) {
            auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 17);
            file.para_data.insert(file.para_data.end(), nop.begin(), nop.end());
        });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 17);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        if (loops_drain > 0) {
            auto rest_code = serialize_code(advance_ur_read_code(code, 1), 17);
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(loops_drain - 1), 0, 0, inc_inner, 0u, 0u, rest_code, 17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_code = serialize_code(0, 17);
        auto end_inst = make_instruction(0, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // 3. UR-R2 (alpha, broadcast)
    {
        IqInstructionFile file;
        file.para_iq_id = 16; file.para_iq_name = "ur-r2"; file.para_width_bits = 41 + 17;
        uint32_t code = extract_ur_read_port2_code(para_ur_read_crus[0]);
        auto code_bytes = serialize_code(code, 17);
        auto zero_code = serialize_code(0, 17);
        uint32_t total_dly = lsu_start_delay + schedule.ur_r2;
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond, [&](uint8_t cond, uint8_t dly) {
            auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 17);
            file.para_data.insert(file.para_data.end(), nop.begin(), nop.end());
        });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 17);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        if (loops_drain > 0) {
            // Broadcast: the same alpha word is re-read every step (INC=0).
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(loops_drain - 1), 0, 0, 0, 0u, 0u, code_bytes, 17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_code = serialize_code(0, 17);
        auto end_inst = make_instruction(0, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // 4. RtoVR
    // One IQ per RtoVR output port (iq_id = 24 + port); the 7-bit code is
    // {sel[5:0], vld=1}, selecting which of the 36 crossbar inputs drives
    // this port. Routes are static for the whole kernel, so the looped
    // instruction repeats the same code with INC=0.
    auto append_rtovr_inst = [&](uint8_t port, uint8_t select, uint32_t total_dly, bool terminate = true) {
        IqInstructionFile file;
        file.para_iq_id = 24 + port; file.para_iq_name = "rtovr-" + std::to_string(port); file.para_width_bits = 41 + 7;
        const uint8_t port_code = static_cast<uint8_t>(((select & 0x3Fu) << 1) | 1u);
        auto code_bytes = serialize_code(port_code, 7);
        auto zero_code = serialize_code(0, 7);
        const bool zero_dly_main = (port == RTOVR_OUT_UVR_WDATA_0);
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond,
            [&](uint8_t cond, uint8_t dly) { auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 7); file.para_data.insert(file.para_data.end(), nop.begin(), nop.end()); });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 7);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        if (loops_drain > 0) {
            // Repeated RtoVR controls must use the IIC level-0 loop path.
            // The non-embed loop advances the queue count on every repeat
            // and can skip the terminating entry before rdi_done is raised.
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(loops_drain - 1), 0, 0, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        if (terminate) {
            auto end_code = serialize_code(3ull << 40, 7);
            auto end_inst = make_instruction(0, 1, kNoEmbed, 0, 0, 0, 0, 0u, 0u, end_code, 7);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        }
        files.push_back(file);
    };

    // Wave 1 routes: alpha, other -> VIN -> FPMUL -> VOUT0 -> UVR_WDATA_0
    append_rtovr_inst(RTOVR_OUT_DVR_VIN0_S, RTOVR_IN_UR_RDATA_2, lsu_start_delay + schedule.rtovr_fpmul_s0, false);
    append_rtovr_inst(RTOVR_OUT_DVR_VIN1_S, RTOVR_IN_UR_RDATA_1, lsu_start_delay + schedule.rtovr_fpmul_s1, false);
    append_rtovr_inst(RTOVR_OUT_DVR_FPMUL_S0, RTOVR_IN_DR_VIN0_D, lsu_start_delay + schedule.rtovr_fpmul_s0 + 1);
    append_rtovr_inst(RTOVR_OUT_DVR_FPMUL_S1, RTOVR_IN_DR_VIN1_D, lsu_start_delay + schedule.rtovr_fpmul_s1 + 1);
    append_rtovr_inst(RTOVR_OUT_DVR_VOUT0_S, RTOVR_IN_DR_FPMUL_D, lsu_start_delay + schedule.rtovr_uwr0, false);
    append_rtovr_inst(RTOVR_OUT_UVR_WDATA_0, RTOVR_IN_DR_VOUT0_D, lsu_start_delay + schedule.rtovr_uwr0 + 1, false);
    // Wave 2 routes: input, tmp -> VIN -> FPADD -> VOUT0 -> UVR_WDATA_0
    append_rtovr_inst(
        RTOVR_OUT_DVR_VIN0_S, RTOVR_IN_UR_RDATA_0,
        merged_queue_delay(wave2_off + schedule.rtovr_fpadd_s0,
                           schedule.rtovr_fpmul_s0, loops_drain));
    append_rtovr_inst(
        RTOVR_OUT_DVR_VIN1_S, RTOVR_IN_UR_RDATA_1,
        merged_queue_delay(wave2_off + schedule.rtovr_fpadd_s1,
                           schedule.rtovr_fpmul_s1, loops_drain));
    append_rtovr_inst(RTOVR_OUT_DVR_FPADD_S0, RTOVR_IN_DR_VIN0_D, lsu_start_delay + wave2_off + schedule.rtovr_fpadd_s0 + 3);
    append_rtovr_inst(RTOVR_OUT_DVR_FPADD_S1, RTOVR_IN_DR_VIN1_D, lsu_start_delay + wave2_off + schedule.rtovr_fpadd_s1 + 3);
    append_rtovr_inst(
        RTOVR_OUT_DVR_VOUT0_S, RTOVR_IN_DR_FPADD_D,
        merged_queue_delay(wave2_off + schedule.rtovr_wave2_uwr0,
                           schedule.rtovr_uwr0, loops_drain));
    append_rtovr_inst(
        RTOVR_OUT_UVR_WDATA_0, RTOVR_IN_DR_VOUT0_D,
        merged_queue_delay(wave2_off + schedule.rtovr_wave2_uwr0 + 1,
                           schedule.rtovr_uwr0 + 1, loops_drain));

    // VIN/VOUT0 enable streams (IQ 68/69/70): the vld-gated staging
    // registers must stay open for both waves plus the pipeline drain,
    // hence the extended loop count.
    auto append_vin_iq = [&](uint32_t iq_id, const char* name, uint32_t total_dly) {
        IqInstructionFile file;
        file.para_iq_id = iq_id; file.para_iq_name = name; file.para_width_bits = 41 + 7;
        auto code_bytes = serialize_code(vin_code, 7);
        auto zero_code = serialize_code(0, 7);
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond,
            [&](uint8_t cond, uint8_t dly) { auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 7); file.para_data.insert(file.para_data.end(), nop.begin(), nop.end()); });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 7);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        const uint16_t vin_loops = static_cast<uint16_t>(loops_drain + wave2_off + 8);
        if (vin_loops > 0) {
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(vin_loops - 1), 0, 0, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_inst = make_instruction(0, 1, kNoEmbed, 0, 0, 0, 0, 0u, 0u, zero_code, 7);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    };
    append_vin_iq(iq::IQ_ID_VIN0, "68_vin0", lsu_start_delay + 1);
    append_vin_iq(iq::IQ_ID_VIN1, "69_vin1", lsu_start_delay + 1);
    append_vin_iq(iq::IQ_ID_VOUT0, "70_vout0", lsu_start_delay + schedule.rtovr_uwr0);

    // 5. FPMUL (wave 1: alpha * other)
    {
        IqInstructionFile file;
        file.para_iq_id = 5; file.para_iq_name = "fpmul"; file.para_width_bits = 41 + 8;
        auto code_bytes = serialize_code(para_fpmul_inst, 8);
        auto zero_code = serialize_code(0, 8);
        uint32_t total_dly = lsu_start_delay + schedule.fpmul;
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond, [&](uint8_t cond, uint8_t dly) {
            auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 8);
            file.para_data.insert(file.para_data.end(), nop.begin(), nop.end());
        });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 8);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        if (loops_drain > 0) {
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(loops_drain - 1), 0, 0, 0, 0u, 0u, code_bytes, 8);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_code = serialize_code(0, 8);
        auto end_inst = make_instruction(0, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 8);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // 6. FPADD (wave 2: input - tmp, run as subtraction)
    {
        IqInstructionFile file;
        file.para_iq_id = 6; file.para_iq_name = "fpadd"; file.para_width_bits = 41 + 10;
        auto code_bytes = serialize_code(para_fpadd_inst, 10);
        auto zero_code = serialize_code(0, 10);
        uint32_t total_dly = lsu_start_delay + wave2_off + schedule.fpadd;
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond, [&](uint8_t cond, uint8_t dly) {
            auto nop = make_instruction(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, zero_code, 10);
            file.para_data.insert(file.para_data.end(), nop.begin(), nop.end());
        });
        auto first_inst = make_instruction(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_bytes, 10);
        file.para_data.insert(file.para_data.end(), first_inst.begin(), first_inst.end());
        if (loops_drain > 0) {
            auto inst = make_instruction(1, 0, 0u, static_cast<uint16_t>(loops_drain - 1), 0, 0, 0, 0u, 0u, code_bytes, 10);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_code = serialize_code(0, 10);
        auto end_inst = make_instruction(0, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 10);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // 7. UR-W0
    {
        IqInstructionFile file;
        file.para_iq_id = 18; file.para_iq_name = "ur-w0"; file.para_width_bits = 41 + 33;
        // UR-W0 instructions are 74 bits (41-bit header + 33-bit code), too
        // wide for the 64-bit pack in make_instruction, hence a dedicated
        // serializer built on a 128-bit intermediate.
        auto serialize_ur_wdata_inst = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                           uint8_t cond, uint8_t dly, uint8_t inc,
                                           uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                           uint64_t code_33) -> std::vector<uint8_t> {
            uint64_t header = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
            unsigned __int128 inst_74 = (static_cast<unsigned __int128>(header) << 33) | static_cast<unsigned __int128>(code_33 & 0x1FFFFFFFFull);
            std::vector<uint8_t> bytes;
            for (int i = 9; i >= 0; --i) bytes.push_back(static_cast<uint8_t>((inst_74 >> (i * 8)) & 0xFF));
            return bytes;
        };
        uint64_t code_out = extract_ur_write_port0_code(para_ur_write_crus[0]);
        uint64_t code_tmp = with_write_bank(code_out, SUB_TMP_BANK);
        uint32_t total_dly = lsu_start_delay + schedule.ur_w0;
        const GatedDelay gate = emit_gated_delay(total_dly, kLdbDoneCond,
            [&](uint8_t cond, uint8_t dly) { auto dummy = serialize_ur_wdata_inst(1, 0, kNoEmbed, 0, cond, dly, 0, 0, 0, 0); file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end()); });
        auto first_tmp = serialize_ur_wdata_inst(1, 0, kNoEmbed, 0, gate.cond, gate.dly, 0, 0u, 0u, code_tmp);
        file.para_data.insert(file.para_data.end(), first_tmp.begin(), first_tmp.end());
        if (loops_inner > 0) {
            auto rest_code = advance_ur_write_code(code_tmp, 1);
            auto inst = serialize_ur_wdata_inst(1, 0, 0u, static_cast<uint16_t>(loops_inner - 1), 0, 0, inc_inner, 0u, 0u, rest_code);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        uint32_t dly2 = (wave2_off > para_total_steps)
                            ? (wave2_off - para_total_steps + 5u)
                            : 0u;
        // Idle NOPs covering the gap between the last wave-1 write (TMP
        // bank) and the first wave-2 write (output bank).
        consume_startup_delay(
            dly2,
            [&]() {
                auto dummy = serialize_ur_wdata_inst(
                    1, 0, kNoEmbed, 0, 0, kMaxDlyField, 0, 0, 0, 0);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            },
            [&](uint8_t dly) {
                auto dummy = serialize_ur_wdata_inst(
                    1, 0, kNoEmbed, 0, 0, dly, 0, 0, 0, 0);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            });
        // Wave 2: final differences are written to the output bank.
        auto first_out = serialize_ur_wdata_inst(
            1, 0, kNoEmbed, 0, 0, 0, 0, 0u, 0u, code_out);
        file.para_data.insert(file.para_data.end(), first_out.begin(), first_out.end());
        if (loops_inner > 0) {
            auto rest_code = advance_ur_write_code(code_out, 1);
            auto inst = serialize_ur_wdata_inst(1, 0, 0u, static_cast<uint16_t>(loops_inner - 1), 0, 0, inc_inner, 0u, 0u, rest_code);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_inst = serialize_ur_wdata_inst(0, 1, 0, 0, 0, 0, 0, 0u, 0u, 0);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    return files;
}

std::string SubOp::get_name() const { return "sub"; }

OpInstructionsBase* SubOp::compile(const app::AppOperatorRequest& req) {
    SubOpParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;

    // Data type from the first input tensor
    if (!req.para_inputs.empty()) {
        const auto& first_input = req.para_inputs.begin()->second;
        switch (first_input.para_dtype) {
            case app::AppDataType::FLOAT32: params.para_dtype = SubDataType::FP32; break;
            case app::AppDataType::FLOAT16: params.para_dtype = SubDataType::FP16; break;
            default: params.para_dtype = SubDataType::FP32; break;
        }
    }

    // UR memory layout
    if (req.para_layout_mode == "bank_conflict") {
        const uint32_t total_elems = params.para_n * params.para_c * params.para_h * params.para_w;
        const uint32_t elems_per_word = params.get_elems_per_word();
        const uint32_t words_needed = (total_elems + elems_per_word - 1) / elems_per_word;

        int ib = (req.para_bc_input_bank  >= 0) ? req.para_bc_input_bank  : 0;
        int ob = (req.para_bc_other_bank  >= 0) ? req.para_bc_other_bank  : 0;
        int ab = (req.para_bc_alpha_bank  >= 0) ? req.para_bc_alpha_bank  : 0;
        int xb = (req.para_bc_output_bank >= 0) ? req.para_bc_output_bank : 1;

        params.para_input_bank  = ib;
        params.para_other_bank  = ob;
        params.para_alpha_bank  = ab;
        params.para_output_bank = xb;

        std::map<int, uint32_t> bank_next;
        params.para_input_addr  = bank_next[ib]; bank_next[ib] += words_needed;
        params.para_other_addr  = bank_next[ob]; bank_next[ob] += words_needed;
        params.para_alpha_addr  = bank_next[ab]; bank_next[ab] += 1;
        params.para_output_addr = bank_next[xb]; bank_next[xb] += words_needed;
    } else {
        params.para_input_bank = 0;  params.para_input_addr = 0;
        params.para_other_bank = 1;  params.para_other_addr = 0;
        params.para_alpha_bank = 2;  params.para_alpha_addr = 0;
        params.para_output_bank = 3; params.para_output_addr = 0;
    }

    SubOpInstructions* insts = new SubOpInstructions();
    *insts = compile(params);
    return insts;
}

bool SubOp::calculate_golden(const app::AppOperatorRequest& req,
                             std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();

    const auto& inputs = req.para_inputs;
    const auto& params = req.para_parameters;

    std::vector<float> input_f32, other_f32, alpha_f32;
    app::AppDataType dtype = app::AppDataType::FLOAT32;

    if (inputs.find("input_tensor") != inputs.end()) {
        dtype = inputs.at("input_tensor").para_dtype;
        input_f32 = inputs.at("input_tensor").para_data_f32;
    }
    if (inputs.find("other_tensor") != inputs.end()) {
        other_f32 = inputs.at("other_tensor").para_data_f32;
    }
    if (params.find("alpha") != params.end()) {
        alpha_f32 = params.at("alpha").para_data_f32;
    }

    const uint32_t w = req.para_dimensions.para_w;
    size_t n = std::min(input_f32.size(), other_f32.size());

    // Host-side golden reference. FP16 mode replays the hardware rounding:
    // alpha, both operands, the product and the difference are each rounded
    // to fp16 between operations (compute in double, store as fp16).
    for (size_t i = 0; i < n; ++i) {
        // alpha is a per-W vector, broadcast across N*C*H.
        float a = (!alpha_f32.empty() && w > 0) ? alpha_f32[i % w] : 1.0f;
        float out;

        if (dtype == app::AppDataType::FLOAT16) {
            double a_fp16 = static_cast<double>(app::float16_to_float32(app::float32_to_float16(a)));
            double other_fp16 = static_cast<double>(app::float16_to_float32(app::float32_to_float16(other_f32[i])));
            double input_fp16 = static_cast<double>(app::float16_to_float32(app::float32_to_float16(input_f32[i])));
            double mul_result_d = a_fp16 * other_fp16;
            double mul_fp16 = static_cast<double>(app::float16_to_float32(app::float32_to_float16(static_cast<float>(mul_result_d))));
            double sub_result_d = input_fp16 - mul_fp16;
            out = static_cast<float>(app::float16_to_float32(app::float32_to_float16(static_cast<float>(sub_result_d))));
        } else {
            out = input_f32[i] - a * other_f32[i];
        }

        if (dtype == app::AppDataType::FLOAT32) {
            // Little-endian byte emission (fp32: 4 bytes, fp16: 2 bytes).
            uint32_t bits; memcpy(&bits, &out, sizeof(float));
            golden_bin.push_back(bits & 0xFF);
            golden_bin.push_back((bits >> 8) & 0xFF);
            golden_bin.push_back((bits >> 16) & 0xFF);
            golden_bin.push_back((bits >> 24) & 0xFF);
        } else {
            uint16_t bits = app::float32_to_float16(out);
            golden_bin.push_back(bits & 0xFF);
            golden_bin.push_back((bits >> 8) & 0xFF);
        }
    }

    return true;
}

void SubOp::fill_random_request(app::AppOperatorRequest& req,
                                std::mt19937& rng,
                                std::uniform_real_distribution<float>& data_dist,
                                const std::string& dtype_str) {
    req.para_operator = "sub";

    app::AppDataType target_type = app::AppDataType::FLOAT32;
    if (dtype_str == "fp16") target_type = app::AppDataType::FLOAT16;
    else if (dtype_str == "fp32") target_type = app::AppDataType::FLOAT32;

    uint32_t total = req.para_dimensions.para_n * req.para_dimensions.para_c *
                     req.para_dimensions.para_h * req.para_dimensions.para_w;

    app::AppTensorDesc input_desc;
    input_desc.para_name = "input_tensor";
    input_desc.para_dtype = target_type;
    input_desc.para_shape = {req.para_dimensions.para_n, req.para_dimensions.para_c,
                             req.para_dimensions.para_h, req.para_dimensions.para_w};
    for (uint32_t i = 0; i < total; ++i) {
        input_desc.para_data_f32.push_back(data_dist(rng));
    }
    req.para_inputs["input_tensor"] = input_desc;

    app::AppTensorDesc other_desc = input_desc;
    other_desc.para_name = "other_tensor";
    other_desc.para_data_f32.clear();
    for (uint32_t i = 0; i < total; ++i) {
        other_desc.para_data_f32.push_back(data_dist(rng));
    }
    req.para_inputs["other_tensor"] = other_desc;

    app::AppTensorDesc alpha_desc;
    alpha_desc.para_name = "alpha";
    alpha_desc.para_dtype = target_type;
    alpha_desc.para_shape = {req.para_dimensions.para_w};
    // Random alpha per W element, kept in a moderate range so fp16 products
    // stay well-scaled.
    std::uniform_real_distribution<float> alpha_dist(0.1f, 2.0f);
    for (uint32_t i = 0; i < req.para_dimensions.para_w; ++i) {
        alpha_desc.para_data_f32.push_back(alpha_dist(rng));
    }
    req.para_parameters["alpha"] = alpha_desc;
}

bool SubOp::generate_data(const app::AppOperatorRequest& req,
                          std::vector<uint8_t>& input_bin,
                          std::vector<uint8_t>& other_bin,
                          std::vector<uint8_t>& alpha_bin) {
    input_bin.clear();
    other_bin.clear();
    alpha_bin.clear();

    // Serialize a tensor little-endian: fp32 as 4 bytes, fp16 as 2 bytes.
    auto write_tensor_data = [](std::vector<uint8_t>& bin, const app::AppTensorDesc& tensor) {
        if (tensor.para_dtype == app::AppDataType::FLOAT32) {
            for (float v : tensor.para_data_f32) {
                uint32_t bits; memcpy(&bits, &v, sizeof(float));
                bin.push_back(bits & 0xFF);
                bin.push_back((bits >> 8) & 0xFF);
                bin.push_back((bits >> 16) & 0xFF);
                bin.push_back((bits >> 24) & 0xFF);
            }
        } else if (tensor.para_dtype == app::AppDataType::FLOAT16) {
            for (float v : tensor.para_data_f32) {
                uint16_t bits = app::float32_to_float16(v);
                bin.push_back(bits & 0xFF);
                bin.push_back((bits >> 8) & 0xFF);
            }
        }
    };

    if (req.para_inputs.find("input_tensor") != req.para_inputs.end()) {
        write_tensor_data(input_bin, req.para_inputs.at("input_tensor"));
    }
    if (req.para_inputs.find("other_tensor") != req.para_inputs.end()) {
        write_tensor_data(other_bin, req.para_inputs.at("other_tensor"));
    }

    const auto& params = req.para_parameters;
    if (params.find("alpha") != params.end()) {
        write_tensor_data(alpha_bin, params.at("alpha"));
    }

    return true;
}

// Concatenate all IQ streams in emission order.
std::vector<uint8_t> SubOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto iq_files = get_iq_files();
    for (const auto& file : iq_files) {
        result.insert(result.end(), file.para_data.begin(), file.para_data.end());
    }
    return result;
}

// Register the operator
REGISTER_OP(SubOp);

} // namespace op
} // namespace aiacc

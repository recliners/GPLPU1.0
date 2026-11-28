#include "rsqrt_op.h"
#include "rsqrt_op_constants.h"
#include "rsqrt_op_compute_inst.h"

/**
 * @file rsqrt_op.cpp
 * @brief Rsqrt 算子实现: out[i] = 1/sqrt(input[i])
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include "../../iq/iq_id_defs.h"

namespace aiacc {
namespace op {

using namespace rsqrt;

namespace {
constexpr uint8_t kNumUrBanks = 8;
constexpr uint32_t kUrBankDepth = 256;

inline bool ranges_overlap(uint32_t a_start, uint32_t a_len,
                           uint32_t b_start, uint32_t b_len) {
    const uint32_t a_end = a_start + a_len;
    const uint32_t b_end = b_start + b_len;
    return (a_start < b_end) && (b_start < a_end);
}
}  // namespace

static inline uint32_t ur_read_code(uint8_t bank, uint32_t addr) {
    // re=1 | bank(3) << 1 | addr(8) << 4
    return 1u | ((uint32_t)(bank & 0x7) << 1) | ((addr & 0xFFu) << 4);
}

static inline uint32_t ur_write_code(uint8_t bank, uint32_t addr, uint16_t wbe = 0xFFFF) {
    // we=1 | bank(3) << 1 | addr(8) << 4 | wbe(16) << 12
    return 1u | ((uint32_t)(bank & 0x7) << 1) | ((addr & 0xFFu) << 4) | ((uint32_t)(wbe & 0xFFFF) << 12);
}

static inline uint32_t rtovr_code(uint8_t source_id) {
    // VLD=1 | SOURCE(6) << 1
    return 1u | ((uint32_t)(source_id & 0x3F) << 1);
}

// ==========================================
// OpBase 接口
// ==========================================
std::string RsqrtOp::get_name() const { return "Rsqrt"; }

RsqrtOpParams RsqrtOp::sanitize_params(const RsqrtOpParams& in_params,
                                       std::vector<std::string>* notes) const {
    RsqrtOpParams params = in_params;

    const uint64_t total_elems_u64 = static_cast<uint64_t>(params.para_n) *
                                     static_cast<uint64_t>(params.para_c) *
                                     static_cast<uint64_t>(params.para_h) *
                                     static_cast<uint64_t>(params.para_w);
    const uint32_t elems_per_word = params.get_elems_per_word();
    const uint32_t total_steps = static_cast<uint32_t>(
        (total_elems_u64 + elems_per_word - 1) / elems_per_word);

    auto add_note = [&](const std::string& s) {
        if (notes) notes->push_back(s);
    };
    auto normalize_bank = [&](const char* role, uint8_t& bank) {
        if (bank < kNumUrBanks) return;
        const uint8_t new_bank = static_cast<uint8_t>(bank & 0x7u);
        std::ostringstream oss;
        oss << role << " bank out of range(" << static_cast<int>(bank)
            << "), remap to " << static_cast<int>(new_bank);
        add_note(oss.str());
        bank = new_bank;
    };

    normalize_bank("x", params.para_x_bank);
    normalize_bank("y0", params.para_y0_bank);
    normalize_bank("const15", params.para_const15_bank);
    normalize_bank("const05", params.para_const05_bank);
    normalize_bank("scratch0", params.para_scratch0_bank);
    normalize_bank("scratch1", params.para_scratch1_bank);
    normalize_bank("output", params.para_output_bank);

    struct AllocatedRegion {
        std::string role;
        uint8_t bank;
        uint32_t addr;
        uint32_t len;
    };
    std::vector<AllocatedRegion> used;

    auto has_conflict = [&](uint8_t bank, uint32_t addr, uint32_t len,
                            const std::string& role = std::string()) {
        for (const auto& r : used) {
            if (role == "output" && r.role == "y0" && r.bank == bank &&
                r.addr == addr && r.len == len) {
                continue;
            }
            if (r.bank == bank && ranges_overlap(addr, len, r.addr, r.len))
                return true;
        }
        return false;
    };

    auto prefer_nonzero_bank = [](const std::string& role) {
        return role == "y0" || role == "const15" || role == "const05" ||
               role == "scratch0" || role == "scratch1";
    };

    auto place_region = [&](const char* role_c, uint8_t& bank, uint32_t& addr, uint32_t len) {
        const std::string role(role_c);
        if (len == 0) len = 1;
        if (len > kUrBankDepth) {
            std::ostringstream oss;
            oss << role << " needs " << len << " words, exceeds bank depth " << kUrBankDepth;
            throw std::runtime_error(oss.str());
        }

        const uint32_t max_start = kUrBankDepth - len;
        if (addr > max_start) {
            const uint32_t old_addr = addr;
            addr = max_start;
            std::ostringstream oss;
            oss << role << " addr overflow for len=" << len
                << " (old=" << old_addr << "), clamp to " << addr;
            add_note(oss.str());
        }

        if (has_conflict(bank, addr, len, role) || (prefer_nonzero_bank(role) && bank == 0)) {
            const uint8_t old_bank = bank;
            const uint32_t old_addr = addr;
            bool found = false;
            const uint8_t first_bank = prefer_nonzero_bank(role) ? 1 : 0;
            for (uint8_t b = first_bank; b < kNumUrBanks && !found; ++b) {
                for (uint32_t a = 0; a <= max_start; ++a) {
                    if (!has_conflict(b, a, len, role)) {
                        bank = b;
                        addr = a;
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                std::ostringstream oss;
                oss << "No free UR slot for " << role << " (len=" << len << ")";
                throw std::runtime_error(oss.str());
            }
            std::ostringstream oss;
            oss << role << " moved from B" << static_cast<int>(old_bank)
                << "[" << old_addr << ".." << (old_addr + len - 1) << "] to B"
                << static_cast<int>(bank) << "[" << addr << ".." << (addr + len - 1) << "]";
            add_note(oss.str());
        }

        used.push_back({role, bank, addr, len});
    };

    place_region("x", params.para_x_bank, params.para_x_addr, total_steps);
    place_region("y0", params.para_y0_bank, params.para_y0_addr, total_steps);
    place_region("const15", params.para_const15_bank, params.para_const15_addr, 1);
    place_region("const05", params.para_const05_bank, params.para_const05_addr, 1);
    place_region("output", params.para_output_bank, params.para_output_addr, total_steps);
    place_region("scratch0", params.para_scratch0_bank, params.para_scratch0_addr, total_steps);
    place_region("scratch1", params.para_scratch1_bank, params.para_scratch1_addr, total_steps);

    return params;
}

OpInstructionsBase* RsqrtOp::compile(const app::AppOperatorRequest& req) {
    RsqrtOpParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;
    if (params.para_n == 0 || params.para_c == 0 ||
        params.para_h == 0 || params.para_w == 0)
        throw std::runtime_error("Invalid dimensions");
    params.para_dtype = 0;

    auto iters_it = req.para_parameters.find("iters");
    if (iters_it != req.para_parameters.end())
        if (!iters_it->second.para_data_i32.empty())
            params.para_iters = static_cast<uint32_t>(iters_it->second.para_data_i32[0]);

    auto parse_bank = [&](const char* name, uint8_t& bank) {
        auto it = req.para_parameters.find(name);
        if (it != req.para_parameters.end() && !it->second.para_data_i32.empty())
            bank = static_cast<uint8_t>(it->second.para_data_i32[0]);
    };
    auto parse_addr = [&](const char* name, uint32_t& addr) {
        auto it = req.para_parameters.find(name);
        if (it != req.para_parameters.end() && !it->second.para_data_i32.empty())
            addr = static_cast<uint32_t>(it->second.para_data_i32[0]);
    };
    parse_bank("x_bank", params.para_x_bank);     parse_addr("x_addr", params.para_x_addr);
    parse_bank("y0_bank", params.para_y0_bank);    parse_addr("y0_addr", params.para_y0_addr);
    parse_bank("const15_bank", params.para_const15_bank); parse_addr("const15_addr", params.para_const15_addr);
    parse_bank("const05_bank", params.para_const05_bank); parse_addr("const05_addr", params.para_const05_addr);
    parse_bank("output_bank", params.para_output_bank);   parse_addr("output_addr", params.para_output_addr);
    parse_bank("scratch0_bank", params.para_scratch0_bank); parse_addr("scratch0_addr", params.para_scratch0_addr);
    parse_bank("scratch1_bank", params.para_scratch1_bank); parse_addr("scratch1_addr", params.para_scratch1_addr);

    RsqrtOpInstructions* insts = new RsqrtOpInstructions();
    *insts = compile(params);
    return insts;
}

// ==========================================
// 核心编译方法
// ==========================================
RsqrtOpInstructions RsqrtOp::compile(const RsqrtOpParams& raw_params) {
    std::vector<std::string> layout_notes;
    RsqrtOpParams params = sanitize_params(raw_params, &layout_notes);
    RsqrtOpInstructions result;
    if (params.para_n == 0 || params.para_c == 0 ||
        params.para_h == 0 || params.para_w == 0)
        throw std::runtime_error("Invalid dimensions");

    const uint32_t total_elems = params.para_n * params.para_c *
                                  params.para_h * params.para_w;
    const uint32_t elems_per_word = params.get_elems_per_word();
    const uint32_t total_steps = (total_elems + elems_per_word - 1) / elems_per_word;
    const uint32_t iters = (params.para_iters == 0) ? DEFAULT_NEWTON_ITERS : params.para_iters;

    result.para_total_steps = total_steps;
    result.para_total_elements = total_elems;
    result.para_newton_iters = iters;

    std::cout << "[Rsqrt] Address info:" << std::endl;
    std::cout << "  Input x:   Bank=" << (int)params.para_x_bank
              << ", Addr=" << params.para_x_addr << std::endl;
    std::cout << "  Y0:        Bank=" << (int)params.para_y0_bank
              << ", Addr=" << params.para_y0_addr << std::endl;
    std::cout << "  Const 1.5: Bank=" << (int)params.para_const15_bank
              << ", Addr=" << params.para_const15_addr << std::endl;
    std::cout << "  Const 0.5: Bank=" << (int)params.para_const05_bank
              << ", Addr=" << params.para_const05_addr << std::endl;
    std::cout << "  Output:    Bank=" << (int)params.para_output_bank
              << ", Addr=" << params.para_output_addr << std::endl;
    std::cout << "  Iters: " << iters << ", Steps: " << total_steps << std::endl;
    for (const auto& note : layout_notes) {
        std::cout << "  [LayoutAdjust] " << note << std::endl;
    }

    // FPMUL/FPADD CODE 值
    {
        iq::FpMulCru fpmul_cru;
        gen_fpmul_inst(params, fpmul_cru);
        result.para_fpmul_code = iq::FpMulIq::pack_cru_fpmul(fpmul_cru);
    }
    {
        iq::FpAddCru fpadd_cru;
        gen_fpadd_sub_inst(params, fpadd_cru);
        result.para_fpadd_code = iq::FpAddIq::pack_cru_fpadd(fpadd_cru);
    }

    // =========================================================================
    // 构建绝对时间线调度。
    // 每个 step/iter 都真实经过 UR -> RtoVR -> FPMUL/FPADD -> RtoVR -> UR-W0。
    // 单次迭代有效计算到 B+28，块末尾留 2 拍给原地写回后再读。
    // =========================================================================
    constexpr uint32_t BASE_CPI = CYCLES_PER_ITERATION;
    const bool use_inplace_iter_loop = (total_steps == 1);
    const uint32_t scheduled_iters = use_inplace_iter_loop ? 1u : iters;
    uint32_t timeline_cursor = 0;
    uint32_t bank_conflict_bubbles = 0;
    std::vector<std::string> bank_conflict_samples;

    for (uint32_t step = 0; step < total_steps; ++step) {
        for (uint32_t it = 0; it < scheduled_iters; ++it) {
            const uint32_t B = timeline_cursor;
            const uint8_t yb = use_inplace_iter_loop ? params.para_output_bank : params.para_y0_bank;
            const uint32_t ya = (use_inplace_iter_loop ? params.para_output_addr : params.para_y0_addr) + step;
            const uint8_t ob = params.para_output_bank;
            const uint32_t oa = params.para_output_addr + step;

            // 同拍同bank冲突检测：UR-R0 与 UR-R1 在同一周期访问同一 bank
            const bool ur_read_bank_conflict = (params.para_x_bank == yb);
            const uint32_t bubble = ur_read_bank_conflict ? 1u : 0u;
            if (ur_read_bank_conflict) {
                ++bank_conflict_bubbles;
                if (bank_conflict_samples.size() < 8) {
                    std::ostringstream oss;
                    oss << "step=" << step << ", iter=" << it
                        << " : UR-R0(x) and UR-R1(y) both access B"
                        << static_cast<int>(params.para_x_bank)
                        << " at same cycle, insert 1-cycle bubble";
                    bank_conflict_samples.push_back(oss.str());
                }
            }

            // B+0: Read x
            result.sched_ur_r0.push_back({B+0, ur_read_code(params.para_x_bank, params.para_x_addr + step)});
            // 若冲突，UR-R1 延后 1 拍
            result.sched_ur_r1.push_back({B+0+bubble, ur_read_code(yb, ya)});

            // B+1+bubble: Route y -> FPMUL inputs
            result.sched_rtovr_3.push_back({B+1+bubble, rtovr_code(RTOVR_IN_UR_RDATA_1)});
            result.sched_rtovr_4.push_back({B+1+bubble, rtovr_code(RTOVR_IN_UR_RDATA_1)});

            // B+2+bubble: FPMUL(y*y)
            result.sched_fpmul.push_back({B+2+bubble, result.para_fpmul_code});

            // B+6+bubble: Route x, FPMUL_D -> FPMUL
            result.sched_rtovr_3.push_back({B+6+bubble, rtovr_code(RTOVR_IN_UR_RDATA_0)});
            result.sched_rtovr_4.push_back({B+6+bubble, rtovr_code(RTOVR_IN_DR_FPMUL_D)});

            // B+7+bubble: FPMUL(x * y^2)
            result.sched_fpmul.push_back({B+7+bubble, result.para_fpmul_code});

            // B+8+bubble: Read 0.5
            result.sched_ur_r2.push_back({B+8+bubble, ur_read_code(params.para_const05_bank, params.para_const05_addr)});

            // B+11+bubble: Route UR_R2, FPMUL_D -> FPMUL
            result.sched_rtovr_3.push_back({B+11+bubble, rtovr_code(RTOVR_IN_UR_RDATA_2)});
            result.sched_rtovr_4.push_back({B+11+bubble, rtovr_code(RTOVR_IN_DR_FPMUL_D)});

            // B+12+bubble: FPMUL(0.5 * x*y^2)
            result.sched_fpmul.push_back({B+12+bubble, result.para_fpmul_code});

            // B+13+bubble: Read 1.5
            result.sched_ur_r2.push_back({B+13+bubble, ur_read_code(params.para_const15_bank, params.para_const15_addr)});

            // B+16+bubble: Route UR_R2, FPMUL_D -> FPADD
            result.sched_rtovr_5.push_back({B+16+bubble, rtovr_code(RTOVR_IN_UR_RDATA_2)});
            result.sched_rtovr_6.push_back({B+16+bubble, rtovr_code(RTOVR_IN_DR_FPMUL_D)});

            // B+17+bubble: FPADD(SUB) (1.5 - 0.5*x*y^2)
            result.sched_fpadd.push_back({B+17+bubble, result.para_fpadd_code});

            // B+21+bubble: Route y, FPADD_D -> FPMUL
            result.sched_rtovr_3.push_back({B+21+bubble, rtovr_code(RTOVR_IN_UR_RDATA_1)});
            result.sched_rtovr_4.push_back({B+21+bubble, rtovr_code(RTOVR_IN_DR_FPADD_D)});

            // B+22+bubble: FPMUL(y * sub_result)
            result.sched_fpmul.push_back({B+22+bubble, result.para_fpmul_code});

            // B+27+bubble: Route FPMUL_D -> WDATA_0
            result.sched_rtovr_35.push_back({B+27+bubble, rtovr_code(RTOVR_IN_DR_FPMUL_D)});

            // B+28+bubble: Write y_new
            result.sched_ur_w0.push_back({B+28+bubble, ur_write_code(ob, oa)});

            timeline_cursor += (BASE_CPI + bubble);
        }
    }
    if (bank_conflict_bubbles > 0) {
        std::cout << "  [BankConflict] inserted " << bank_conflict_bubbles
                  << " bubble cycle(s) to avoid same-cycle same-bank UR read conflicts"
                  << std::endl;
        for (const auto& s : bank_conflict_samples) {
            std::cout << "  [BankConflict] " << s << std::endl;
        }
    }
    result.para_total_cycles = use_inplace_iter_loop ? (BASE_CPI * iters) : timeline_cursor;
    return result;
}

// ==========================================
// 委托
// ==========================================
void RsqrtOp::gen_fpmul_inst(const RsqrtOpParams& params, iq::FpMulCru& cru) {
    rsqrt_gen_fpmul_inst(params, cru);
}
void RsqrtOp::gen_fpadd_sub_inst(const RsqrtOpParams& params, iq::FpAddCru& cru) {
    rsqrt_gen_fpadd_sub_inst(params, cru);
}

// ============================================================================
// get_iq_files() — schedule-based 指令打包
// ============================================================================
namespace {

constexpr uint8_t kMaxDlyField = 7;
/// 位布局 (LSB->MSB):
///   inc_embed(6)|inc(4)|dly(3)|cond(7)|loops(10)|embed_end(6)|embed(3)|jump(1)|vld(1)
static uint64_t serialize_header_41(uint8_t vld, uint8_t jump, uint8_t dly,
                                    uint8_t embed = 0, uint16_t loops = 0,
                                    uint8_t embed_end = 0, uint8_t inc = 0,
                                    uint8_t inc_embed = 0) {
    uint64_t bits = 0;
    uint32_t pos = 0;
    bits |= (uint64_t)(inc_embed & 0x3F) << pos; pos += 6;
    bits |= (uint64_t)(inc & 0xF) << pos; pos += 4;
    bits |= (uint64_t)(dly & 0x7) << pos; pos += 3;
    pos += 7;   // cond = 0
    bits |= (uint64_t)(loops & 0x3FF) << pos; pos += 10;
    bits |= (uint64_t)(embed_end & 0x3F) << pos; pos += 6;
    bits |= (uint64_t)(embed & 0x7) << pos; pos += 3;
    bits |= (uint64_t)(jump & 0x1) << pos; pos += 1;
    bits |= (uint64_t)(vld & 0x1) << pos;  pos += 1;
    return bits;
}

/// 打包一条 IQ 指令为大端字节序
static std::vector<uint8_t> pack_instruction(uint8_t vld, uint8_t jump,
                                              uint8_t dly, uint32_t code,
                                              uint32_t code_bits,
                                              uint8_t embed = 0,
                                              uint16_t loops = 0,
                                              uint8_t embed_end = 0,
                                              uint8_t inc = 0,
                                              uint8_t inc_embed = 0) {
    uint64_t header = serialize_header_41(vld, jump, dly, embed, loops,
                                          embed_end, inc, inc_embed);
    uint32_t total_bits = 41 + code_bits;
    uint32_t num_bytes = (total_bits + 7) / 8;

    if (total_bits <= 64) {
        uint64_t code_mask = (code_bits < 64) ? ((1ULL << code_bits) - 1) : ~0ULL;
        uint64_t total = (header << code_bits) | ((uint64_t)code & code_mask);
        std::vector<uint8_t> bytes;
        for (int i = (int)num_bytes - 1; i >= 0; --i)
            bytes.push_back(static_cast<uint8_t>((total >> (i * 8)) & 0xFF));
        return bytes;
    } else {
        // 128-bit (e.g. code_bits=28 => total=69 bits)
        unsigned __int128 tv = (static_cast<unsigned __int128>(header) << code_bits) |
                               static_cast<unsigned __int128>(code & ((1u << code_bits) - 1u));
        std::vector<uint8_t> bytes;
        for (int i = (int)num_bytes - 1; i >= 0; --i)
            bytes.push_back(static_cast<uint8_t>((tv >> (i * 8)) & 0xFF));
        return bytes;
    }
}

/// SchedEntry 列表 -> IQ 指令字节流 (dly 压缩)
static std::vector<uint8_t> sched_to_iq_bytes(const std::vector<SchedEntry>& sched,
                                               uint32_t code_bits) {
    std::vector<uint8_t> data;
    uint32_t fetch_cycle = 0;

    for (const auto& entry : sched) {
        while (fetch_cycle + kMaxDlyField < entry.abs_cycle) {
            auto nop = pack_instruction(1, 0, 0, 0, code_bits);
            data.insert(data.end(), nop.begin(), nop.end());
            ++fetch_cycle;
        }

        const uint32_t target_dly = entry.abs_cycle - fetch_cycle;
        auto inst = pack_instruction(1, 0, (uint8_t)target_dly, entry.code, code_bits);
        data.insert(data.end(), inst.begin(), inst.end());
        ++fetch_cycle;
    }

    // END 指令 (jump=1)
    auto end_inst = pack_instruction(1, 1, 0, 0, code_bits);
    data.insert(data.end(), end_inst.begin(), end_inst.end());
    return data;
}

static std::vector<uint8_t> sched_to_embed_loop_body(const std::vector<SchedEntry>& sched,
                                                      uint32_t code_bits,
                                                      uint32_t body_cycles,
                                                      uint32_t loop_count) {
    std::vector<uint8_t> data;
    std::map<uint32_t, uint32_t> code_by_cycle;
    for (const auto& entry : sched) {
        if (entry.abs_cycle < body_cycles) {
            code_by_cycle[entry.abs_cycle] = entry.code;
        }
    }

    for (uint32_t cycle = 0; cycle < body_cycles; ++cycle) {
        const auto it = code_by_cycle.find(cycle);
        const uint32_t code = (it == code_by_cycle.end()) ? 0u : it->second;
        const uint8_t embed = (cycle == 0 && loop_count > 1) ? 1u : 0u;
        const uint16_t loops = (cycle == 0 && loop_count > 1)
            ? static_cast<uint16_t>(loop_count - 1)
            : 0u;
        const uint8_t embed_end = (cycle + 1 == body_cycles && loop_count > 1) ? 1u : 0u;
        auto inst = pack_instruction(1, 0, 0, code, code_bits, embed, loops, embed_end);
        data.insert(data.end(), inst.begin(), inst.end());
    }

    auto end_inst = pack_instruction(1, 1, 0, 0, code_bits);
    data.insert(data.end(), end_inst.begin(), end_inst.end());
    return data;
}

static std::vector<uint8_t> sched_to_fixed_body(const std::vector<SchedEntry>& sched,
                                                 uint32_t code_bits,
                                                 uint32_t body_cycles) {
    std::vector<uint8_t> data;
    std::map<uint32_t, uint32_t> code_by_cycle;
    for (const auto& entry : sched) {
        if (entry.abs_cycle < body_cycles) {
            code_by_cycle[entry.abs_cycle] = entry.code;
        }
    }

    for (uint32_t cycle = 0; cycle < body_cycles; ++cycle) {
        const auto it = code_by_cycle.find(cycle);
        const uint32_t code = (it == code_by_cycle.end()) ? 0u : it->second;
        auto inst = pack_instruction(1, 0, 0, code, code_bits);
        data.insert(data.end(), inst.begin(), inst.end());
    }

    auto end_inst = pack_instruction(1, 1, 0, 0, code_bits);
    data.insert(data.end(), end_inst.begin(), end_inst.end());
    return data;
}

} // anonymous namespace

std::vector<IqInstructionFile> RsqrtOpInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;

    auto add_iq = [&](const std::vector<SchedEntry>& sched,
                      uint32_t iq_id, const std::string& iq_name,
                      uint32_t code_bits) {
        if (sched.empty()) return;
        IqInstructionFile file;
        file.para_iq_id = iq_id;
        file.para_iq_name = iq_name;
        file.para_width_bits = 41 + code_bits;
        if (para_total_steps == 1 && para_newton_iters == 1) {
            file.para_data = sched_to_fixed_body(sched, code_bits, CYCLES_PER_ITERATION);
        } else if (false && para_total_steps == 1 && para_newton_iters > 1) {
            file.para_data = sched_to_embed_loop_body(
                sched, code_bits, CYCLES_PER_ITERATION, para_newton_iters);
        } else {
            file.para_data = sched_to_iq_bytes(sched, code_bits);
        }
        files.push_back(file);
    };

    // code_bits 对应 v0.3 RTL 中各 IQ 的本地 code 宽度。
    add_iq(sched_ur_r0, iq::IQ_ID_UR_RDATA_0, iq::IQ_NAME_UR_RDATA_0, 12);
    add_iq(sched_ur_r1, iq::IQ_ID_UR_RDATA_1, iq::IQ_NAME_UR_RDATA_1, 12);
    add_iq(sched_ur_r2, iq::IQ_ID_UR_RDATA_2, iq::IQ_NAME_UR_RDATA_2, 12);
    add_iq(sched_ur_w0, iq::IQ_ID_UR_WDATA_0, iq::IQ_NAME_UR_WDATA_0, 28);
    add_iq(sched_fpmul, iq::IQ_ID_FPMUL,      iq::IQ_NAME_FPMUL,       3);
    add_iq(sched_fpadd, iq::IQ_ID_FPADD,      iq::IQ_NAME_FPADD,       5);
    add_iq(sched_rtovr_3,  24, "rtovr-3",  7);
    add_iq(sched_rtovr_4,  24, "rtovr-4",  7);
    add_iq(sched_rtovr_5,  24, "rtovr-5",  7);
    add_iq(sched_rtovr_6,  24, "rtovr-6",  7);
    add_iq(sched_rtovr_35, 24, "rtovr-35", 7);

    return files;
}

std::vector<uint8_t> RsqrtOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto push_u32 = [&](uint32_t v) {
        result.push_back(v & 0xFF);
        result.push_back((v >> 8) & 0xFF);
        result.push_back((v >> 16) & 0xFF);
        result.push_back((v >> 24) & 0xFF);
    };
    push_u32(para_total_steps);
    push_u32(para_total_elements);
    push_u32(para_newton_iters);
    push_u32(para_total_cycles);
    result.push_back(para_fpmul_code);
    result.push_back(para_fpadd_code);

    auto ser_sched = [&](const std::vector<SchedEntry>& s) {
        push_u32((uint32_t)s.size());
        for (const auto& e : s) { push_u32(e.abs_cycle); push_u32(e.code); }
    };
    ser_sched(sched_ur_r0);  ser_sched(sched_ur_r1);  ser_sched(sched_ur_r2);
    ser_sched(sched_ur_w0);  ser_sched(sched_fpmul);   ser_sched(sched_fpadd);
    ser_sched(sched_rtovr_3); ser_sched(sched_rtovr_4);
    ser_sched(sched_rtovr_5); ser_sched(sched_rtovr_6); ser_sched(sched_rtovr_35);
    return result;
}

// ============================================================================
// Golden 计算
// ============================================================================
bool RsqrtOp::calculate_golden(const app::AppOperatorRequest& req,
                              std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();
    const auto& inputs = req.para_inputs;
    std::vector<float> input_f32, y0_f32;
    if (inputs.find("input_tensor") != inputs.end())
        input_f32 = inputs.at("input_tensor").para_data_f32;
    if (inputs.find("y0_tensor") != inputs.end())
        y0_f32 = inputs.at("y0_tensor").para_data_f32;

    // 从 parameters 读取迭代次数（默认 3）
    int newton_iters = 3;
    auto iters_it = req.para_parameters.find("iters");
    if (iters_it != req.para_parameters.end() && !iters_it->second.para_data_i32.empty())
        newton_iters = iters_it->second.para_data_i32[0];

    auto fast_rsqrt_y0 = [](float x) -> float {
        uint32_t i = 0; std::memcpy(&i, &x, sizeof(float));
        i = 0x5f3759dfu - (i >> 1);
        float y; std::memcpy(&y, &i, sizeof(float)); return y;
    };

    auto fp32_force = [](float v) -> float {
        volatile float tmp = v;
        return tmp;
    };

    for (size_t idx = 0; idx < input_f32.size(); ++idx) {
        float x = input_f32[idx];
        float y = (!y0_f32.empty() && idx < y0_f32.size()) ? y0_f32[idx] : fast_rsqrt_y0(x);
        for (int n = 0; n < newton_iters; ++n) {
            float yy       = fp32_force(y * y);
            float xyy      = fp32_force(x * yy);
            float half_xyy = fp32_force(0.5f * xyy);
            float sub      = fp32_force(1.5f - half_xyy);
            y              = fp32_force(y * sub);
        }
        uint32_t bits; memcpy(&bits, &y, sizeof(float));
        golden_bin.push_back(bits & 0xFF);
        golden_bin.push_back((bits >> 8) & 0xFF);
        golden_bin.push_back((bits >> 16) & 0xFF);
        golden_bin.push_back((bits >> 24) & 0xFF);
    }
    return true;
}

void RsqrtOp::fill_random_request(app::AppOperatorRequest& req,
                                  std::mt19937& rng,
                                  std::uniform_real_distribution<float>& data_dist,
                                  const std::string& dtype_str) {
    (void)data_dist;
    (void)dtype_str;
    req.para_operator = "Rsqrt";
    req.para_dimensions.para_n = 1; req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1; req.para_dimensions.para_w = 4;
    req.para_layout_mode.clear();
    auto _s = [&](const char* k, int v) {
        app::AppTensorDesc t; t.para_dtype = app::AppDataType::INT32;
        t.para_shape = {1,1,1,1}; t.para_data_i32 = {v}; req.para_parameters[k] = t;
    };
    _s("input_bank",0); _s("input_addr",0); _s("other_bank",3); _s("other_addr",0);
    _s("alpha_bank",2); _s("alpha_addr",0); _s("output_bank",3); _s("output_addr",0);
    _s("x_bank",0); _s("x_addr",0); _s("y0_bank",3); _s("y0_addr",0);
    _s("const15_bank",2); _s("const15_addr",0); _s("const05_bank",2); _s("const05_addr",1);
    _s("scratch0_bank",4); _s("scratch0_addr",0); _s("scratch1_bank",5); _s("scratch1_addr",0);
    app::AppTensorDesc iters_desc;
    iters_desc.para_dtype = app::AppDataType::INT32;
    iters_desc.para_shape = {1,1,1,1};
    iters_desc.para_data_i32 = {1};
    req.para_parameters["iters"] = iters_desc;
    uint32_t total = req.para_dimensions.para_n * req.para_dimensions.para_c *
                     req.para_dimensions.para_h * req.para_dimensions.para_w;
    app::AppTensorDesc input_desc;
    input_desc.para_name = "input_tensor";
    input_desc.para_dtype = app::AppDataType::FLOAT32;
    input_desc.para_shape = {req.para_dimensions.para_n, req.para_dimensions.para_c,
                             req.para_dimensions.para_h, req.para_dimensions.para_w};
    std::uniform_real_distribution<float> positive_dist(0.1f, 100.0f);
    for (uint32_t i = 0; i < total; ++i)
        input_desc.para_data_f32.push_back(positive_dist(rng));
    req.para_inputs["input_tensor"] = input_desc;

    app::AppTensorDesc y0_desc;
    y0_desc.para_name = "y0_tensor";
    y0_desc.para_dtype = app::AppDataType::FLOAT32;
    y0_desc.para_shape = input_desc.para_shape;
    for (uint32_t i = 0; i < total; ++i) {
        float x = input_desc.para_data_f32[i];
        uint32_t bits = 0; std::memcpy(&bits, &x, sizeof(float));
        bits = 0x5f3759dfu - (bits >> 1);
        float y0; std::memcpy(&y0, &bits, sizeof(float));
        y0_desc.para_data_f32.push_back(y0);
    }
    req.para_inputs["y0_tensor"] = y0_desc;

    app::AppTensorDesc const_desc;
    const_desc.para_name = "const_tensor";
    const_desc.para_dtype = app::AppDataType::FLOAT32;
    const_desc.para_shape = {2, 1, 1, 4};
    for (int i = 0; i < 4; ++i) const_desc.para_data_f32.push_back(1.5f);
    for (int i = 0; i < 4; ++i) const_desc.para_data_f32.push_back(0.5f);
    req.para_parameters["const_tensor"] = const_desc;
}

bool RsqrtOp::generate_data(const app::AppOperatorRequest& req,
                           std::vector<uint8_t>& input_bin,
                           std::vector<uint8_t>& other_bin,
                           std::vector<uint8_t>& alpha_bin) {
    input_bin.clear(); other_bin.clear(); alpha_bin.clear();
    auto write_td = [](std::vector<uint8_t>& bin, const app::AppTensorDesc& t) {
        if (t.para_dtype == app::AppDataType::FLOAT32)
            for (float v : t.para_data_f32) {
                uint32_t bits; memcpy(&bits, &v, sizeof(float));
                bin.push_back(bits & 0xFF);       bin.push_back((bits >> 8) & 0xFF);
                bin.push_back((bits >> 16) & 0xFF); bin.push_back((bits >> 24) & 0xFF);
            }
    };
    const auto& inputs = req.para_inputs;
    if (inputs.find("input_tensor") != inputs.end()) write_td(input_bin, inputs.at("input_tensor"));
    if (inputs.find("y0_tensor") != inputs.end()) write_td(other_bin, inputs.at("y0_tensor"));
    const auto& params = req.para_parameters;
    if (params.find("const_tensor") != params.end()) write_td(alpha_bin, params.at("const_tensor"));
    return true;
}

void print_rsqrt_instructions(const RsqrtOpInstructions& insts) {
    std::cout << "=== Rsqrt Op Instructions (schedule-based, 31 CPI) ===\n"
              << "  out[i] = 1/sqrt(input[i])\n\n"
              << "Basic Info:\n"
              << "  Total steps: " << insts.para_total_steps << "\n"
              << "  Total elements: " << insts.para_total_elements << "\n"
              << "  Newton iters: " << insts.para_newton_iters << "\n"
              << "  Total cycles: " << insts.para_total_cycles << "\n\n"
              << "Schedule entries:\n"
              << "  ur-r0:     " << insts.sched_ur_r0.size() << "\n"
              << "  ur-r1:     " << insts.sched_ur_r1.size() << "\n"
              << "  ur-r2:     " << insts.sched_ur_r2.size() << "\n"
              << "  ur-w0:     " << insts.sched_ur_w0.size() << "\n"
              << "  fpmul:     " << insts.sched_fpmul.size() << "\n"
              << "  fpadd:     " << insts.sched_fpadd.size() << "\n"
              << "  rtovr-3:   " << insts.sched_rtovr_3.size() << "\n"
              << "  rtovr-4:   " << insts.sched_rtovr_4.size() << "\n"
              << "  rtovr-5:   " << insts.sched_rtovr_5.size() << "\n"
              << "  rtovr-6:   " << insts.sched_rtovr_6.size() << "\n"
              << "  rtovr-35:  " << insts.sched_rtovr_35.size() << "\n\n"
              << "Instructions:\n"
              << "  FPMUL code: 0x" << std::hex << (int)insts.para_fpmul_code << std::dec << "\n"
              << "  FPADD code: 0x" << std::hex << (int)insts.para_fpadd_code << std::dec << "\n";

    const auto files = insts.get_iq_files();
    std::cout << "\nIQ Files: " << files.size() << "\n";
    for (const auto& f : files) {
        const size_t eb = (f.para_width_bits + 7) / 8;
        const size_t ne = eb > 0 ? f.para_data.size() / eb : 0;
        std::cout << "  IQ: " << f.para_iq_name << " (ID:" << f.para_iq_id
                  << " W:" << f.para_width_bits << "b Entries:" << ne << ")\n";
    }
}

REGISTER_OP(RsqrtOp);

} // namespace op
} // namespace aiacc

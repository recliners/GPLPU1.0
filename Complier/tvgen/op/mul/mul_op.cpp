/**
 * @file mul_op.cpp
 * @brief Mul 算子核心实现
 * 功能：out = input * other
 *
 * ============================================================================
 * Bank 冲突检测与处理（参考 add_op.cpp 风格）
 * ============================================================================
 * Mul 算子有 2 个输入、1 个输出：
 *   - input_bank (r0), other_bank (r1), output_bank (w0)
 *
 * 冲突类型：
 * 1. 输出-输入冲突: output_bank == input_bank 或 output_bank == other_bank
 *    → 需先读后写，不能流水线（SAME_BANK 模式）
 * 2. 输入-输入冲突: input_bank == other_bank
 *    → 同 bank 无法同时服务双端口读，需分两阶段串行读
 * ============================================================================
 */

#include "mul_op.h"
#include <iostream>
#include <iomanip>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <map>

#include "../../iq/iq_id_defs.h"
#include "../../app/fp16_utils.h"
#include "ur_code_extractor.h"

#include "mul_op_constants.h"
#include "mul_op_bank_conflict.h"
#include "mul_op_ur_inst.h"
#include "mul_op_rtovr_inst.h"
#include "mul_op_compute_inst.h"

namespace aiacc {
namespace op {

// ============================================================================
// 内部辅助工具（与 add_op.cpp 风格一致）
// ============================================================================
namespace {

constexpr uint8_t  kMaxDlyField = 7;  ///< 3-bit DLY 字段最大值

/**
 * @brief 向 IQ 末尾追加 NOP 哑指令以消耗超长延迟（DLY>7）
 *        每个哑指令 consume 8 个 cycle（DLY=7 + execute=1）
 */
template <typename EmitDummyFn>
uint8_t emit_dummy_for_long_delay(uint32_t& total_dly, EmitDummyFn&& emit_dummy) {
    while (total_dly > kMaxDlyField) {
        emit_dummy();
        total_dly -= 8;
    }
    return static_cast<uint8_t>(total_dly);
}

/**
 * @brief Compute minimum DLY >= base_dly such that first-fire cycle
 *        satisfies (total_dly % num_slots == target_slot).
 */
inline uint32_t align_dly_to_slot(uint32_t base_dly, uint8_t target_slot, uint8_t num_slots) {
    if (num_slots <= 1) return base_dly;
    uint32_t remainder = base_dly % num_slots;
    uint32_t offset = (static_cast<uint32_t>(target_slot) - remainder + num_slots) % num_slots;
    return base_dly + offset;
}

} // anonymous namespace

// ============================================================================
// 内部指令生成辅助（gen_ur_insts_impl / gen_compute_impl）
// ============================================================================

static void gen_ur_insts_impl(const MulOpParams& params, MulOpInstructions& result) {
    // 保存单条 CRU 供 get_iq_files 提取 CODE（slot 时序由 get_iq_files 控制）。
    iq::UrCru ur_read_cru;
    gen_ur_read_inst(params, 0, ur_read_cru);
    result.para_ur_read_crus.push_back(ur_read_cru);

    iq::UrCru ur_write_cru;
    gen_ur_write_inst(params, 0, ur_write_cru);
    result.para_ur_write_crus.push_back(ur_write_cru);
}

static void gen_compute_impl(const MulOpParams& params, MulOpInstructions& result) {
    // smc_simulator RtoVR IQ 格式：
    //   IQ 名  = 输出 port ID (rtovr-N，N=target port)
    //   CODE   = (input_src_id << 1) | vld
    //
    if (params.para_use_vin_vout) {
        // VIN/VOUT 直通路由（与 sub 算子 wave-1 相同的通路，兼容 FPGA
        // 稀疏 RtoVR 路由表——UR_RDATA 只能路由进 VIN，FPMUL 结果只能
        // 经 VOUT0 出来）：
        //   rtovr-14 (VIN0_S=14)    ← UR_RDATA_0(src=30): code=(30<<1)|1=0x3D
        //   rtovr-15 (VIN1_S=15)    ← UR_RDATA_1(src=31): code=(31<<1)|1=0x3F
        //   rtovr-3  (FPMUL_S0=3)   ← VIN0_D(src=11):     code=(11<<1)|1=0x17
        //   rtovr-4  (FPMUL_S1=4)   ← VIN1_D(src=12):     code=(12<<1)|1=0x19
        //   rtovr-16 (VOUT0_S=16)   ← FPMUL_D(src=3):     code=(3<<1)|1=0x07
        //   rtovr-35 (UVR_WDATA_0=35) ← VOUT0_D(src=13):  code=(13<<1)|1=0x1B
        // VIN0/VIN1/VOUT0 的使能流（IQ 68/69/70，公共定义 iq::IQ_ID_VIN*/VOUT0）
        // 由 get_iq_files 生成。
        result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_VIN0_S,
                                            RTOVR_IN_UR_RDATA_0});
        result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_VIN1_S,
                                            RTOVR_IN_UR_RDATA_1});
        result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_FPMUL_S0,
                                            RTOVR_IN_DR_VIN0_D});
        result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_FPMUL_S1,
                                            RTOVR_IN_DR_VIN1_D});
        result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_VOUT0_S,
                                            RTOVR_IN_DR_FPMUL_D});
        result.para_rtovr_routes.push_back({RTOVR_OUT_UVR_WDATA_0,
                                            RTOVR_IN_DR_VOUT0_D});
    } else {
        // 原直连路由：
        //   rtovr-3  (FPMUL_S0=3)    ← UR_RDATA_0(src=30): code=(30<<1)|1=0x3D
        //   rtovr-4  (FPMUL_S1=4)    ← UR_RDATA_1(src=31): code=(31<<1)|1=0x3F
        //   rtovr-35 (UVR_WDATA_0=35) ← DR_FPMUL_D(src=3):  code=(3<<1)|1=0x07
        result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_FPMUL_S0,   // target port (IQ名)
                                            RTOVR_IN_UR_RDATA_0});     // src ID (→ code)
        result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_FPMUL_S1,
                                            RTOVR_IN_UR_RDATA_1});
        result.para_rtovr_routes.push_back({RTOVR_OUT_UVR_WDATA_0,
                                            RTOVR_IN_DR_FPMUL_D});
    }

    // FPMUL 指令
    iq::FpMulCru fpmul_cru;
    gen_fpmul_inst(params, fpmul_cru);
    result.para_fpmul_inst = iq::FpMulIq::pack_cru_fpmul(fpmul_cru);
}


// ============================================================================
// MulOp::compile (AppOperatorRequest 版本)
// ============================================================================

OpInstructionsBase* MulOp::compile(const app::AppOperatorRequest& req) {
    MulOpParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;

    if (params.para_n == 0 || params.para_c == 0 ||
        params.para_h == 0 || params.para_w == 0) {
        throw std::runtime_error("Mul: invalid dimensions");
    }

    // 数据类型
    if (!req.para_inputs.empty()) {
        const auto& first = req.para_inputs.begin()->second;
        params.para_dtype = (first.para_dtype == app::AppDataType::FLOAT32)
                          ? MulDataType::FP32 : MulDataType::FP16;
    } else {
        params.para_dtype = MulDataType::FP32;
    }

    auto get_param_i32 = [&](const std::string& key, int def) -> int {
        auto it = req.para_parameters.find(key);
        if (it != req.para_parameters.end() && !it->second.para_data_i32.empty()) {
            return it->second.para_data_i32[0];
        }
        return def;
    };

    if (req.para_layout_mode == "bank_conflict") {
        const uint32_t total_elems = params.para_n * params.para_c * params.para_h * params.para_w;
        const uint32_t elems_per_word = params.get_elems_per_word();
        const uint32_t words_needed = (total_elems + elems_per_word - 1) / elems_per_word;
        
        int ib = (req.para_bc_input_bank  >= 0) ? req.para_bc_input_bank  : 0;
        int ob = (req.para_bc_other_bank  >= 0) ? req.para_bc_other_bank  : 0;
        int xb = (req.para_bc_output_bank >= 0) ? req.para_bc_output_bank : 1;
        
        params.para_input_bank  = ib;
        params.para_other_bank  = ob;
        params.para_output_bank = xb;
        
        uint32_t bank_next[8] = {0};
        params.para_input_addr  = bank_next[ib & 7]; bank_next[ib & 7] += words_needed;
        params.para_other_addr  = bank_next[ob & 7]; bank_next[ob & 7] += words_needed;
        params.para_output_addr = bank_next[xb & 7]; bank_next[xb & 7] += words_needed;
    } else {
        params.para_input_bank  = get_param_i32("input_bank", 0);
        params.para_input_addr  = get_param_i32("input_addr", 0);
        params.para_other_bank  = get_param_i32("other_bank", 1);
        params.para_other_addr  = get_param_i32("other_addr", 0);
        params.para_output_bank = get_param_i32("output_bank", 3);
        params.para_output_addr = get_param_i32("output_addr", 0);
    }

    // multi-SMC workaround:
    // - 显式参数 rtovr_read_extend_loops 优先
    // - 若未给显式参数且提供了 num_smc>1，则默认补长 num_smc-1
    int rtovr_read_extend_loops = get_param_i32("rtovr_read_extend_loops", -1);
    if (rtovr_read_extend_loops < 0) {
        const int num_smc = get_param_i32("num_smc", 1);
        rtovr_read_extend_loops = (num_smc > 1) ? (num_smc - 1) : 0;
    }
    if (rtovr_read_extend_loops < 0) rtovr_read_extend_loops = 0;
    if (rtovr_read_extend_loops > 1023) rtovr_read_extend_loops = 1023;
    params.para_rtovr_read_extend_loops =
        static_cast<uint16_t>(rtovr_read_extend_loops);

    MulOpInstructions* insts = new MulOpInstructions();
    *insts = compile(params);
    return insts;
}

// ============================================================================
// MulOp::compile (MulOpParams 版本，核心逻辑)
// ============================================================================

MulOpInstructions MulOp::compile(const MulOpParams& params) {
    MulOpInstructions result;
    result.para_dtype       = params.para_dtype;
    result.para_input_bank  = params.para_input_bank;
    result.para_other_bank  = params.para_other_bank;
    result.para_output_bank = params.para_output_bank;
    result.para_input_addr  = params.para_input_addr;
    result.para_other_addr  = params.para_other_addr;
    result.para_output_addr = params.para_output_addr;
    result.para_rtovr_read_extend_loops = params.para_rtovr_read_extend_loops;
    result.para_other_bcast_period = params.para_other_bcast_period;
    result.para_other_scalar_repeat = params.para_other_scalar_repeat;
    result.para_use_vin_vout = params.para_use_vin_vout;

    // Bank 冲突：图着色 Slot 分配（与 add 对齐）
    result.para_num_slots = compute_slot_allocation_mul(
        params, result.para_slot_accesses, result.para_port_slots);
    result.para_bank_mode = (result.para_num_slots > 1)
                           ? MulBankMode::SAME_BANK : MulBankMode::DIFF_BANK;

    std::cout << "[Mul] Bank config:\n"
              << "  Input:  Bank=" << (int)params.para_input_bank
              << ", Addr=" << (int)params.para_input_addr << "\n"
              << "  Other:  Bank=" << (int)params.para_other_bank
              << ", Addr=" << (int)params.para_other_addr << "\n"
              << "  Output: Bank=" << (int)params.para_output_bank
              << ", Addr=" << (int)params.para_output_addr << "\n";
    if (params.para_rtovr_read_extend_loops > 0) {
        std::cout << "  RTOVR read extend loops: +" << (int)params.para_rtovr_read_extend_loops << "\n";
    }

    if (result.para_num_slots > 1) {
        std::cout << "  [Conflict] num_slots=" << (int)result.para_num_slots
                  << ", using EMBED scheduling (slots: r0=" << (int)result.para_port_slots[0]
                  << ", r1=" << (int)result.para_port_slots[1]
                  << ", w0=" << (int)result.para_port_slots[2] << ")\n";
    } else {
        std::cout << "  No conflict → DIFF_BANK\n";
    }

    // 计算循环参数
    const uint32_t total_elems    = params.para_n * params.para_c * params.para_h * params.para_w;
    const uint32_t elems_per_word = params.get_elems_per_word();
    const uint32_t total_steps    = (total_elems + elems_per_word - 1) / elems_per_word;

    result.para_total_steps    = total_steps;
    result.para_total_elements = total_elems;

    // 嵌套循环（N×C×H 与 W，与 add 对齐）
    const uint32_t w_steps      = params.para_w / elems_per_word;
    const uint32_t outer_loops  = params.para_n * params.para_c * params.para_h;
    result.para_embed_loops     = static_cast<uint16_t>(outer_loops);
    result.para_inner_loops     = static_cast<uint16_t>(w_steps);

    // UR 微指令（保存 CRU 供 get_iq_files 提取 CODE）
    gen_ur_insts_impl(params, result);

    // 计算单元微指令
    gen_compute_impl(params, result);

    // 流水线周期估算
    constexpr uint32_t FPMUL_LATENCY = 4;
    constexpr uint32_t BATCH         = 4;
    if (result.para_num_slots <= 1) {
        result.para_total_cycles = FPMUL_LATENCY + (total_steps - 1) * BATCH;
    } else {
        result.para_total_cycles = total_steps * BATCH + FPMUL_LATENCY + total_steps * BATCH;
    }

    return result;
}

// ============================================================================
// get_iq_files：按照 add_op 的大端风格序列化 IQ 文件
// ============================================================================

std::vector<IqInstructionFile> MulOpInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;

    // ------------------------------------------------------------------
    // 序列化辅助（与 add_op.cpp 完全一致的大端方案）
    // ------------------------------------------------------------------
    constexpr uint32_t BITS_EMBED     = 3;
    constexpr uint32_t BITS_EMBED_END = 6;
    constexpr uint32_t BITS_LOOPS     = 10;
    constexpr uint32_t BITS_COND      = 7;
    constexpr uint32_t BITS_DLY       = 3;
    constexpr uint32_t BITS_INC       = 4;
    constexpr uint32_t BITS_INC_EMBED = 6;
    constexpr uint32_t MASK_EMBED     = (1u << BITS_EMBED)     - 1;
    constexpr uint32_t MASK_EMBED_END = (1u << BITS_EMBED_END) - 1;
    constexpr uint32_t MASK_LOOPS     = (1u << BITS_LOOPS)     - 1;
    constexpr uint32_t MASK_COND      = (1u << BITS_COND)      - 1;
    constexpr uint32_t MASK_DLY       = (1u << BITS_DLY)       - 1;
    constexpr uint32_t MASK_INC       = (1u << BITS_INC)       - 1;
    constexpr uint32_t MASK_INC_EMBED = (1u << BITS_INC_EMBED) - 1;

    // 将头部 41-bit 打包为 uint64_t（大端：MSB优先）
    auto serialize_header_bits = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                     uint8_t cond, uint8_t dly, uint8_t inc,
                                     uint8_t embed_end_bits, uint8_t inc_embed_bits) -> uint64_t {
        uint64_t bits = 0;
        uint32_t pos  = 0;
        uint8_t embed_end = (embed == 0) ? (embed_end_bits & MASK_EMBED_END) : 0u;
        uint8_t inc_embed = (embed == 0) ? (inc_embed_bits & MASK_INC_EMBED) : 0u;
        // 从 LSB 依次压入（与 add 完全相同顺序）
        bits |= (uint64_t)(inc_embed & MASK_INC_EMBED) << pos; pos += BITS_INC_EMBED;
        bits |= (uint64_t)(inc & MASK_INC)             << pos; pos += BITS_INC;
        bits |= (uint64_t)(dly & MASK_DLY)             << pos; pos += BITS_DLY;
        bits |= (uint64_t)(cond & MASK_COND)           << pos; pos += BITS_COND;
        bits |= (uint64_t)(loops & MASK_LOOPS)         << pos; pos += BITS_LOOPS;
        bits |= (uint64_t)(embed_end & MASK_EMBED_END) << pos; pos += BITS_EMBED_END;
        bits |= (uint64_t)(embed & MASK_EMBED)         << pos; pos += BITS_EMBED;
        bits |= (uint64_t)(jump & 1u)                  << pos; pos += 1;
        bits |= (uint64_t)(vld  & 1u)                  << pos;
        return bits;
    };

    auto serialize_header = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, uint8_t inc,
                                uint8_t embed_end_bits, uint8_t inc_embed_bits) -> std::vector<uint8_t> {
        uint64_t bits = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc,
                                              embed_end_bits, inc_embed_bits);
        std::vector<uint8_t> bytes;
        // 大端：高字节先存
        for (int i = 5; i >= 0; --i)
            bytes.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFF));
        return bytes;
    };

    // CODE 序列化（MSB 字节优先）
    auto serialize_code = [](uint64_t code, uint16_t code_bits) -> std::vector<uint8_t> {
        std::vector<uint8_t> bytes;
        uint16_t num_bytes = (code_bits + 7) / 8;
        for (int i = num_bytes - 1; i >= 0; --i)
            bytes.push_back(static_cast<uint8_t>((code >> (i * 8)) & 0xFF));
        return bytes;
    };

    // RtoVR CODE 序列化（280bit = 35 bytes，大端）
    auto serialize_rtovr_code = [](const std::vector<uint32_t>& rtovr_words) -> std::vector<uint8_t> {
        std::vector<uint8_t> bytes;
        const size_t max_bytes = 35;
        for (size_t i = 0; i < rtovr_words.size() && bytes.size() < max_bytes; ++i) {
            uint32_t word = rtovr_words[i];
            if (i == 8) {
                // word8 只取 bits[23:0]（高 8 bit 是填充位）
                for (int j = 2; j >= 0 && bytes.size() < max_bytes; --j)
                    bytes.push_back((word >> (j * 8)) & 0xFF);
                continue;
            }
            for (int j = 3; j >= 0 && bytes.size() < max_bytes; --j)
                bytes.push_back((word >> (j * 8)) & 0xFF);
        }
        return bytes;
    };

    // 通用 make_instruction（短 CODE 走位拼接；长 CODE 走 header+code 拼接）
    auto make_instruction = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, int8_t inc,
                                uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                const std::vector<uint8_t>& code_bytes,
                                int code_bits = -1) -> std::vector<uint8_t> {
        if (code_bits > 0 && code_bits <= 23) {
            uint64_t h = serialize_header_bits(vld, jump, embed, loops, cond, dly,
                                               static_cast<uint8_t>(inc & 0xF),
                                               embed_end_bits, inc_embed_bits);
            uint64_t c = 0;
            for (uint8_t b : code_bytes) c = (c << 8) | b;
            if (code_bits < 64) c &= ((1ULL << code_bits) - 1);
            uint64_t total = (h << code_bits) | c;
            int total_width = 41 + code_bits;
            int num_bytes   = (total_width + 7) / 8;
            std::vector<uint8_t> ret;
            for (int i = num_bytes - 1; i >= 0; --i)
                ret.push_back(static_cast<uint8_t>((total >> (i * 8)) & 0xFF));
            return ret;
        } else {
            // 长 CODE（RtoVR 280bit）：header 拼接
            auto header = serialize_header(vld, jump, embed, loops, cond, dly,
                                           static_cast<uint8_t>(inc & 0xF),
                                           embed_end_bits, inc_embed_bits);
            header.insert(header.end(), code_bytes.begin(), code_bytes.end());
            return header;
        }
    };

    // UR-W0 专用序列化（69bit = 41+28，超过 64bit，借用 __int128）
    auto serialize_ur_wdata_inst = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                       uint8_t cond, uint8_t dly, uint8_t inc,
                                       uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                       uint32_t code_33) -> std::vector<uint8_t> {
        uint64_t header = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc,
                                                embed_end_bits, inc_embed_bits);
        unsigned __int128 inst_74 = (static_cast<unsigned __int128>(header) << 33) |
                                    static_cast<unsigned __int128>(code_33 & 0x1FFFFFFFFu);
        std::vector<uint8_t> bytes;
        for (int i = 9; i >= 0; --i)
            bytes.push_back(static_cast<uint8_t>((inst_74 >> (i * 8)) & 0xFF));
        return bytes;
    };

    // ------------------------------------------------------------------
    // 循环参数计算
    // ------------------------------------------------------------------
    const uint16_t loops_inner = (para_total_steps >= 1) ? (para_total_steps - 1) : 0;
    const uint8_t inc_inner = 1u;
    constexpr uint16_t kFpmulPipelineExtra = 10;
    constexpr uint32_t kMaxLoopsField = 1023u;  // 10-bit loops field
    const uint32_t read_route_extra_loops = static_cast<uint32_t>(para_rtovr_read_extend_loops);
    auto clamp_loops_field = [&](uint32_t loops) -> uint16_t {
        return static_cast<uint16_t>(std::min<uint32_t>(loops, kMaxLoopsField));
    };
    auto add_read_route_extension = [&](uint32_t base_loops, bool is_read_route) -> uint16_t {
        uint32_t loops = base_loops;
        if (is_read_route) {
            loops += read_route_extra_loops;
        }
        return clamp_loops_field(loops);
    };

    // ------------------------------------------------------------------
    // Bank 冲突调度参数
    // 当 num_slots > 1 时，使用 v0.3 EMBED EXE_ARRAY_INST 模式：
    //   INIT(EMBED=1) + Read(EMBED=0) + NOP(EMBED=0,EMBED_END) + JUMP
    // 硬件自动交替发射 Read/NOP，地址通过 lev1_cnt 自增。
    // 2N 条展开指令压缩为 4 条。
    // ------------------------------------------------------------------
    const uint8_t num_slots = (para_num_slots > 0) ? para_num_slots : 1;
    const bool use_bc_unroll = (num_slots > 1);
    const uint8_t bc_dly = (num_slots >= 2) ? static_cast<uint8_t>(num_slots - 1) : 0;

    // ------------------------------------------------------------------
    // NOP bank 全局计算：选择一个不与 input/other/output 任何 bank 冲突的 bank
    // 避免 NOP 的 bank 字段干扰 UR 仲裁器对实际数据 bank 的处理
    // ------------------------------------------------------------------
    uint32_t nop_bank_global = 7u;  // 默认 bank 7
    bool is_rw_conflict = false;    // 读写冲突 (input==output 或 other==output)
    bool is_triple_conflict = false; // 三路冲突 (input==other==output)
    if (use_bc_unroll) {
        const uint32_t r0_bank = aiacc::op::extract_ur_read_port0_code(para_ur_read_crus[0]);
        const uint32_t r1_bank = aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
        const uint32_t w0_bank = aiacc::op::extract_ur_write_port0_code(para_ur_write_crus[0]);
        const uint32_t input_bank  = (r0_bank >> 1) & 0x7u;
        const uint32_t other_bank  = (r1_bank >> 1) & 0x7u;
        const uint32_t output_bank = (w0_bank >> 1) & 0x7u;
        // 三路冲突: input==other==output
        is_triple_conflict = (input_bank == other_bank && input_bank == output_bank);
        // 二路读写冲突: input!=other 但有冲突 → 必是读写冲突
        is_rw_conflict = (!is_triple_conflict && input_bank != other_bank);
        // 从 bank 7 开始向下搜索一个空闲 bank
        for (uint32_t b = 7; ; b = (b == 0) ? 7 : b - 1) {
            if (b != input_bank && b != other_bank && b != output_bank) {
                nop_bank_global = b;
                break;
            }
            if (b == 0) { nop_bank_global = 7; break; }  // 所有 bank 都被占用，回退
        }
    }
    const uint32_t nop_read_code = (nop_bank_global << 1) | 0u;  // {bank, re=0}

    // ------------------------------------------------------------------
    // 辅助 lambda: 修改 UR CODE 中的 addr 字段 (bits [11:4])
    // ------------------------------------------------------------------
    auto set_ur_code_addr = [](uint32_t code, uint32_t new_addr) -> uint32_t {
        return (code & ~(0xFFu << 4)) | ((new_addr & 0xFFu) << 4);
    };

    // ------------------------------------------------------------------
    // UR 读端口 0: input (r0)
    // Bank 冲突时：NOP 交错展开
    // 原因：UR user_register.v 的优先级仲裁中，当 port0 idle 时，
    //       aiacc_top 将 cru_ur_rdata[0] 清零（rbank=0），阻塞低优先级 port。
    // 解法：R0=[Real, NOP(bank=7), Real, NOP(bank=7), ...]
    //        R1=[NOP(bank=7), Real, NOP(bank=7), Real, ...]
    //       NOP 的 bank=7 使优先级链在 bank=0 上不匹配，让对方 port 通过。
    // ------------------------------------------------------------------
    {
        IqInstructionFile file;
        file.para_iq_id       = iq::IQ_ID_UR_RDATA_0;
        file.para_iq_name     = iq::IQ_NAME_UR_RDATA_0;
        file.para_width_bits  = 41 + 17;

        uint32_t base_code  = aiacc::op::extract_ur_read_port0_code(para_ur_read_crus[0]);
        uint32_t base_addr  = (base_code >> 4) & 0xFF;
        auto zero_code      = serialize_code(0, 17);

        if (use_bc_unroll) {
            // EMBED 模式 (v0.3 EXE_ARRAY_INST):
            //   INIT(EMBED=1, LOOPS=N-1, INC=1) → 外层循环 N 次，地址步长 1
            //   Read(EMBED=0, INC_EMBED=1)       → 真实读取，存入 r_embed0_inst[0]
            //   NOP (EMBED=0, INC_EMBED=1, EMBED_END=1) → 存入 r_embed0_inst[1]
            // 硬件自动: cycle0=Read(addr+0), cycle1=NOP, cycle2=Read(addr+1), ...
            auto nop_bytes  = serialize_code(nop_read_code, 17);
            auto read_bytes = serialize_code(base_code, 17);

            // INIT: EMBED=1, LOOPS=N-1, INC=1
            auto init = make_instruction(1, 0, 1u, loops_inner, 0, 0, 1, 0u, 0u, zero_code, 17);
            file.para_data.insert(file.para_data.end(), init.begin(), init.end());
            if (is_triple_conflict) {
                // 三路冲突: R0 在 slot 0 → Read, NOP, NOP
                auto body_read = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, read_bytes, 17);
                file.para_data.insert(file.para_data.end(), body_read.begin(), body_read.end());
                auto body_nop1 = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, nop_bytes, 17);
                file.para_data.insert(file.para_data.end(), body_nop1.begin(), body_nop1.end());
                auto end_nop2 = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, nop_bytes, 17);
                file.para_data.insert(file.para_data.end(), end_nop2.begin(), end_nop2.end());
            } else {
                // 2-slot: Read + NOP
                // BODY: Read (EMBED=0, LOOPS=0, INC_EMBED=0x01)
                auto body = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, read_bytes, 17);
                file.para_data.insert(file.para_data.end(), body.begin(), body.end());
                // END: NOP (EMBED=0, LOOPS=0, INC_EMBED=0x01, EMBED_END=0x01)
                auto end_nop = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, nop_bytes, 17);
                file.para_data.insert(file.para_data.end(), end_nop.begin(), end_nop.end());
            }
        } else {
            // input(rdata_0)扁平循环(原行为):LOOPS=255, INC=1 → addr 0..255。
            // DLY=1:首拍延迟 1 cycle,补偿 other 嵌套 EMBED=1 INIT 的 1 拍空转,
            //        使 input/other 两路读流在 FPMUL 输入端对齐(广播 period>0 场景)。
            auto code_bytes = serialize_code(base_code, 17);
            const uint8_t r0_dly = (para_other_bcast_period > 0) ? 1u : 0u;
            auto inst = make_instruction(1, 0, 0u, loops_inner, 0, r0_dly, inc_inner, 0u, 0u, code_bytes, 17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // ------------------------------------------------------------------
    // UR 读端口 1: other (r1)
    // Bank 冲突时：EMBED 模式（与 R0 互补时序，NOP 在前）
    // 硬件: cycle0=NOP, cycle1=Read(addr+0), cycle2=NOP, cycle3=Read(addr+1), ...
    // ------------------------------------------------------------------
    {
        IqInstructionFile file;
        file.para_iq_id      = iq::IQ_ID_UR_RDATA_1;
        file.para_iq_name    = iq::IQ_NAME_UR_RDATA_1;
        file.para_width_bits = 41 + 17;

        auto zero_code     = serialize_code(0, 17);

        if (use_bc_unroll) {
            uint32_t base_code = aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
            uint32_t base_addr = (base_code >> 4) & 0xFF;
            auto nop_bytes  = serialize_code(nop_read_code, 17);
            auto read_bytes = serialize_code(base_code, 17);

            // INIT: EMBED=1, LOOPS=N-1, INC=1
            auto init = make_instruction(1, 0, 1u, loops_inner, 0, 0, 1, 0u, 0u, zero_code, 17);
            file.para_data.insert(file.para_data.end(), init.begin(), init.end());
            if (is_triple_conflict) {
                // 三路冲突: R1 在 slot 1 → NOP, Read, NOP
                auto body_nop1 = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, nop_bytes, 17);
                file.para_data.insert(file.para_data.end(), body_nop1.begin(), body_nop1.end());
                auto body_read = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, read_bytes, 17);
                file.para_data.insert(file.para_data.end(), body_read.begin(), body_read.end());
                auto end_nop2 = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, nop_bytes, 17);
                file.para_data.insert(file.para_data.end(), end_nop2.begin(), end_nop2.end());
            } else if (is_rw_conflict) {
                // RW 冲突: R1 和 R0 同相 (Read 先, NOP 后)
                // R0 和 R1 不同 bank，不需要互相错开
                auto body_read = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, read_bytes, 17);
                file.para_data.insert(file.para_data.end(), body_read.begin(), body_read.end());
                auto end_nop = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, nop_bytes, 17);
                file.para_data.insert(file.para_data.end(), end_nop.begin(), end_nop.end());
            } else {
                // RR 冲突: R1 和 R0 反相 (NOP 先, Read 后)
                auto body_nop = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, nop_bytes, 17);
                file.para_data.insert(file.para_data.end(), body_nop.begin(), body_nop.end());
                auto end_read = make_instruction(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, read_bytes, 17);
                file.para_data.insert(file.para_data.end(), end_read.begin(), end_read.end());
            }
        } else if (para_other_scalar_repeat) {
            // Scalar period-1 broadcast without EMBED.  Execute one normal
            // LOOP instruction for every input word while keeping the other
            // UR address fixed (INC=0).
            uint32_t base_code =
                aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
            auto code_bytes = serialize_code(base_code, 17);
            auto inst = make_instruction(
                1, 0, 0u, loops_inner, 0, 0, 0,
                0u, 0u, code_bytes, 17);
            file.para_data.insert(
                file.para_data.end(), inst.begin(), inst.end());
        } else if (para_other_bcast_period > 0) {
            // ===== 广播分支(other 复读),仅 period>0 启用,act_fn(period=0)不进此分支 =====
            // 两层嵌套:外层 EMBED=1 共 outer 次;内层 EMBED=0 读 period 个 word,
            // INC_EMBED=0 → 外层计数不累加进地址 → other 地址只走 0..period-1,每个外层回绕重读。
            uint32_t base_code = aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
            auto read_bytes = serialize_code(base_code, 17);
            const uint16_t inner = para_other_bcast_period;                 // 内层步数(如 8)
            const uint16_t outer = static_cast<uint16_t>((loops_inner + 1) / inner);  // 外层次数(如 32)
            // 外层 header: EMBED=1, LOOPS=outer-1; 外层 INC=0(广播下外层不推进地址,INC_EMBED 也已关)
            auto outer_init = make_instruction(1, 0, 1u, (uint16_t)(outer - 1), 0, 0, 0, 0u, 0u, zero_code, 17);
            file.para_data.insert(file.para_data.end(), outer_init.begin(), outer_init.end());
            // 内层 body: EMBED=0, LOOPS=inner-1, INC=1, INC_EMBED=0(不累加外层), EMBED_END=0x01(0 层为外层体结束)
            auto inner_body = make_instruction(1, 0, 0u, (uint16_t)(inner - 1), 0, 0, 1, 0x01, 0x00, read_bytes, 17);
            file.para_data.insert(file.para_data.end(), inner_body.begin(), inner_body.end());
        } else {
            uint32_t base_code = aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
            auto code_bytes = serialize_code(base_code, 17);
            auto inst = make_instruction(1, 0, 0u, loops_inner, 0, 0, inc_inner, 0u, 0u, code_bytes, 17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // ------------------------------------------------------------------
    // RtoVR 路由 IQ 文件
    // NOP 交错模式下:
    //   rdata_0 在 cycle 1,3,5,... 更新（input）
    //   rdata_1 在 cycle 2,4,6,... 更新（other） 
    //   cycle 2,4,6,...: 两路同时有效 → DVR 配对正确
    //   cycle 3,5,7,...: rdata_0=new, rdata_1=old → 配对错误
    // 因此读路由必须每 2 cycle fire 一次（展开, DLY=1），
    // 只在 even cycle 捕获，确保 DVR 始终持有正确配对。
    // ------------------------------------------------------------------
    for (const auto& route : para_rtovr_routes) {
        const uint8_t target_port = route.first;
        const uint8_t src_id      = route.second;
        // 读侧路由：直连模式下是 FPMUL_S0/S1；VIN 模式下 VIN0_S/VIN1_S
        // 也承载 UR 读流，同样属于读侧（非 VIN 模式下不会出现 VIN 端口，
        // 行为不变）。
        const bool is_read_route = (target_port == RTOVR_OUT_DVR_FPMUL_S0 ||
                                    target_port == RTOVR_OUT_DVR_FPMUL_S1 ||
                                    target_port == RTOVR_OUT_DVR_VIN0_S ||
                                    target_port == RTOVR_OUT_DVR_VIN1_S);

        IqInstructionFile file;
        file.para_iq_id      = is_read_route ? iq::IQ_ID_RTOVR_TO_FPMUL
                                             : iq::IQ_ID_RTOVR_TO_UR;
        file.para_iq_name    = "rtovr-" + std::to_string(target_port);
        file.para_width_bits = 41 + 7;

        const uint8_t route_code = static_cast<uint8_t>((src_id << 1) | 1u);
        auto code_bytes = serialize_code(route_code, 7);
        auto zero_code  = serialize_code(0u, 7);

        if (use_bc_unroll && is_read_route) {
            // NOP 交错: S0/S1 用 LOOP 模式每 cycle fire
            // 不展开——testbench 串行加载 IQ，展开上百条会导致
            // S0 比 S1 晚上百个 cycle start，引起配对偏移。
            // LOOP 只有 2 条指令（1 LOOP + 1 END），加载几乎同时。
            // DVR 每 cycle 更新：
            //   even cycle: rdata_0(held) + rdata_1(fresh) → 正确配对
            //   odd  cycle: rdata_0(fresh) + rdata_1(held) → 错误配对
            // FPMUL 交替产生对/错结果，UR Write 每 2 cycle 抓对的。
            uint16_t total_data_cycles = static_cast<uint16_t>(static_cast<uint32_t>(num_slots) * (loops_inner + 1));
            uint16_t route_loops = add_read_route_extension(static_cast<uint32_t>(total_data_cycles - 1), true);
            uint8_t base_dly = 2u;  // +1 补偿 EMBED INIT 开销
            uint32_t total_dly = static_cast<uint32_t>(base_dly);
            emit_dummy_for_long_delay(total_dly, [&]() {
                auto dummy = make_instruction(1, 0, 0, 0, 0, kMaxDlyField, 0, 0, 0, zero_code, 7);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            });
            uint8_t dly = static_cast<uint8_t>(total_dly);
            auto inst = make_instruction(1, 0, 0u, route_loops, 0, dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        } else if (para_use_vin_vout) {
            // VIN/VOUT 直通时序（镜像 sub 算子 wave-1 已在 RTL 验证的调度）：
            //   UR 读 dly=0 → VIN 路由 dly=1 → FPMUL_S 路由 dly=2 → FPMUL dly=2
            //   → VOUT0 路由 dly=8 → UVR 路由 dly=9 → UR-W0 dly=11
            // （VIN/VOUT0 使能流见下方 IQ 68/69/70 段。）
            // 该分支仅与无 bank 冲突的流式路径组合调度过（mul LSU 流程）；
            // bc_unroll / bcast / scalar_repeat 组合未校准。
            uint8_t base_dly;
            if (target_port == RTOVR_OUT_DVR_VIN0_S || target_port == RTOVR_OUT_DVR_VIN1_S) {
                base_dly = 1u;  // UR rdata → VIN 暂存
            } else if (target_port == RTOVR_OUT_DVR_FPMUL_S0 ||
                       target_port == RTOVR_OUT_DVR_FPMUL_S1) {
                base_dly = 2u;  // VIN_D → FPMUL 操作数
            } else if (target_port == RTOVR_OUT_DVR_VOUT0_S) {
                base_dly = 8u;  // FPMUL_D → VOUT0 暂存
            } else {
                base_dly = 9u;  // VOUT0_D → UR 写数据
            }
            // DLY 8/9 超出 3-bit 字段上限：先垫 1 条 8 拍 dummy
            // （embed=7 NOP，与 bcast pad / bc_unroll dummy 同款），
            // 剩余节拍放进首条真实指令的 DLY。
            uint8_t dly;
            if (base_dly > kMaxDlyField) {
                auto dummy = make_instruction(1, 0, 7u, 0, 0, kMaxDlyField, 0, 0, 0, zero_code, 7);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
                dly = static_cast<uint8_t>(base_dly - 8u);
            } else {
                dly = base_dly;
            }
            // 所有路由统一使用宽裕窗口（loops_inner + kFpmulPipelineExtra）：
            // 多余的 sel 周期只会在流尾重复路由寄存器保持值，UR-W0 不会
            // 把它们写出（sub 的 loops_drain 同款策略）。
            const uint16_t route_loops = add_read_route_extension(
                static_cast<uint32_t>(loops_inner) + kFpmulPipelineExtra, is_read_route);
            auto inst = make_instruction(1, 0, 0u, route_loops, 0, dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        } else {
            // 写路由和无冲突: LOOP 模式
            uint32_t route_loops_base;
            if (use_bc_unroll) {
                uint16_t total_data_cycles = static_cast<uint16_t>(static_cast<uint32_t>(num_slots) * (loops_inner + 1));
                route_loops_base = static_cast<uint32_t>(total_data_cycles + kFpmulPipelineExtra - 1);
            } else {
                // 广播(period>0): input DLY=1 / other EMBED 各吃 1 拍,两路读整体晚 1 拍。
                // 读路由本来 = loops_inner(无余量),需 +1 迭代才能把最后 1 个元素(product255)送进 FPMUL。
                const uint32_t bcast_read_extra = (is_read_route && para_other_bcast_period > 0) ? 1u : 0u;
                route_loops_base = is_read_route ? static_cast<uint32_t>(loops_inner + bcast_read_extra)
                                                 : static_cast<uint32_t>(loops_inner + kFpmulPipelineExtra);
            }
            uint16_t route_loops = add_read_route_extension(route_loops_base, is_read_route);
            // 广播(period>0): UR-W 加了 1 拍 dummy,写路由(RtoVR→UR)随之 +1(6→7)保持同步,
            // 否则写路由比 UR-W 早结束 1 拍,最后一行(product255)拿到上一拍残留。
            const uint8_t wr_route_extra = (!is_read_route && para_other_bcast_period > 0) ? 1u : 0u;
            uint8_t base_dly = (is_read_route ? 1u : (use_bc_unroll ? 7u : 6u)) + wr_route_extra;
            uint32_t total_dly = static_cast<uint32_t>(base_dly);
            emit_dummy_for_long_delay(total_dly, [&]() {
                auto dummy = make_instruction(1, 0, 0, 0, 0, kMaxDlyField, 0, 0, 0, zero_code, 7);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            });
            uint8_t dly = static_cast<uint8_t>(total_dly);
            auto inst = make_instruction(1, 0, 0u, route_loops, 0, dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }

        auto end_code = serialize_code(0u, 7);
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 7);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // ------------------------------------------------------------------
    // VIN/VOUT0 使能流 (IQ 68/69/70)
    // VIN0/VIN1/VOUT0 是 CRU vld 门控的一级暂存寄存器（IPR/OPR），
    // {smc_id_en, vld} 需要在整条数据流 + drain 期间保持有效：
    //   VIN 使能 dly=1（跟随 VIN 路由），VOUT0 使能 dly=8（跟随 VOUT0 路由），
    //   与 sub 算子 wave-1 一致。多余的使能周期只会重复捕获保持值，无害。
    // ------------------------------------------------------------------
    if (para_use_vin_vout) {
        constexpr uint8_t kDefaultSmcIdEn = 31;  // GPLPU V1.0: enable SMC0..SMC31
        const uint8_t vin_code = static_cast<uint8_t>(((kDefaultSmcIdEn & 0x1Fu) << 1) | 1u);
        const uint16_t vin_loops = clamp_loops_field(
            static_cast<uint32_t>(loops_inner) + kFpmulPipelineExtra + 8u);
        auto append_vin_iq = [&](uint32_t iq_id, const char* name, uint8_t dly) {
            IqInstructionFile file;
            file.para_iq_id      = iq_id;
            file.para_iq_name    = name;
            file.para_width_bits = 41 + 7;
            auto code_bytes = serialize_code(vin_code, 7);
            auto zero_code  = serialize_code(0u, 7);
            auto inst = make_instruction(1, 0, 0u, vin_loops, 0, dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 7);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
            files.push_back(file);
        };
        append_vin_iq(iq::IQ_ID_VIN0,  "68_vin0",  1u);
        append_vin_iq(iq::IQ_ID_VIN1,  "69_vin1",  1u);
        append_vin_iq(iq::IQ_ID_VOUT0, "70_vout0", 8u);
    }

    // ------------------------------------------------------------------
    // FPMUL 计算指令 (DLY=2, 不受 bank 冲突影响)
    // ------------------------------------------------------------------
    {
        IqInstructionFile file;
        file.para_iq_id      = iq::IQ_ID_FPMUL;
        file.para_iq_name    = iq::IQ_NAME_FPMUL;
        file.para_width_bits = 41 + 8;

        auto code_bytes   = serialize_code(para_fpmul_inst, 8);
        auto zero_code    = serialize_code(0u, 8);

        uint32_t total_dly = use_bc_unroll ? 3u : 2u;  // +1 补偿 EMBED INIT 开销
        emit_dummy_for_long_delay(total_dly, [&]() {
            auto dummy = make_instruction(1, 0, 0, 0, 0, kMaxDlyField, 0, 0, 0, zero_code, 8);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
        });
        uint8_t dly = static_cast<uint8_t>(total_dly);
        uint16_t fpmul_loops;
        if (use_bc_unroll) {
            // NOP 交错: 总 data cycles = num_slots * (loops_inner + 1)
            uint16_t total_data_cycles = static_cast<uint16_t>(static_cast<uint32_t>(num_slots) * (loops_inner + 1));
            fpmul_loops = static_cast<uint16_t>(total_data_cycles + kFpmulPipelineExtra - 1);
        } else {
            fpmul_loops = static_cast<uint16_t>(loops_inner + kFpmulPipelineExtra);
        }
        auto inst = make_instruction(1, 0, 0u, fpmul_loops, 0, dly, 0, 0u, 0u, code_bytes, 8);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

        auto end_code = serialize_code(0u, 8);
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 8);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // ------------------------------------------------------------------
    // UR 写端口 0: output (w0)
    // 无冲突 DLY=8; 有冲突时使用 EMBED 压缩
    // ------------------------------------------------------------------
    {
        IqInstructionFile file;
        file.para_iq_id      = iq::IQ_ID_UR_WDATA_0;
        file.para_iq_name    = iq::IQ_NAME_UR_WDATA_0;
        file.para_width_bits = 41 + 33;

        uint32_t base_code = aiacc::op::extract_ur_write_port0_code(para_ur_write_crus[0]);
        uint32_t base_addr = (base_code >> 4) & 0xFF;

        if (use_bc_unroll) {
            // EMBED 模式: dummy(EMBED=7) + INIT + [Write+NOP 或 NOP+Write]
            auto dummy = serialize_ur_wdata_inst(1, 0, 7u, 0, 0, 0, 0, 0, 0, 0);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            // INIT: EMBED=1, LOOPS=N-1, INC=1, DLY=0
            auto init = serialize_ur_wdata_inst(1, 0, 1u, loops_inner, 0, 0, 1, 0u, 0u, 0);
            file.para_data.insert(file.para_data.end(), init.begin(), init.end());
            if (is_triple_conflict) {
                // 三路冲突: W0 在 slot 2 → NOP, NOP, Write
                // NOP DLY=5: 首次延迟 (从波形校准)
                auto body_nop1 = serialize_ur_wdata_inst(1, 0, 0u, 0, 0, 5, 0, 0u, 0x01, 0);
                file.para_data.insert(file.para_data.end(), body_nop1.begin(), body_nop1.end());
                auto body_nop2 = serialize_ur_wdata_inst(1, 0, 0u, 0, 0, 0, 0, 0u, 0x01, 0);
                file.para_data.insert(file.para_data.end(), body_nop2.begin(), body_nop2.end());
                auto end_write = serialize_ur_wdata_inst(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, base_code);
                file.para_data.insert(file.para_data.end(), end_write.begin(), end_write.end());
            } else if (is_rw_conflict) {
                // RW 冲突: W0 和 R0 反相 → NOP 先, Write 后
                // NOP DLY=5: W0 相对 R0 延迟 8 拍 (波形实测校准)
                auto body_nop = serialize_ur_wdata_inst(1, 0, 0u, 0, 0, 5, 0, 0u, 0x01, 0);
                file.para_data.insert(file.para_data.end(), body_nop.begin(), body_nop.end());
                auto end_write = serialize_ur_wdata_inst(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, base_code);
                file.para_data.insert(file.para_data.end(), end_write.begin(), end_write.end());
            } else {
                // RR 冲突: W0 和 R0 同相 → Write 先, NOP 后
                auto body = serialize_ur_wdata_inst(1, 0, 0u, 0, 0, 7, 0, 0u, 0x01, base_code);
                file.para_data.insert(file.para_data.end(), body.begin(), body.end());
                auto end_nop = serialize_ur_wdata_inst(1, 0, 0u, 0, 0, 0, 0, 0x01, 0x01, 0);
                file.para_data.insert(file.para_data.end(), end_nop.begin(), end_nop.end());
            }
        } else {
            // 广播(period>0): input 加了 DLY=1,乘积流整体晚 1 拍。写回 DLY 已顶格 7,
            // 无法再用 DLY 字段 +1,故在主写回前加 1 条 dummy(embed=7, code=0)消 1 拍,
            // 使写回整体延后 1 拍,line0 正好对上乘积0(否则输出整体下移 1 行)。
            if (para_other_bcast_period > 0) {
                auto pad = serialize_ur_wdata_inst(1, 0, 7u, 0, 0, 0, 0, 0u, 0u, 0);
                file.para_data.insert(file.para_data.end(), pad.begin(), pad.end());
            }
            // 无冲突: 一条 LOOP+INC，DLY=7 等待 FPMUL 结果
            if (para_use_vin_vout) {
                // VIN/VOUT 直通: 写回节拍推迟到 11（DLY 顶格 7 放不下，
                // 用 1 条 8 拍 dummy + DLY=3 拼出），对齐 VOUT0_D →
                // UVR_WDATA_0 路由(9) 之后的到达时刻（sub wave-1 同款）。
                auto dummy = serialize_ur_wdata_inst(1, 0, 7u, 0, 0, kMaxDlyField, 0, 0u, 0u, 0);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
                auto inst = serialize_ur_wdata_inst(1, 0, 0u, loops_inner, 0, 3, inc_inner, 0u, 0u, base_code);
                file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            } else {
                auto inst = serialize_ur_wdata_inst(1, 0, 0u, loops_inner, 0, 7, inc_inner, 0u, 0u, base_code);
                file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            }
        }

        // END instruction
        auto end_inst = serialize_ur_wdata_inst(1, 1, 0, 0, 0, 2, 0, 0u, 0u, 0);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }



    return files;
}

// ============================================================================
// MulOpInstructions::serialize
// ============================================================================

std::vector<uint8_t> MulOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto push_u32 = [&](uint32_t v) {
        result.push_back( v        & 0xFF);
        result.push_back((v >> 8)  & 0xFF);
        result.push_back((v >> 16) & 0xFF);
        result.push_back((v >> 24) & 0xFF);
    };
    push_u32(para_total_steps);
    push_u32(para_total_elements);
    push_u32(para_total_cycles);
    result.push_back(para_fpmul_inst);
    for (const auto& r : para_rtovr_routes) {
        result.push_back(r.first);
        result.push_back(r.second);
    }
    for (const auto& cru : para_ur_read_crus) {
        uint32_t ur_words[7];
        iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i = 0; i < 7; ++i) push_u32(ur_words[i]);
    }
    for (const auto& cru : para_ur_write_crus) {
        uint32_t ur_words[7];
        iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i = 0; i < 7; ++i) push_u32(ur_words[i]);
    }
    return result;
}

// ============================================================================
// OpBase 接口实现
// ============================================================================

std::string MulOp::get_name() const {
    return "Mul";
}

bool MulOp::calculate_golden(const app::AppOperatorRequest& req,
                              std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();
    const auto& inputs = req.para_inputs;
    std::vector<float> input_f32, other_f32;
    app::AppDataType dtype = app::AppDataType::FLOAT32;

    if (inputs.find("input_tensor") != inputs.end()) {
        const auto& t = inputs.at("input_tensor");
        dtype    = t.para_dtype;
        input_f32 = t.para_data_f32;
    }
    if (inputs.find("other_tensor") != inputs.end()) {
        other_f32 = inputs.at("other_tensor").para_data_f32;
    }

    size_t n = std::min(input_f32.size(), other_f32.size());
    for (size_t i = 0; i < n; ++i) {
        if (dtype == app::AppDataType::FLOAT32) {
            float out = input_f32[i] * other_f32[i];
            uint32_t bits;
            memcpy(&bits, &out, sizeof(float));
            golden_bin.push_back( bits        & 0xFF);
            golden_bin.push_back((bits >>  8)  & 0xFF);
            golden_bin.push_back((bits >> 16)  & 0xFF);
            golden_bin.push_back((bits >> 24)  & 0xFF);
        } else if (dtype == app::AppDataType::FLOAT16) {
            // [BUG FIX] 仿真器收到的操作数是经过 FP32→FP16 截断后再还原的值，
            // 因此 golden 也必须先将操作数截断到 FP16 精度后再做乘法，否则会出现精度不匹配。
            uint16_t a16 = app::float32_to_float16(input_f32[i]);
            uint16_t b16 = app::float32_to_float16(other_f32[i]);
            float a_truncated = app::float16_to_float32(a16);
            float b_truncated = app::float16_to_float32(b16);
            float out = a_truncated * b_truncated;
            uint16_t bits = app::float32_to_float16(out);
            golden_bin.push_back( bits       & 0xFF);
            golden_bin.push_back((bits >> 8) & 0xFF);
        }
    }
    return true;
}

void MulOp::fill_random_request(app::AppOperatorRequest& req,
                                std::mt19937& rng,
                                std::uniform_real_distribution<float>& data_dist,
                                const std::string& dtype_str) {
    req.para_operator = "Mul";
    uint32_t total = req.para_dimensions.para_n * req.para_dimensions.para_c *
                     req.para_dimensions.para_h * req.para_dimensions.para_w;
    app::AppDataType target_type = (dtype_str == "fp16")
                                 ? app::AppDataType::FLOAT16 : app::AppDataType::FLOAT32;

    app::AppTensorDesc input_desc;
    input_desc.para_name  = "input_tensor";
    input_desc.para_dtype = target_type;
    input_desc.para_shape = {req.para_dimensions.para_n, req.para_dimensions.para_c,
                             req.para_dimensions.para_h, req.para_dimensions.para_w};
    for (uint32_t i = 0; i < total; ++i)
        input_desc.para_data_f32.push_back(data_dist(rng));
    req.para_inputs["input_tensor"] = input_desc;

    app::AppTensorDesc other_desc;
    other_desc.para_name  = "other_tensor";
    other_desc.para_dtype = target_type;
    other_desc.para_shape = input_desc.para_shape;
    for (uint32_t i = 0; i < total; ++i)
        other_desc.para_data_f32.push_back(data_dist(rng));
    req.para_inputs["other_tensor"] = other_desc;

    // 默认模式：3 个不同 bank，保证无 bank 冲突（与 div 一致）
    std::uniform_int_distribution<int> bank_dist(0, 7);

    int input_bank, other_bank, output_bank;
    int input_addr, other_addr, output_addr;

    {
        std::vector<int> banks = {0, 1, 2, 3, 4, 5, 6, 7};
        std::shuffle(banks.begin(), banks.end(), rng);
        input_bank  = banks[0];
        other_bank  = banks[1];
        output_bank = banks[2];
    }

    // 计算每个 tensor 占用的 UR word 数
    uint32_t elems_per_word = (dtype_str == "fp16") ? 8u : 4u;
    uint32_t words_needed = (total + elems_per_word - 1) / elems_per_word;

    // 统计每个 bank 需要多少 word（mul 有 3 个 full-size tensor）
    std::map<int, int> bank_tensor_count;
    bank_tensor_count[input_bank]++;
    bank_tensor_count[other_bank]++;
    bank_tensor_count[output_bank]++;

    // 找最拥挤的 bank，确保 tensor_count * words_needed <= 256
    int max_count = 0;
    for (auto& [b, cnt] : bank_tensor_count) {
        if (cnt > max_count) max_count = cnt;
    }
    uint32_t max_words_per_tensor = (max_count > 0) ? (256u / static_cast<uint32_t>(max_count)) : 256u;
    uint32_t max_total_elems = max_words_per_tensor * elems_per_word;

    // 缩减维度直到满足约束
    while (req.para_dimensions.para_n * req.para_dimensions.para_c *
           req.para_dimensions.para_h * req.para_dimensions.para_w > max_total_elems) {
        if (req.para_dimensions.para_n > 1)      req.para_dimensions.para_n--;
        else if (req.para_dimensions.para_c > 1)  req.para_dimensions.para_c--;
        else if (req.para_dimensions.para_h > 1)  req.para_dimensions.para_h--;
        else break;
    }

    // 如果缩减了维度，需要重新计算和截断数据
    uint32_t new_total = req.para_dimensions.para_n * req.para_dimensions.para_c *
                         req.para_dimensions.para_h * req.para_dimensions.para_w;
    if (new_total != total) {
        total = new_total;
        words_needed = (total + elems_per_word - 1) / elems_per_word;
        req.para_inputs["input_tensor"].para_data_f32.resize(new_total);
        req.para_inputs["input_tensor"].para_shape = {
            req.para_dimensions.para_n, req.para_dimensions.para_c,
            req.para_dimensions.para_h, req.para_dimensions.para_w};
        req.para_inputs["other_tensor"].para_data_f32.resize(new_total);
        req.para_inputs["other_tensor"].para_shape =
            req.para_inputs["input_tensor"].para_shape;
    }

    // 按 bank 顺序分配地址，确保 addr + words_needed <= 256
    uint32_t bank_next[8] = {0};

    // 统计每个 bank 的实际总用量
    uint32_t bank_usage[8] = {0};
    bank_usage[input_bank & 7]  += words_needed;
    bank_usage[other_bank & 7]  += words_needed;
    bank_usage[output_bank & 7] += words_needed;

    // 每个 bank 的最大起始偏移 = 256 - bank_usage[b]
    for (int b = 0; b < 8; ++b) {
        int max_start = static_cast<int>(256 - bank_usage[b]);
        if (max_start < 0) max_start = 0;
        if (max_start > 0) {
            std::uniform_int_distribution<int> start_dist(0, max_start);
            bank_next[b] = static_cast<uint32_t>(start_dist(rng));
        }
    }

    input_addr  = static_cast<int>(bank_next[input_bank & 7]);
    bank_next[input_bank & 7] += words_needed;
    other_addr  = static_cast<int>(bank_next[other_bank & 7]);
    bank_next[other_bank & 7] += words_needed;
    output_addr = static_cast<int>(bank_next[output_bank & 7]);
    bank_next[output_bank & 7] += words_needed;

    auto set_int_param = [&req](const std::string& name, int val) {
        app::AppTensorDesc d;
        d.para_data_i32.push_back(val);
        req.para_parameters[name] = d;
    };
    set_int_param("input_bank",  input_bank);
    set_int_param("other_bank",  other_bank);
    set_int_param("output_bank", output_bank);
    set_int_param("input_addr",  input_addr);
    set_int_param("other_addr",  other_addr);
    set_int_param("output_addr", output_addr);

    // =========================================================================
    // 【Bank Conflict 保证】bank_conflict 模式下覆写 tvgen_core 的随机 bank 分配，
    // 保证一定产生 bank 冲突。
    //
    // Mul 有 3 个端口: input(r0), other(r1), output(w0)
    // 冲突模式（随机选一种）:
    //   0: input == other     (读-读冲突, 2-slot)
    //   1: input == output    (读-写冲突, 2-slot)
    //   2: other == output    (读-写冲突, 2-slot)
    //   3: 三者全同 bank      (全冲突,   3-slot)
    // =========================================================================
    if (req.para_layout_mode == "bank_conflict" && req.para_bc_input_bank < 0) {
        // 仅当上游（tvgen_core）未预设 bank 分配时才随机生成冲突模式
        std::uniform_int_distribution<int> bc_mode_dist(0, 3);
        int bc_mode = bc_mode_dist(rng);
        int b0 = bank_dist(rng);  // 冲突共用的 bank
        int b1 = bank_dist(rng);  // 另一个不同的 bank
        while (b1 == b0) b1 = bank_dist(rng);

        switch (bc_mode) {
        case 0:  // input == other（读-读冲突）
            req.para_bc_input_bank  = b0;
            req.para_bc_other_bank  = b0;
            req.para_bc_output_bank = b1;
            break;
        case 1:  // input == output（读-写冲突）
            req.para_bc_input_bank  = b0;
            req.para_bc_other_bank  = b1;
            req.para_bc_output_bank = b0;
            break;
        case 2:  // other == output（读-写冲突）
            req.para_bc_input_bank  = b1;
            req.para_bc_other_bank  = b0;
            req.para_bc_output_bank = b0;
            break;
        default: // 三者全同 bank（全冲突）
            req.para_bc_input_bank  = b0;
            req.para_bc_other_bank  = b0;
            req.para_bc_output_bank = b0;
            break;
        }
        // alpha 对 mul 无效，放到一个独立 bank 避免干扰
        // 必须同时避开 b0 和 b1，否则 tvgen_core 会为 alpha 预留地址，
        // 导致 output_start_addr 偏移，与 compile 中的 output_addr 不一致
        int ab = bank_dist(rng);
        while (ab == b0 || ab == b1) ab = bank_dist(rng);
        req.para_bc_alpha_bank = ab;

        // 重新缩减维度：同 bank 的 tensor 共享 256 地址上限
        // Mul 有 3 个 full-size tensor: input, other, output
        uint32_t elems_per_word = (dtype_str == "fp16") ? 8u : 4u;
        std::map<int, int> bank_count;
        bank_count[req.para_bc_input_bank]++;
        bank_count[req.para_bc_other_bank]++;
        bank_count[req.para_bc_output_bank]++;
        // 找最拥挤的 bank，计算单个 tensor 最多可用多少 word
        uint32_t max_words = 256;
        for (auto& [bank, cnt] : bank_count) {
            uint32_t mw = 256u / static_cast<uint32_t>(cnt);
            if (mw < max_words) max_words = mw;
        }
        uint32_t max_total_elems = max_words * elems_per_word;
        while (req.para_dimensions.para_n * req.para_dimensions.para_c *
               req.para_dimensions.para_h * req.para_dimensions.para_w > max_total_elems) {
            if (req.para_dimensions.para_n > 1)      req.para_dimensions.para_n--;
            else if (req.para_dimensions.para_c > 1)  req.para_dimensions.para_c--;
            else if (req.para_dimensions.para_h > 1)  req.para_dimensions.para_h--;
            else break;
        }

        // 维度缩减后重新生成数据
        uint32_t new_total = req.para_dimensions.para_n * req.para_dimensions.para_c *
                             req.para_dimensions.para_h * req.para_dimensions.para_w;
        if (new_total != total) {
            req.para_inputs["input_tensor"].para_data_f32.resize(new_total);
            req.para_inputs["input_tensor"].para_shape = {
                req.para_dimensions.para_n, req.para_dimensions.para_c,
                req.para_dimensions.para_h, req.para_dimensions.para_w};
            req.para_inputs["other_tensor"].para_data_f32.resize(new_total);
            req.para_inputs["other_tensor"].para_shape =
                req.para_inputs["input_tensor"].para_shape;
        }
    }
}

bool MulOp::generate_data(const app::AppOperatorRequest& req,
                          std::vector<uint8_t>& input_bin,
                          std::vector<uint8_t>& other_bin,
                          std::vector<uint8_t>& alpha_bin) {
    input_bin.clear();
    other_bin.clear();
    alpha_bin.clear();
    const auto& inputs = req.para_inputs;

    auto write_f32 = [](std::vector<uint8_t>& out, const std::vector<float>& data) {
        for (float v : data) {
            uint32_t bits;
            memcpy(&bits, &v, sizeof(float));
            out.push_back( bits        & 0xFF);
            out.push_back((bits >>  8) & 0xFF);
            out.push_back((bits >> 16) & 0xFF);
            out.push_back((bits >> 24) & 0xFF);
        }
    };
    auto write_f16 = [](std::vector<uint8_t>& out, const std::vector<float>& data) {
        for (float v : data) {
            uint16_t bits = app::float32_to_float16(v);
            out.push_back( bits       & 0xFF);
            out.push_back((bits >> 8) & 0xFF);
        }
    };

    if (inputs.find("input_tensor") != inputs.end()) {
        const auto& t = inputs.at("input_tensor");
        if (t.para_dtype == app::AppDataType::FLOAT32) write_f32(input_bin, t.para_data_f32);
        else                                          write_f16(input_bin, t.para_data_f32);
    }
    if (inputs.find("other_tensor") != inputs.end()) {
        const auto& t = inputs.at("other_tensor");
        if (t.para_dtype == app::AppDataType::FLOAT32) write_f32(other_bin, t.para_data_f32);
        else                                          write_f16(other_bin, t.para_data_f32);
    }
    return true;
}

// ============================================================================
// 辅助打印函数
// ============================================================================

void print_mul_instructions(const MulOpInstructions& insts) {
    std::cout << "=== MulOpInstructions ===\n"
              << "  total_steps:    " << insts.para_total_steps    << "\n"
              << "  total_elements: " << insts.para_total_elements << "\n"
              << "  total_cycles:   " << insts.para_total_cycles   << "\n"
              << "  embed_loops:    " << insts.para_embed_loops     << "\n"
              << "  inner_loops:    " << insts.para_inner_loops     << "\n"
              << "  rtovr_read_ext: " << insts.para_rtovr_read_extend_loops << "\n"
              << "  bank_mode:      "
              << (insts.para_bank_mode == MulBankMode::DIFF_BANK ? "DIFF_BANK" : "SAME_BANK")
              << "\n"
              << "  ur_read_crus:   " << insts.para_ur_read_crus.size()  << "\n"
              << "  ur_write_crus:  " << insts.para_ur_write_crus.size() << "\n"
              << "  rtovr_routes:   " << insts.para_rtovr_routes.size()  << " routes\n"
              << "  fpmul_inst:     0x" << std::hex << (int)insts.para_fpmul_inst << std::dec << "\n";
}

// ============================================================================
// 算子注册
// ============================================================================

REGISTER_OP(MulOp);

}  // namespace op
}  // namespace aiacc

/**
 * @file mean_dim_op.cpp
 * @brief MeanDim 算子核心实现
 *
 * 功能：out[g] = mean(input[g*R .. g*R+R-1])
 *
 * 策略 (与 1smc/8smc 硬件测试一致):
 *   1. 数据预处理阶段 (软件侧):
 *      - 将 reduce_size 个输入 word 按组求和 → pre_sum
 *      - alpha = 1.0 / reduce_size
 *   2. 硬件流水线 (复用 add 算子流程):
 *      - bank0 = 全零 (input = 0)
 *      - bank1 = pre_sum (预求和数据, 作为 "other")
 *      - bank2 = alpha = 1/reduce_size (广播标量)
 *      - bank3 = output
 *      - 计算: out = 0 + alpha * pre_sum = mean(原始输入)
 *
 * 支持 8 SMC: 每个 SMC 独立处理完整的 mean_dim 任务。
 */
#include "mean_dim_op.h"
#include <iostream>
#include <iomanip>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <map>
#include "../../iq/iq_id_defs.h"
#include "../../app/fp16_utils.h"
#include "ur_code_extractor.h"

#include "mean_dim_op_constants.h"
#include "mean_dim_op_bank_conflict.h"
#include "mean_dim_op_ur_inst.h"
#include "mean_dim_op_rtovr_inst.h"
#include "mean_dim_op_compute_inst.h"

namespace aiacc {
namespace op {

namespace {
constexpr uint8_t  kMaxDlyField  = 7;
constexpr uint32_t kRtovrPorts   = 40;
constexpr uint32_t kRtovrBitsPerPort = 7;
constexpr uint32_t kRtovrTotalBits   = kRtovrPorts * kRtovrBitsPerPort;
constexpr uint32_t kRtovrMsbBitIndex = kRtovrTotalBits - 1;
constexpr uint32_t kUrWordBytes = 16;
constexpr uint32_t kUrBankAddrStride = 0x1000;
constexpr uint32_t kIqIdStb = 24;
constexpr uint32_t kIqIdLdb = 26;

template <typename EmitDummyFn>
uint8_t emit_dummy_for_long_delay(uint32_t& total_dly, EmitDummyFn&& emit_dummy) {
    while (total_dly > kMaxDlyField) {
        emit_dummy();
        total_dly -= 8;
    }
    return static_cast<uint8_t>(total_dly);
}

inline uint32_t align_dly_to_slot(uint32_t base_dly, uint8_t target_slot, uint8_t num_slots) {
    if (num_slots <= 1) return base_dly;
    uint32_t remainder = base_dly % num_slots;
    uint32_t offset = (static_cast<uint32_t>(target_slot) - remainder + num_slots) % num_slots;
    return base_dly + offset;
}

uint8_t extract_rtovr_port_code(const std::vector<uint32_t>& rtovr_words, uint8_t port) {
    if (rtovr_words.empty() || port >= kRtovrPorts) return 0;
    const uint32_t bit_lsb = 273u - static_cast<uint32_t>(port) * kRtovrBitsPerPort;
    const uint32_t word_idx = bit_lsb / 32u;
    const uint32_t bit_in_word = bit_lsb % 32u;
    if (word_idx >= rtovr_words.size()) return 0;
    uint32_t code = (rtovr_words[word_idx] >> bit_in_word) & 0x7Fu;
    if (bit_in_word > 25u && (word_idx + 1u) < rtovr_words.size()) {
        const uint32_t right_bits = 32u - bit_in_word;
        const uint32_t high_mask = (1u << (kRtovrBitsPerPort - right_bits)) - 1u;
        const uint32_t high_bits = rtovr_words[word_idx + 1u] & high_mask;
        code |= (high_bits << right_bits);
    }
    return static_cast<uint8_t>(code & 0x7Fu);
}

std::vector<uint8_t> extract_active_rtovr_ports(const std::vector<uint32_t>& rtovr_words) {
    std::vector<uint8_t> active_ports;
    if (rtovr_words.empty()) return active_ports;
    for (uint8_t port = 0; port < kRtovrPorts; ++port) {
        int msb = static_cast<int>(kRtovrMsbBitIndex) - static_cast<int>(kRtovrBitsPerPort) * port;
        int lsb = msb - 6;
        int word_idx = lsb / 32;
        int bit_in_word = lsb % 32;
        if (word_idx >= (int)rtovr_words.size()) break;
        bool valid = (rtovr_words[word_idx] >> bit_in_word) & 0x1;
        if (valid) active_ports.push_back(port);
    }
    return active_ports;
}

uint64_t pack_lsu_header(uint16_t loops, uint8_t dly, uint16_t inc_bytes) {
    uint64_t h = 0;
    h = (h << 1) | 1u;                         // VLD
    h = (h << 1) | 0u;                         // JUMP
    h = (h << 3) | 0u;                         // EMBED
    h = (h << 6) | 0u;                         // EMBED_END
    h = (h << 10) | (loops & 0x3FFu);          // LOOPS
    h = (h << 7) | 0u;                         // COND
    h = (h << 3) | (dly & 0x7u);               // DLY
    h = (h << 13) | (inc_bytes & 0x1FFFu);     // INC
    h = (h << 6) | 0u;                         // INC_EMBED
    return h;
}

void append_big_endian(std::vector<uint8_t>& out, unsigned __int128 value, int num_bytes) {
    for (int i = num_bytes - 1; i >= 0; --i) {
        out.push_back(static_cast<uint8_t>((value >> (i * 8)) & 0xFF));
    }
}

uint16_t make_ur_addr(uint8_t bank, uint16_t byte_addr) {
    return static_cast<uint16_t>((static_cast<uint16_t>(bank & 0x7u) * kUrBankAddrStride) +
                                 (byte_addr & 0x0FFFu));
}

std::vector<uint8_t> make_stb_instruction(uint32_t words, uint8_t bank, uint16_t byte_addr) {
    const uint16_t loops = static_cast<uint16_t>((words > 0) ? words - 1 : 0);
    const uint64_t header = pack_lsu_header(loops, 0, kUrWordBytes);

    uint64_t code = 0;
    code = (code << 2) | 0u;                         // tid
    code = (code << 5) | 0x7u;                       // smc_id_en
    code = (code << 4) | 0u;                         // inst_id
    code = (code << 6) | 0u;                         // line_stride
    code = (code << 9) | (kUrWordBytes - 1);         // line_byte_cnt
    code = (code << 8) | 1u;                         // one UR line per issue
    code = (code << 15) | make_ur_addr(bank, byte_addr);
    code = (code << 1) | 1u;                         // vld

    unsigned __int128 inst = (static_cast<unsigned __int128>(header) << 50) | code;
    std::vector<uint8_t> bytes;
    append_big_endian(bytes, inst, 13);
    return bytes;
}

std::vector<uint8_t> make_ldb_instruction(uint32_t words, uint8_t bank, uint16_t byte_addr) {
    const uint16_t loops = static_cast<uint16_t>((words > 0) ? words - 1 : 0);
    const uint64_t header = pack_lsu_header(loops, 0, kUrWordBytes);

    uint64_t code = 0;
    code = (code << 5) | 0x7u;                       // smc_id_en
    code = (code << 4) | 0u;                         // inst_id
    code = (code << 1) | 0u;                         // post_fill
    code = (code << 1) | 0u;                         // pre_fill
    code = (code << 6) | 0u;                         // const
    code = (code << 6) | 0u;                         // line_stride
    code = (code << 9) | (kUrWordBytes - 1);         // line_byte_cnt
    code = (code << 8) | 1u;                         // one UR line per issue
    code = (code << 15) | make_ur_addr(bank, byte_addr);
    code = (code << 1) | 1u;                         // vld

    unsigned __int128 inst = (static_cast<unsigned __int128>(header) << 56) | code;
    std::vector<uint8_t> bytes;
    append_big_endian(bytes, inst, 14);
    return bytes;
}
} // anonymous namespace

// ============================================================================
// 指令生成实现 (复用 add 算子数据流)
// ============================================================================

static void gen_ur_insts_impl(const MeanDimOpParams& params, MeanDimOpInstructions& result) {
    // 复用 add 的 3 读端口 + 1 写端口模式:
    // port 0: input (全零, bank0)
    // port 1: other (pre_sum, bank1)
    // port 2: alpha (1/reduce_size, bank2, 广播)
    // write port 0: output (bank3)
    iq::UrCru ur_read_cru;
    ur_read_cru.para_vld = true;

    // 读端口 0: input (全零 bank0)
    ur_read_cru.para_raddr[0].bank = 0;
    ur_read_cru.para_raddr[0].addr_word = 0;
    ur_read_cru.para_re[0] = true;

    // 读端口 1: other (pre_sum bank1)
    ur_read_cru.para_raddr[1].bank = 1;
    ur_read_cru.para_raddr[1].addr_word = 0;
    ur_read_cru.para_re[1] = true;

    // 读端口 2: alpha (广播 bank2)
    ur_read_cru.para_raddr[2].bank = 2;
    ur_read_cru.para_raddr[2].addr_word = 0;
    ur_read_cru.para_re[2] = true;

    ur_read_cru.para_re[3] = false;
    ur_read_cru.para_we[0] = false;
    ur_read_cru.para_we[1] = false;
    ur_read_cru.para_we[2] = false;
    ur_read_cru.para_we[3] = false;
    result.para_ur_read_crus.push_back(ur_read_cru);

    // 写端口
    iq::UrCru ur_write_cru;
    ur_write_cru.para_vld = true;
    ur_write_cru.para_re[0] = false;
    ur_write_cru.para_re[1] = false;
    ur_write_cru.para_re[2] = false;
    ur_write_cru.para_re[3] = false;
    ur_write_cru.para_waddr[0].bank = 3;
    ur_write_cru.para_waddr[0].addr_word = 0;
    ur_write_cru.para_we[0] = true;
    ur_write_cru.para_wbe[0] = 0xFFFF;
    ur_write_cru.para_we[1] = false;
    ur_write_cru.para_we[2] = false;
    ur_write_cru.para_we[3] = false;
    result.para_ur_write_crus.push_back(ur_write_cru);
}

static void gen_float_compute_impl(const MeanDimOpParams& params, MeanDimOpInstructions& result) {
    // Stage1: alpha(UR_RDATA_2) → FPMUL_S0, other(UR_RDATA_1) → FPMUL_S1
    {
        iq::RtoVrCru rtovr_cru;
        rtovr_cru.para_vld = true;
        for (int i = 0; i < 40; ++i) {
            rtovr_cru.para_out[i].para_valid = false;
            rtovr_cru.para_out[i].para_select = 0;
        }
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPMUL_S0].para_valid = true;
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPMUL_S0].para_select = 32; // UR_RDATA_2 (alpha)
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPMUL_S1].para_valid = true;
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPMUL_S1].para_select = 31; // UR_RDATA_1 (other/pre_sum)
        uint32_t rtovr_words[10];
        iq::RtoVrIq::pack_cru_rtovr_words(rtovr_cru, rtovr_words);
        result.para_rtovr_stage1.assign(rtovr_words, rtovr_words + 9);
    }

    // Stage2: input(UR_RDATA_0) → FPADD_S0, FPMUL_D → FPADD_S1
    {
        iq::RtoVrCru rtovr_cru;
        rtovr_cru.para_vld = true;
        for (int i = 0; i < 40; ++i) {
            rtovr_cru.para_out[i].para_valid = false;
            rtovr_cru.para_out[i].para_select = 0;
        }
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPADD_S0].para_valid = true;
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPADD_S0].para_select = 30; // UR_RDATA_0 (input=0)
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPADD_S1].para_valid = true;
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_FPADD_S1].para_select = MD_RTOVR_IN_DR_FPMUL_D;
        uint32_t rtovr_words[10];
        iq::RtoVrIq::pack_cru_rtovr_words(rtovr_cru, rtovr_words);
        result.para_rtovr_stage2.assign(rtovr_words, rtovr_words + 9);
    }

    // Stage3: FPADD_D → UVR_WDATA_0
    {
        iq::RtoVrCru rtovr_cru;
        rtovr_cru.para_vld = true;
        for (int i = 0; i < 40; ++i) {
            rtovr_cru.para_out[i].para_valid = false;
            rtovr_cru.para_out[i].para_select = 0;
        }
        rtovr_cru.para_out[MD_RTOVR_OUT_UVR_WDATA_0].para_valid = true;
        rtovr_cru.para_out[MD_RTOVR_OUT_UVR_WDATA_0].para_select = MD_RTOVR_IN_DR_FPADD_D;
        uint32_t rtovr_words[10];
        iq::RtoVrIq::pack_cru_rtovr_words(rtovr_cru, rtovr_words);
        result.para_rtovr_stage3.assign(rtovr_words, rtovr_words + 9);
    }

    // Optional cascade route: FPADD_D → DVR_SHIFTDN_S.
    // This exposes the local partial mean to the inter-SMC shift-down chain.
    if (params.para_enable_cascade) {
        iq::RtoVrCru rtovr_cru;
        rtovr_cru.para_vld = true;
        for (int i = 0; i < 40; ++i) {
            rtovr_cru.para_out[i].para_valid = false;
            rtovr_cru.para_out[i].para_select = 0;
        }
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_SHIFTDN_S].para_valid = true;
        rtovr_cru.para_out[MD_RTOVR_OUT_DVR_SHIFTDN_S].para_select = MD_RTOVR_IN_DR_FPADD_D;
        uint32_t rtovr_words[10];
        iq::RtoVrIq::pack_cru_rtovr_words(rtovr_cru, rtovr_words);
        result.para_rtovr_stage_shift.assign(rtovr_words, rtovr_words + 9);
    }

    // FPMUL
    {
        iq::FpMulCru fpmul_cru;
        fpmul_cru.para_inst_valid = true;
        bool is_32b = (params.para_dtype == MeanDimDataType::FP32);
        fpmul_cru.para_src_precision_is_32b = is_32b;
        fpmul_cru.para_dst_precision_is_32b = is_32b;
        result.para_fpmul_inst = iq::FpMulIq::pack_cru_fpmul(fpmul_cru);
    }
    // FPADD (pass-through: update_st=false, compute out = input + mul_result)
    {
        iq::FpAddCru fpadd_cru;
        fpadd_cru.para_inst_valid = true;
        fpadd_cru.para_mode_is_32b = (params.para_dtype == MeanDimDataType::FP32);
        fpadd_cru.para_update_st = false;
        result.para_fpadd_inst = iq::FpAddIq::pack_cru_fpadd(fpadd_cru);
    }

    // Simulator shiftdn control keeps valid at bit13; RTL also sees bit0 as valid.
    const uint16_t smc_id_en = static_cast<uint16_t>((params.para_smc_count > 0)
                                                        ? (params.para_smc_count - 1)
                                                        : params.para_smc_id);
    result.para_shiftdn_inst = static_cast<uint16_t>((1u << 13) |
                                                     ((smc_id_en & 0x1Fu) << 2) |
                                                     0x1u);
}

MeanDimOpInstructions MeanDimOp::compile(const MeanDimOpParams& para_params) {
    MeanDimOpInstructions result;
    result.para_dtype = para_params.para_dtype;
    result.para_reduce_size = para_params.para_reduce_size;
    result.para_enable_lsu = para_params.para_enable_lsu;
    result.para_enable_cascade = para_params.para_enable_cascade;
    result.para_smc_id = para_params.para_smc_id;
    result.para_smc_count = para_params.para_smc_count;
    result.para_lsu_source_bank = 1;
    result.para_lsu_stage_bank = para_params.para_lsu_stage_bank;
    result.para_lsu_stage_addr_bytes = para_params.para_lsu_stage_addr_bytes;

    // 输出 word 数 = 输入 word 数 / reduce_size (预处理后)
    const uint32_t total_elems = para_params.para_n * para_params.para_c *
                                 para_params.para_h * para_params.para_w;
    const uint32_t elems_per_word = para_params.get_elems_per_word();
    const uint32_t total_input_words = (total_elems + elems_per_word - 1) / elems_per_word;
    const uint32_t output_words = total_input_words / para_params.para_reduce_size;

    // 硬件只处理 output_words 步（预求和后的数据量）
    result.para_total_steps = output_words;
    result.para_total_elements = output_words * elems_per_word;
    result.para_output_words = output_words;
    result.para_num_slots = 1;

    // 循环参数
    const uint32_t w_steps = para_params.para_w / elems_per_word / para_params.para_reduce_size;
    const uint32_t outer_loops = para_params.para_n * para_params.para_c * para_params.para_h;
    result.para_embed_loops = static_cast<uint16_t>(outer_loops);
    result.para_inner_loops = static_cast<uint16_t>(w_steps > 0 ? w_steps : 1);

    gen_ur_insts_impl(para_params, result);
    gen_float_compute_impl(para_params, result);

    return result;
}

// ============================================================================
// IQ 文件序列化 (复用 add 算子的序列化逻辑)
// ============================================================================

std::vector<IqInstructionFile> MeanDimOpInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;

    constexpr uint32_t BITS_EMBED = 3, BITS_EMBED_END = 6, BITS_LOOPS = 10;
    constexpr uint32_t BITS_COND = 7, BITS_DLY = 3, BITS_INC = 4, BITS_INC_EMBED = 6;
    constexpr uint32_t MASK_EMBED = (1u << BITS_EMBED) - 1;
    constexpr uint32_t MASK_EMBED_END = (1u << BITS_EMBED_END) - 1;
    constexpr uint32_t MASK_LOOPS = (1u << BITS_LOOPS) - 1;
    constexpr uint32_t MASK_COND = (1u << BITS_COND) - 1;
    constexpr uint32_t MASK_DLY = (1u << BITS_DLY) - 1;
    constexpr uint32_t MASK_INC = (1u << BITS_INC) - 1;
    constexpr uint32_t MASK_INC_EMBED = (1u << BITS_INC_EMBED) - 1;

    auto serialize_header_bits = [](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                    uint8_t cond, uint8_t dly, uint8_t inc,
                                    uint8_t embed_end_bits, uint8_t inc_embed_bits) -> uint64_t {
        uint64_t bits = 0;
        uint32_t pos = 0;
        uint8_t embed_end = (embed == 0) ? (embed_end_bits & MASK_EMBED_END) : 0u;
        uint8_t inc_embed = (embed == 0) ? (inc_embed_bits & MASK_INC_EMBED) : 0u;
        bits |= (uint64_t)(inc_embed & MASK_INC_EMBED) << pos; pos += BITS_INC_EMBED;
        bits |= (uint64_t)(inc & MASK_INC) << pos;             pos += BITS_INC;
        bits |= (uint64_t)(dly & MASK_DLY) << pos;             pos += BITS_DLY;
        bits |= (uint64_t)(cond & MASK_COND) << pos;           pos += BITS_COND;
        bits |= (uint64_t)(loops & MASK_LOOPS) << pos;         pos += BITS_LOOPS;
        bits |= (uint64_t)(embed_end & MASK_EMBED_END) << pos; pos += BITS_EMBED_END;
        bits |= (uint64_t)(embed & MASK_EMBED) << pos;         pos += BITS_EMBED;
        bits |= (uint64_t)(jump & 1u) << pos;                  pos += 1;
        bits |= (uint64_t)(vld & 1u) << pos;
        return bits;
    };

    auto serialize_header = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                               uint8_t cond, uint8_t dly, uint8_t inc,
                               uint8_t embed_end_bits, uint8_t inc_embed_bits) -> std::vector<uint8_t> {
        uint64_t bits = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
        std::vector<uint8_t> bytes;
        for (int i = 5; i >= 0; --i)
            bytes.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFF));
        return bytes;
    };

    auto serialize_code = [](uint64_t code, uint16_t code_bits) -> std::vector<uint8_t> {
        std::vector<uint8_t> bytes;
        uint16_t num_bytes = (code_bits + 7) / 8;
        for (int i = num_bytes - 1; i >= 0; --i)
            bytes.push_back((code >> (i * 8)) & 0xFF);
        return bytes;
    };

    auto make_instruction = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, int8_t inc,
                                uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                const std::vector<uint8_t>& code_bytes,
                                int code_bits = -1) -> std::vector<uint8_t> {
        if (code_bits > 0 && code_bits <= 23) {
            uint64_t h = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
            uint64_t c = 0;
            for (uint8_t b : code_bytes) c = (c << 8) | b;
            if (code_bits < 64) c &= ((1ULL << code_bits) - 1);
            uint64_t total = (h << code_bits) | c;
            int total_width = 41 + code_bits;
            int num_bytes = (total_width + 7) / 8;
            std::vector<uint8_t> ret;
            for (int i = num_bytes - 1; i >= 0; --i)
                ret.push_back(static_cast<uint8_t>((total >> (i * 8)) & 0xFF));
            return ret;
        } else {
            auto header = serialize_header(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
            header.insert(header.end(), code_bytes.begin(), code_bytes.end());
            return header;
        }
    };

    // 使用平坦循环 (与 add 算子非 EMBED 模式一致)
    const uint16_t loops_flat = (para_total_steps >= 1) ? (para_total_steps - 1) : 0;
    const uint8_t inc_flat = 1;

    // UR 读端口 0: input (全零, bank0)
    {
        IqInstructionFile file;
        file.para_iq_id = 14;
        file.para_iq_name = "ur_rdata_0";
        file.para_width_bits = 41 + 12;

        uint32_t code = mean_dim_detail::extract_ur_read_port_code(para_ur_read_crus[0], 0);
        auto code_bytes = serialize_code(code, 12);
        uint8_t dly = 4;

        auto inst = make_instruction(1, 0, 0u, loops_flat, 0, dly, inc_flat, 0u, 0u, code_bytes, 12);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

        auto end_code = serialize_code(0, 12);
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 12);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // UR 读端口 1: other (pre_sum, bank1)
    {
        IqInstructionFile file;
        file.para_iq_id = 15;
        file.para_iq_name = "ur_rdata_1";
        file.para_width_bits = 41 + 12;

        uint32_t code = mean_dim_detail::extract_ur_read_port_code(para_ur_read_crus[0], 1);
        auto code_bytes = serialize_code(code, 12);
        uint8_t dly = 0;

        auto inst = make_instruction(1, 0, 0u, loops_flat, 0, dly, inc_flat, 0u, 0u, code_bytes, 12);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

        auto end_code = serialize_code(0, 12);
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 12);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // UR 读端口 2: alpha (广播, bank2, INC=0)
    {
        IqInstructionFile file;
        file.para_iq_id = 16;
        file.para_iq_name = "ur_rdata_2";
        file.para_width_bits = 41 + 12;

        uint32_t code = mean_dim_detail::extract_ur_read_port_code(para_ur_read_crus[0], 2);
        auto code_bytes = serialize_code(code, 12);
        uint8_t dly = 0;

        auto inst = make_instruction(1, 0, 0u, loops_flat, 0, dly, 0, 0u, 0u, code_bytes, 12);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

        auto end_code = serialize_code(0, 12);
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, end_code, 12);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // RtoVR Stage1: alpha,pre_sum → FPMUL
    if (!para_rtovr_stage1.empty()) {
        auto active_ports = extract_active_rtovr_ports(para_rtovr_stage1);
        for (uint8_t port : active_ports) {
            IqInstructionFile file;
            file.para_iq_id = 24;
            file.para_iq_name = "rtovr-" + std::to_string(port);
            file.para_width_bits = 41 + 7;
            const uint8_t port_code = extract_rtovr_port_code(para_rtovr_stage1, port);
            auto code_bytes = serialize_code(port_code, 7);

            auto inst = make_instruction(1, 0, 0u, loops_flat, 0, 0, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

            auto zero_code = serialize_code(0, 7);
            auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 7);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
            files.push_back(file);
        }
    }

    // FPMUL
    {
        IqInstructionFile file;
        file.para_iq_id = 5;
        file.para_iq_name = "fpmul";
        file.para_width_bits = 41 + 3;
        auto code_bytes = serialize_code(para_fpmul_inst, 3);
        const uint8_t fpmul_dly = 1;

        auto inst = make_instruction(1, 0, 0u, loops_flat, 0, fpmul_dly, 0, 0u, 0u, code_bytes, 3);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

        auto zero_code = serialize_code(0, 3);
        auto end_inst = make_instruction(1, 1, 0, 0, 0, fpmul_dly, 0, 0u, 0u, zero_code, 3);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // RtoVR Stage2: input,FPMUL_D → FPADD
    if (!para_rtovr_stage2.empty()) {
        auto active_ports = extract_active_rtovr_ports(para_rtovr_stage2);
        for (uint8_t port : active_ports) {
            IqInstructionFile file;
            file.para_iq_id = 25;
            file.para_iq_name = "rtovr-" + std::to_string(port);
            file.para_width_bits = 41 + 7;
            const uint8_t port_code = extract_rtovr_port_code(para_rtovr_stage2, port);
            auto code_bytes = serialize_code(port_code, 7);
            const uint8_t rtovr2_dly = 4;

            auto inst = make_instruction(1, 0, 0u, loops_flat, 0, rtovr2_dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

            auto zero_code = serialize_code(0, 7);
            auto end_inst = make_instruction(1, 1, 0, 0, 0, rtovr2_dly, 0, 0u, 0u, zero_code, 7);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
            files.push_back(file);
        }
    }

    // FPADD (pass-through)
    {
        IqInstructionFile file;
        file.para_iq_id = 6;
        file.para_iq_name = "fpadd";
        file.para_width_bits = 41 + 5;
        auto code_bytes = serialize_code(para_fpadd_inst, 5);
        const uint8_t fpadd_dly = 5;

        auto inst = make_instruction(1, 0, 0u, loops_flat, 0, fpadd_dly, 0, 0u, 0u, code_bytes, 5);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

        auto zero_code = serialize_code(0, 5);
        auto end_inst = make_instruction(1, 1, 0, 0, 0, fpadd_dly, 0, 0u, 0u, zero_code, 5);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // RtoVR Stage3: FPADD_D → UVR_WDATA_0
    if (!para_rtovr_stage3.empty()) {
        auto active_ports = extract_active_rtovr_ports(para_rtovr_stage3);
        for (uint8_t port : active_ports) {
            IqInstructionFile file;
            file.para_iq_id = 26;
            file.para_iq_name = "rtovr-" + std::to_string(port);
            file.para_width_bits = 41 + 7;
            const uint8_t port_code = extract_rtovr_port_code(para_rtovr_stage3, port);
            auto code_bytes = serialize_code(port_code, 7);

            uint32_t rtovr3_total_dly = 8;
            while (rtovr3_total_dly > 7) {
                auto zero_code_tmp = serialize_code(0, 7);
                auto dummy = make_instruction(1, 0, 0, 0, 0, 7, 0, 0, 0, zero_code_tmp, 7);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
                rtovr3_total_dly -= 8;
            }
            const uint8_t rtovr3_dly = static_cast<uint8_t>(rtovr3_total_dly);

            auto inst = make_instruction(1, 0, 0u, loops_flat, 0, rtovr3_dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

            auto end_code = serialize_code(0, 7);
            auto end_inst = make_instruction(1, 1, 0, 0, 0, rtovr3_dly, 0, 0u, 0u, end_code, 7);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
            files.push_back(file);
        }
    }

    // UR 写端口 0: output (bank3)
    {
        IqInstructionFile file;
        file.para_iq_id = 18;
        file.para_iq_name = "ur_wdata_0";
        file.para_width_bits = 41 + 28;

        auto serialize_ur_wdata_inst = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                           uint8_t cond, uint8_t dly, uint8_t inc,
                                           uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                           uint32_t code_28) -> std::vector<uint8_t> {
            uint64_t header = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc, embed_end_bits, inc_embed_bits);
            unsigned __int128 inst_69 = (static_cast<unsigned __int128>(header) << 28) |
                                        static_cast<unsigned __int128>(code_28 & 0x0FFFFFFFu);
            std::vector<uint8_t> bytes;
            for (int i = 8; i >= 0; --i)
                bytes.push_back(static_cast<uint8_t>((inst_69 >> (i * 8)) & 0xFF));
            return bytes;
        };

        uint32_t code = mean_dim_detail::extract_ur_write_port_code(para_ur_write_crus[0], 0);

        uint32_t total_dly = 9;
        const uint8_t dly = emit_dummy_for_long_delay(total_dly, [&]() {
            auto dummy = serialize_ur_wdata_inst(1, 0, 0, 0, 0, kMaxDlyField, 0, 0, 0, 0);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
        });

        auto inst = serialize_ur_wdata_inst(1, 0, 0u, loops_flat, 0, dly, inc_flat, 0u, 0u, code);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

        uint32_t end_total_dly = total_dly + 2;
        const uint8_t end_dly = emit_dummy_for_long_delay(end_total_dly, [&]() {
            auto dummy = serialize_ur_wdata_inst(1, 0, 0, 0, 0, kMaxDlyField, 0, 0, 0, 0);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
        });
        auto end_inst = serialize_ur_wdata_inst(1, 1, 0, 0, 0, end_dly, 0, 0u, 0u, 0);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // LSU side-channel: copy pre_sum (bank1) into a staging bank. This keeps the
    // existing compute path intact while exercising the Load/Store path for each
    // partial word used by MeanDim.
    if (para_enable_lsu && para_total_steps > 0) {
        {
            IqInstructionFile file;
            file.para_iq_id = kIqIdStb;
            file.para_iq_name = "stb";
            file.para_width_bits = 100;
            auto inst = make_stb_instruction(para_total_steps,
                                             para_lsu_source_bank,
                                             para_lsu_source_addr_bytes);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            files.push_back(file);
        }
        {
            IqInstructionFile file;
            file.para_iq_id = kIqIdLdb;
            file.para_iq_name = "ldb";
            file.para_width_bits = 106;
            auto inst = make_ldb_instruction(para_total_steps,
                                             para_lsu_stage_bank,
                                             para_lsu_stage_addr_bytes);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            files.push_back(file);
        }
    }

    // Cascade side-channel: route FPADD_D into SHIFTDN so an 8-SMC RTL case can
    // observe and chain each SMC's partial result.
    if (para_enable_cascade && !para_rtovr_stage_shift.empty()) {
        auto active_ports = extract_active_rtovr_ports(para_rtovr_stage_shift);
        for (uint8_t port : active_ports) {
            IqInstructionFile file;
            file.para_iq_id = 27;
            file.para_iq_name = "rtovr-" + std::to_string(port);
            file.para_width_bits = 41 + 7;
            const uint8_t port_code = extract_rtovr_port_code(para_rtovr_stage_shift, port);
            auto code_bytes = serialize_code(port_code, 7);

            uint32_t route_total_dly = 8;
            while (route_total_dly > 7) {
                auto zero_code_tmp = serialize_code(0, 7);
                auto dummy = make_instruction(1, 0, 0, 0, 0, 7, 0, 0, 0, zero_code_tmp, 7);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
                route_total_dly -= 8;
            }
            const uint8_t route_dly = static_cast<uint8_t>(route_total_dly);

            auto inst = make_instruction(1, 0, 0u, loops_flat, 0, route_dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

            auto zero_code = serialize_code(0, 7);
            auto end_inst = make_instruction(1, 1, 0, 0, 0, route_dly, 0, 0u, 0u, zero_code, 7);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
            files.push_back(file);
        }

        {
            IqInstructionFile file;
            file.para_iq_id = 13;
            file.para_iq_name = "shiftdn";
            file.para_width_bits = 41 + 14;
            auto code_bytes = serialize_code(para_shiftdn_inst, 14);
            const uint8_t shift_dly = 2;

            auto inst = make_instruction(1, 0, 0u, loops_flat, 0, shift_dly, 0, 0u, 0u, code_bytes, 14);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());

            auto zero_code = serialize_code(0, 14);
            auto end_inst = make_instruction(1, 1, 0, 0, 0, shift_dly, 0, 0u, 0u, zero_code, 14);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
            files.push_back(file);
        }
    }

    return files;
}

// ============================================================================
// OpBase 接口
// ============================================================================

std::string MeanDimOp::get_name() const {
    return "MeanDim";
}

OpInstructionsBase* MeanDimOp::compile(const app::AppOperatorRequest& req) {
    MeanDimOpParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;

    auto it = req.para_parameters.find("reduce_size");
    if (it != req.para_parameters.end() && !it->second.para_data_i32.empty()) {
        params.para_reduce_size = static_cast<uint32_t>(it->second.para_data_i32[0]);
    } else {
        params.para_reduce_size = 4;
    }

    if (!req.para_inputs.empty()) {
        const auto& first_input = req.para_inputs.begin()->second;
        switch (first_input.para_dtype) {
            case app::AppDataType::FLOAT32: params.para_dtype = MeanDimDataType::FP32; break;
            case app::AppDataType::FLOAT16: params.para_dtype = MeanDimDataType::FP16; break;
            default: params.para_dtype = MeanDimDataType::FP32; break;
        }
    }

    auto get_i32_param = [&](const std::string& key, int def) -> int {
        auto pit = req.para_parameters.find(key);
        if (pit != req.para_parameters.end() && !pit->second.para_data_i32.empty()) {
            return pit->second.para_data_i32[0];
        }
        return def;
    };
    params.para_enable_lsu = get_i32_param("enable_lsu", 0) != 0;
    params.para_enable_cascade = get_i32_param("enable_cascade", 0) != 0;
    params.para_smc_id = static_cast<uint8_t>(std::max(0, get_i32_param("smc_id", 0)) & 0x1F);
    params.para_smc_count = static_cast<uint8_t>(std::max(1, get_i32_param("smc_count", 8)) & 0x1F);
    params.para_lsu_stage_bank = static_cast<uint8_t>(std::max(0, get_i32_param("lsu_stage_bank", 4)) & 0x7);

    MeanDimOpInstructions* insts = new MeanDimOpInstructions();
    *insts = compile(params);
    return insts;
}

bool MeanDimOp::calculate_golden(const app::AppOperatorRequest& req,
                                 std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();

    const auto& inputs = req.para_inputs;
    app::AppDataType dtype = app::AppDataType::FLOAT32;

    // 获取 "other_tensor" (pre_sum 数据)
    std::vector<float> other_f32;
    auto other_it = inputs.find("other_tensor");
    if (other_it != inputs.end()) {
        dtype = other_it->second.para_dtype;
        other_f32 = other_it->second.para_data_f32;
    }

    // alpha
    std::vector<float> alpha_f32;
    auto alpha_it = req.para_parameters.find("alpha");
    if (alpha_it != req.para_parameters.end()) {
        alpha_f32 = alpha_it->second.para_data_f32;
    }

    // out = 0 + alpha * pre_sum (与 add 的 golden 逻辑完全相同)
    const uint32_t w = req.para_dimensions.para_w;
    size_t n = other_f32.size();

    for (size_t i = 0; i < n; ++i) {
        float a = (!alpha_f32.empty() && w > 0) ? alpha_f32[i % w] : 1.0f;
        float out;

        if (dtype == app::AppDataType::FLOAT16) {
            double a_fp16 = static_cast<double>(app::float16_to_float32(app::float32_to_float16(a)));
            double other_fp16 = static_cast<double>(app::float16_to_float32(app::float32_to_float16(other_f32[i])));
            double mul_d = a_fp16 * other_fp16;
            double mul_fp16 = static_cast<double>(app::float16_to_float32(app::float32_to_float16(static_cast<float>(mul_d))));
            out = static_cast<float>(app::float16_to_float32(app::float32_to_float16(static_cast<float>(mul_fp16))));
        } else {
            out = a * other_f32[i];
        }

        if (dtype == app::AppDataType::FLOAT32) {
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

void MeanDimOp::fill_random_request(app::AppOperatorRequest& req,
                                    std::mt19937& rng,
                                    std::uniform_real_distribution<float>& data_dist,
                                    const std::string& dtype_str) {
    req.para_operator = "MeanDim";

    app::AppDataType target_type = app::AppDataType::FLOAT32;
    if (dtype_str == "fp16") target_type = app::AppDataType::FLOAT16;

    uint32_t elems_per_word = (target_type == app::AppDataType::FLOAT16) ? 8 : 4;

    uint32_t total_elems = req.para_dimensions.para_n * req.para_dimensions.para_c *
                           req.para_dimensions.para_h * req.para_dimensions.para_w;
    uint32_t total_words = total_elems / elems_per_word;
    if (total_words < 4) {
        req.para_dimensions.para_w = 4 * elems_per_word;
        total_elems = req.para_dimensions.para_n * req.para_dimensions.para_c *
                      req.para_dimensions.para_h * req.para_dimensions.para_w;
        total_words = total_elems / elems_per_word;
    }

    // Find valid divisors of total_words in [2,8], then pick one randomly
    std::vector<uint32_t> valid_rs;
    for (uint32_t rs = 2; rs <= 8; ++rs) {
        if (total_words % rs == 0 && total_words / rs >= 1)
            valid_rs.push_back(rs);
    }
    if (valid_rs.empty()) {
        // Fallback: force total_words to be even by incrementing W
        while (total_words % 2 != 0) {
            req.para_dimensions.para_w += elems_per_word;
            total_elems = req.para_dimensions.para_n * req.para_dimensions.para_c *
                          req.para_dimensions.para_h * req.para_dimensions.para_w;
            total_words = total_elems / elems_per_word;
        }
        valid_rs.push_back(2);
    }
    std::uniform_int_distribution<size_t> idx_dist(0, valid_rs.size() - 1);
    uint32_t reduce_size = valid_rs[idx_dist(rng)];

    uint32_t output_words = total_words / reduce_size;
    uint32_t output_elems = output_words * elems_per_word;

    // 生成原始输入数据
    std::vector<float> raw_input(total_elems);
    for (uint32_t i = 0; i < total_elems; ++i) {
        raw_input[i] = data_dist(rng);
    }

    // 预求和: 每 reduce_size 个 word (每个 word 有 elems_per_word 个元素)
    std::vector<float> pre_sum(output_elems, 0.0f);
    for (uint32_t ow = 0; ow < output_words; ++ow) {
        for (uint32_t r = 0; r < reduce_size; ++r) {
            uint32_t iw = ow * reduce_size + r;
            for (uint32_t e = 0; e < elems_per_word; ++e) {
                pre_sum[ow * elems_per_word + e] += raw_input[iw * elems_per_word + e];
            }
        }
    }

    // 将维度重设为匹配输出大小 (硬件只处理 output_words 步)
    // 展平为 N=1,C=1,H=output_words,W=elems_per_word
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = output_words;
    req.para_dimensions.para_w = elems_per_word;

    // input_tensor: 全零 (bank0)
    app::AppTensorDesc input_desc;
    input_desc.para_name = "input_tensor";
    input_desc.para_dtype = target_type;
    input_desc.para_shape = {req.para_dimensions.para_n, req.para_dimensions.para_c,
                             req.para_dimensions.para_h, req.para_dimensions.para_w};
    for (uint32_t i = 0; i < output_elems; ++i) {
        input_desc.para_data_f32.push_back(0.0f);
    }
    req.para_inputs["input_tensor"] = input_desc;

    // other_tensor: pre_sum 数据 (bank1)
    app::AppTensorDesc other_desc;
    other_desc.para_name = "other_tensor";
    other_desc.para_dtype = target_type;
    other_desc.para_shape = input_desc.para_shape;
    other_desc.para_data_f32 = pre_sum;
    req.para_inputs["other_tensor"] = other_desc;

    // alpha: 1/reduce_size (广播, 长度=W)
    float alpha_val = 1.0f / static_cast<float>(reduce_size);
    app::AppTensorDesc alpha_desc;
    alpha_desc.para_name = "alpha";
    alpha_desc.para_dtype = target_type;
    alpha_desc.para_shape = {req.para_dimensions.para_w};
    for (uint32_t i = 0; i < req.para_dimensions.para_w; ++i) {
        alpha_desc.para_data_f32.push_back(alpha_val);
    }
    req.para_parameters["alpha"] = alpha_desc;

    // reduce_size = 1 for hardware (pre-summing already done in software)
    app::AppTensorDesc rs_desc;
    rs_desc.para_name = "reduce_size";
    rs_desc.para_dtype = app::AppDataType::INT32;
    rs_desc.para_shape = {1};
    rs_desc.para_data_i32.push_back(1);
    req.para_parameters["reduce_size"] = rs_desc;
}

bool MeanDimOp::generate_data(const app::AppOperatorRequest& req,
                              std::vector<uint8_t>& input_bin,
                              std::vector<uint8_t>& other_bin,
                              std::vector<uint8_t>& alpha_bin) {
    input_bin.clear();
    other_bin.clear();
    alpha_bin.clear();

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

    if (req.para_inputs.find("input_tensor") != req.para_inputs.end())
        write_tensor_data(input_bin, req.para_inputs.at("input_tensor"));
    if (req.para_inputs.find("other_tensor") != req.para_inputs.end())
        write_tensor_data(other_bin, req.para_inputs.at("other_tensor"));

    const auto& params = req.para_parameters;
    if (params.find("alpha") != params.end())
        write_tensor_data(alpha_bin, params.at("alpha"));

    return true;
}

std::vector<uint8_t> MeanDimOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto iq_files = get_iq_files();
    for (const auto& file : iq_files)
        result.insert(result.end(), file.para_data.begin(), file.para_data.end());
    return result;
}

REGISTER_OP(MeanDimOp);

} // namespace op
} // namespace aiacc

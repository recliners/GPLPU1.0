#include "pow_op.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

#include "../../iq/iq_id_defs.h"
#include "pow_op_bank_conflict.h"
#include "pow_op_compute_inst.h"
#include "pow_op_constants.h"
#include "pow_op_rtovr_inst.h"
#include "pow_op_ur_inst.h"
#include "../mul/ur_code_extractor.h"

namespace aiacc {
namespace op {

namespace {

constexpr uint8_t kMaxDlyField = 7;

template <typename EmitDummyFn>
uint8_t emit_dummy_for_long_delay(uint32_t& total_dly, EmitDummyFn&& emit_dummy) {
    while (total_dly > kMaxDlyField) {
        emit_dummy();
        total_dly -= 8;
    }
    return static_cast<uint8_t>(total_dly);
}

// 计算级（VIN/FPMUL/VOUT 及其 RtoVR hop）启动窗口的统一偏移，单位拍。
// UR 读与 UR 写窗口不受影响，故它只决定"第一个输入有没有被计算级接住"：
// 偏大 1 拍 -> x0 被丢，数据流变成 [空, r1, r2, ...]，bank2[0] 读到 0 而其余对齐。
int compute_dly_offset() {
    if (const char* e = std::getenv("POW_COMPUTE_DLY_OFF")) {
        const int v = std::atoi(e);
        if (v >= -4 && v <= 4) {
            return v;
        }
    }
    return -1;
}

uint32_t apply_compute_off(uint32_t base) {
    const int v = static_cast<int>(base) + compute_dly_offset();
    return (v < 0) ? 0u : static_cast<uint32_t>(v);
}

// 计算级窗口长度固定，提前开窗等于提前关窗，尾部结果会掉出窗口。
// 故窗口往前移 n 拍时必须同时延长 n 拍，否则最后 n 个 word 失效。
uint16_t compute_off_tail_pad() {
    const int off = compute_dly_offset();
    return (off < 0) ? static_cast<uint16_t>(-off) : 0u;
}

// UR-W0 写窗口起点由前置 we=0 填充指令的 loops 决定（实测 dly 字段不移动
// 该窗口）。每次发射占一拍，填充拍数 = loops+1，pad +1 就把整段写序列右移
// 一拍：填充比数据通路深度少 n 拍时窗口早开，bank[k] 会落到 golden[k-n]。
// 默认 3 为 RTL 仿真对齐实测值（VIN/VOUT 两级中转使数据通路加深 2 拍）。
uint16_t ur_wdata_pad_loops() {
    uint16_t pad = 3;
    if (const char* e = std::getenv("POW_UR_WDATA_PAD")) {
        const int v = std::atoi(e);
        if (v >= 0 && v <= 1023) {
            pad = static_cast<uint16_t>(v);
        }
    }
    return pad;
}

}  // namespace

std::string PowOp::get_name() const { return "PowTensorScalar"; }

PowOpParams PowOp::parse_request(const app::AppOperatorRequest& req) {
    PowOpParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;

    if (params.para_n == 0 || params.para_c == 0 || params.para_h == 0 || params.para_w == 0) {
        throw std::runtime_error("Pow(x^2): invalid dimensions");
    }

    auto input_it = req.para_inputs.find("input_tensor");
    if (input_it == req.para_inputs.end()) {
        throw std::runtime_error("Pow(x^2): missing input_tensor");
    }
    if (input_it->second.para_dtype != app::AppDataType::FLOAT32) {
        throw std::runtime_error("Pow(x^2): phase-1 supports FP32 only");
    }

    int exp_val = 2;
    auto exponent_it = req.para_parameters.find("exponent");
    if (exponent_it != req.para_parameters.end()) {
        const auto& exp_desc = exponent_it->second;
        if (!exp_desc.para_data_f32.empty()) {
            throw std::runtime_error("Pow(x^2): exponent must be int32 2");
        }
        if (!exp_desc.para_data_i32.empty()) {
            exp_val = exp_desc.para_data_i32[0];
        }
    }
    if (exp_val != 2) {
        throw std::runtime_error("Pow(x^2): only exponent==2 is supported");
    }

    auto get_param = [&](const std::string& key, int def) -> int {
        auto it = req.para_parameters.find(key);
        if (it != req.para_parameters.end() && !it->second.para_data_i32.empty()) {
            return it->second.para_data_i32[0];
        }
        return def;
    };

    params.para_input_bank = static_cast<uint8_t>(get_param("input_bank", 0));
    params.para_input_addr = static_cast<uint8_t>(get_param("input_addr", 0));
    params.para_output_bank = static_cast<uint8_t>(get_param("output_bank", 2));
    params.para_output_addr = static_cast<uint8_t>(get_param("output_addr", 0));
    params.para_smc_id_en = static_cast<uint8_t>(get_param("smc_id_en", 7));
    return params;
}

OpInstructionsBase* PowOp::compile(const app::AppOperatorRequest& req) {
    PowOpParams params = parse_request(req);
    PowOpInstructions* insts = new PowOpInstructions();
    *insts = compile(params);
    return insts;
}

PowOpInstructions PowOp::compile(const PowOpParams& params) {
    PowOpInstructions result;
    result.para_dtype = params.para_dtype;
    result.para_input_bank = params.para_input_bank;
    result.para_output_bank = params.para_output_bank;
    result.para_input_addr = params.para_input_addr;
    result.para_output_addr = params.para_output_addr;

    result.para_num_slots = compute_slot_allocation_pow(params);
    result.para_smc_id_en = params.para_smc_id_en;
    result.para_bank_mode =
        (result.para_num_slots > 1) ? PowBankMode::SAME_BANK : PowBankMode::DIFF_BANK;

    const uint32_t total_elems = params.para_n * params.para_c * params.para_h * params.para_w;
    const uint32_t elems_per_word = params.get_elems_per_word();
    const uint32_t total_steps = (total_elems + elems_per_word - 1) / elems_per_word;
    if (params.para_w % elems_per_word != 0) {
        throw std::runtime_error("Pow(x^2): para_w must be a multiple of 4 in FP32 mode");
    }

    result.para_total_steps = total_steps;
    result.para_total_elements = total_elems;
    result.para_embed_loops = static_cast<uint16_t>(params.para_n * params.para_c * params.para_h);
    result.para_inner_loops = static_cast<uint16_t>(params.para_w / elems_per_word);

    iq::UrCru ur_read_cru;
    gen_ur_read_inst(params, 0, ur_read_cru);
    result.para_ur_read_crus.push_back(ur_read_cru);

    iq::UrCru ur_write_cru;
    gen_ur_write_inst(params, 0, ur_write_cru);
    result.para_ur_write_crus.push_back(ur_write_cru);

    // USE_RTOVR_SPARSE_MASK：禁止 UR_RDATA→FPMUL、FPMUL_D→UVR_WDATA。
    // x^2 走 VIN/VOUT 中转：
    //   UR_RDATA0 -> VIN0 -> FPMUL_S0
    //   UR_RDATA0 -> VIN1 -> FPMUL_S1
    //   FPMUL_D   -> VOUT0 -> UVR_WDATA0
    result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_VIN0_S, RTOVR_IN_UR_RDATA_0});
    result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_VIN1_S, RTOVR_IN_UR_RDATA_0});
    result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_FPMUL_S0, RTOVR_IN_DR_VIN0_D});
    result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_FPMUL_S1, RTOVR_IN_DR_VIN1_D});
    result.para_rtovr_routes.push_back({RTOVR_OUT_DVR_VOUT0_S, RTOVR_IN_DR_FPMUL_D});
    result.para_rtovr_routes.push_back({RTOVR_OUT_UVR_WDATA_0, RTOVR_IN_DR_VOUT0_D});

    iq::FpMulCru fpmul_cru;
    gen_fpmul_inst(params, fpmul_cru);
    result.para_fpmul_inst = iq::FpMulIq::pack_cru_fpmul(fpmul_cru);

    constexpr uint32_t kFpmulLatency = 4;
    result.para_total_cycles = (total_steps == 0) ? 0 : (kFpmulLatency + total_steps - 1);
    return result;
}

std::vector<IqInstructionFile> PowOpInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;

    constexpr uint32_t BITS_EMBED = 3;
    constexpr uint32_t BITS_EMBED_END = 6;
    constexpr uint32_t BITS_LOOPS = 10;
    constexpr uint32_t BITS_COND = 7;
    constexpr uint32_t BITS_DLY = 3;
    constexpr uint32_t BITS_INC = 4;
    constexpr uint32_t BITS_INC_EMBED = 6;
    constexpr uint32_t MASK_EMBED = (1u << BITS_EMBED) - 1;
    constexpr uint32_t MASK_EMBED_END = (1u << BITS_EMBED_END) - 1;
    constexpr uint32_t MASK_LOOPS = (1u << BITS_LOOPS) - 1;
    constexpr uint32_t MASK_COND = (1u << BITS_COND) - 1;
    constexpr uint32_t MASK_DLY = (1u << BITS_DLY) - 1;
    constexpr uint32_t MASK_INC = (1u << BITS_INC) - 1;
    constexpr uint32_t MASK_INC_EMBED = (1u << BITS_INC_EMBED) - 1;
    constexpr uint16_t kFpmulPipelineExtra = 15;  // VIN+VOUT + 写通路对齐余量

    auto serialize_header_bits = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                     uint8_t cond, uint8_t dly, uint8_t inc,
                                     uint8_t embed_end_bits, uint8_t inc_embed_bits) -> uint64_t {
        uint64_t bits = 0;
        uint32_t pos = 0;
        const uint8_t embed_end = (embed == 0) ? (embed_end_bits & MASK_EMBED_END) : 0u;
        const uint8_t inc_embed = (embed == 0) ? (inc_embed_bits & MASK_INC_EMBED) : 0u;
        bits |= (uint64_t)(inc_embed & MASK_INC_EMBED) << pos;
        pos += BITS_INC_EMBED;
        bits |= (uint64_t)(inc & MASK_INC) << pos;
        pos += BITS_INC;
        bits |= (uint64_t)(dly & MASK_DLY) << pos;
        pos += BITS_DLY;
        bits |= (uint64_t)(cond & MASK_COND) << pos;
        pos += BITS_COND;
        bits |= (uint64_t)(loops & MASK_LOOPS) << pos;
        pos += BITS_LOOPS;
        bits |= (uint64_t)(embed_end & MASK_EMBED_END) << pos;
        pos += BITS_EMBED_END;
        bits |= (uint64_t)(embed & MASK_EMBED) << pos;
        pos += BITS_EMBED;
        bits |= (uint64_t)(jump & 1u) << pos;
        pos += 1;
        bits |= (uint64_t)(vld & 1u) << pos;
        return bits;
    };

    auto serialize_header = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, uint8_t inc, uint8_t embed_end_bits,
                                uint8_t inc_embed_bits) -> std::vector<uint8_t> {
        uint64_t bits = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc,
                                              embed_end_bits, inc_embed_bits);
        std::vector<uint8_t> bytes;
        for (int i = 5; i >= 0; --i) {
            bytes.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFF));
        }
        return bytes;
    };

    auto serialize_code = [](uint64_t code, uint16_t code_bits) -> std::vector<uint8_t> {
        std::vector<uint8_t> bytes;
        uint16_t num_bytes = (code_bits + 7) / 8;
        for (int i = num_bytes - 1; i >= 0; --i) {
            bytes.push_back(static_cast<uint8_t>((code >> (i * 8)) & 0xFF));
        }
        return bytes;
    };

    auto make_instruction = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, int8_t inc, uint8_t embed_end_bits,
                                uint8_t inc_embed_bits, const std::vector<uint8_t>& code_bytes,
                                int code_bits = -1) -> std::vector<uint8_t> {
        if (code_bits > 0 && code_bits <= 23) {
            uint64_t h = serialize_header_bits(vld, jump, embed, loops, cond, dly,
                                               static_cast<uint8_t>(inc & 0xF), embed_end_bits,
                                               inc_embed_bits);
            uint64_t c = 0;
            for (uint8_t b : code_bytes) {
                c = (c << 8) | b;
            }
            c &= ((1ULL << code_bits) - 1);
            uint64_t total = (h << code_bits) | c;
            int total_width = 41 + code_bits;
            int num_bytes = (total_width + 7) / 8;
            std::vector<uint8_t> ret;
            for (int i = num_bytes - 1; i >= 0; --i) {
                ret.push_back(static_cast<uint8_t>((total >> (i * 8)) & 0xFF));
            }
            return ret;
        }
        auto header = serialize_header(vld, jump, embed, loops, cond, dly,
                                       static_cast<uint8_t>(inc & 0xF), embed_end_bits,
                                       inc_embed_bits);
        header.insert(header.end(), code_bytes.begin(), code_bytes.end());
        return header;
    };

    auto serialize_ur_wdata_inst = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                       uint8_t cond, uint8_t dly, uint8_t inc,
                                       uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                       uint64_t code_bits_val, uint8_t code_bits_len)
        -> std::vector<uint8_t> {
        uint64_t header = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc,
                                                embed_end_bits, inc_embed_bits);
        const uint64_t code_mask = (code_bits_len >= 64) ? ~0ULL : ((1ULL << code_bits_len) - 1ULL);
        unsigned __int128 inst_bits = (static_cast<unsigned __int128>(header) << code_bits_len) |
                                      static_cast<unsigned __int128>(code_bits_val & code_mask);
        const int total_bytes = (41 + code_bits_len + 7) / 8;
        std::vector<uint8_t> bytes;
        for (int i = total_bytes - 1; i >= 0; --i) {
            bytes.push_back(static_cast<uint8_t>((inst_bits >> (i * 8)) & 0xFF));
        }
        return bytes;
    };

    const uint16_t loops_inner = (para_total_steps >= 1) ? (para_total_steps - 1) : 0;
    const uint8_t inc_inner = 1u;

    {
        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_UR_RDATA_0;
        file.para_iq_name = iq::IQ_NAME_UR_RDATA_0;
        file.para_width_bits = 41 + 17;

        uint32_t base_code = aiacc::op::extract_ur_read_port0_code(para_ur_read_crus[0]);
        auto code_bytes = serialize_code(base_code, 17);
        auto zero_code = serialize_code(0u, 17);
        auto inst = make_instruction(1, 0, 0u, loops_inner, 0, 0, inc_inner, 0u, 0u, code_bytes, 17);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    auto emit_code7_iq = [&](uint32_t iq_id, const std::string& name, uint8_t code,
                             uint16_t loops, uint32_t base_dly) {
        IqInstructionFile file;
        file.para_iq_id = iq_id;
        file.para_iq_name = name;
        file.para_width_bits = 41 + 7;
        auto code_bytes = serialize_code(code, 7);
        auto zero_code = serialize_code(0u, 7);
        uint32_t total_dly = base_dly;
        emit_dummy_for_long_delay(total_dly, [&]() {
            auto dummy = make_instruction(1, 0, 0, 0, 0, kMaxDlyField, 0, 0, 0, zero_code, 7);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
        });
        auto inst = make_instruction(1, 0, 0u, loops, 0, static_cast<uint8_t>(total_dly), 0, 0u, 0u,
                                     code_bytes, 7);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 7);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    };

    auto route_base_dly = [](uint8_t port) -> uint32_t {
        if (port == RTOVR_OUT_DVR_VIN0_S || port == RTOVR_OUT_DVR_VIN1_S)
            return apply_compute_off(1u);
        if (port == RTOVR_OUT_DVR_FPMUL_S0 || port == RTOVR_OUT_DVR_FPMUL_S1)
            return apply_compute_off(2u);
        if (port == RTOVR_OUT_DVR_VOUT0_S) return apply_compute_off(7u);
        if (port == RTOVR_OUT_UVR_WDATA_0) return apply_compute_off(8u);
        return apply_compute_off(1u);
    };
    auto route_is_early = [](uint8_t port) -> bool {
        // UR→VIN 与原来的 UR→FPMUL 一样只跟 inner；VIN 之后的 hop 跟 FPMUL 排空。
        return port == RTOVR_OUT_DVR_VIN0_S || port == RTOVR_OUT_DVR_VIN1_S;
    };

    for (const auto& route : para_rtovr_routes) {
        const uint8_t target_port = route.first;
        const uint8_t src_id = route.second;
        const uint8_t route_code = static_cast<uint8_t>((src_id << 1) | 1u);
        const uint16_t route_loops =
            route_is_early(target_port)
                ? static_cast<uint16_t>(loops_inner + compute_off_tail_pad())
                : static_cast<uint16_t>(loops_inner + kFpmulPipelineExtra +
                                        compute_off_tail_pad());
        emit_code7_iq(iq::IQ_ID_RTOVR_BASE + target_port, "rtovr-" + std::to_string(target_port),
                      route_code, route_loops, route_base_dly(target_port));
    }

    {
        const uint8_t vin_code =
            static_cast<uint8_t>(((para_smc_id_en & 0x1Fu) << 1) | 1u);
        const uint16_t vin_loops =
            static_cast<uint16_t>(loops_inner + kFpmulPipelineExtra + compute_off_tail_pad());
        // 文件名必须带 IQ ID 前缀（iq_68_vin0.hex）：data_list 生成器靠
        // ^iq_<id>_<name>.hex 规则反推 IQ ID，裸 "vin0" 会被静默跳过，
        // IQ 68/69/70 不加载 -> VIN/VOUT 使能不开 -> 全零（与 sub/mul 对齐）。
        emit_code7_iq(iq::IQ_ID_VIN0, "68_vin0", vin_code, vin_loops, apply_compute_off(1u));
        emit_code7_iq(iq::IQ_ID_VIN1, "69_vin1", vin_code, vin_loops, apply_compute_off(1u));
        emit_code7_iq(iq::IQ_ID_VOUT0, "70_vout0", vin_code, vin_loops,
                      apply_compute_off(7u));
    }

    {
        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_FPMUL;
        file.para_iq_name = iq::IQ_NAME_FPMUL;
        file.para_width_bits = 41 + 8;

        auto code_bytes = serialize_code(para_fpmul_inst, 8);
        auto zero_code = serialize_code(0u, 8);
        uint32_t total_dly = apply_compute_off(3u);  // VIN 中转 +1
        emit_dummy_for_long_delay(total_dly, [&]() {
            auto dummy = make_instruction(1, 0, 0, 0, 0, kMaxDlyField, 0, 0, 0, zero_code, 8);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
        });
        auto inst = make_instruction(
            1, 0, 0u,
            static_cast<uint16_t>(loops_inner + kFpmulPipelineExtra + compute_off_tail_pad()), 0,
            static_cast<uint8_t>(total_dly), 0, 0u, 0u, code_bytes, 8);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 8);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    {
        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_UR_WDATA_0;
        file.para_iq_name = iq::IQ_NAME_UR_WDATA_0;
        file.para_width_bits = 41 + 33;

        uint32_t base_code = aiacc::op::extract_ur_write_port0_code(para_ur_write_crus[0]);
        auto dummy = serialize_ur_wdata_inst(1, 0, 0, ur_wdata_pad_loops(), 0, kMaxDlyField, 0, 0u,
                                             0u, 0u, 33);
        file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
        auto inst = serialize_ur_wdata_inst(1, 0, 0u, loops_inner, 0, 4u, inc_inner, 0u, 0u,
                                            base_code, 33);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        auto end_inst = serialize_ur_wdata_inst(1, 1, 0, 0, 0, 2, 0, 0u, 0u, 0u, 33);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    return files;
}

std::vector<uint8_t> PowOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto push_u32 = [&](uint32_t v) {
        result.push_back(v & 0xFF);
        result.push_back((v >> 8) & 0xFF);
        result.push_back((v >> 16) & 0xFF);
        result.push_back((v >> 24) & 0xFF);
    };
    push_u32(para_total_steps);
    push_u32(para_total_elements);
    push_u32(para_total_cycles);
    result.push_back(para_fpmul_inst);
    for (const auto& route : para_rtovr_routes) {
        result.push_back(route.first);
        result.push_back(route.second);
    }
    for (const auto& cru : para_ur_read_crus) {
        uint32_t ur_words[6];
        iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i = 0; i < 6; ++i) {
            push_u32(ur_words[i]);
        }
    }
    for (const auto& cru : para_ur_write_crus) {
        uint32_t ur_words[6];
        iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i = 0; i < 6; ++i) {
            push_u32(ur_words[i]);
        }
    }
    return result;
}

bool PowOp::calculate_golden(const app::AppOperatorRequest& req,
                             std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();
    const auto input_it = req.para_inputs.find("input_tensor");
    if (input_it == req.para_inputs.end()) {
        return false;
    }
    if (input_it->second.para_dtype != app::AppDataType::FLOAT32) {
        return false;
    }

    const auto& input_data = input_it->second.para_data_f32;
    golden_bin.reserve(input_data.size() * sizeof(float));
    for (float x : input_data) {
        float y = x * x;
        uint32_t bits;
        std::memcpy(&bits, &y, sizeof(float));
        if ((bits & 0x7F800000u) == 0u) bits &= 0x80000000u;
        golden_bin.push_back(bits & 0xFF);
        golden_bin.push_back((bits >> 8) & 0xFF);
        golden_bin.push_back((bits >> 16) & 0xFF);
        golden_bin.push_back((bits >> 24) & 0xFF);
    }
    return true;
}

bool PowOp::generate_data(const app::AppOperatorRequest& req, std::vector<uint8_t>& input_bin,
                          std::vector<uint8_t>& other_bin, std::vector<uint8_t>& alpha_bin) {
    input_bin.clear();
    other_bin.clear();
    alpha_bin.clear();

    const auto it = req.para_inputs.find("input_tensor");
    if (it == req.para_inputs.end()) {
        return false;
    }
    if (it->second.para_dtype != app::AppDataType::FLOAT32) {
        return false;
    }
    for (float value : it->second.para_data_f32) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(float));
        input_bin.push_back(bits & 0xFF);
        input_bin.push_back((bits >> 8) & 0xFF);
        input_bin.push_back((bits >> 16) & 0xFF);
        input_bin.push_back((bits >> 24) & 0xFF);
    }
    return true;
}

void PowOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                std::uniform_real_distribution<float>& data_dist,
                                const std::string& /*dtype_str*/) {
    req.para_operator = "PowTensorScalar";
    uint32_t total = req.para_dimensions.para_n * req.para_dimensions.para_c *
                     req.para_dimensions.para_h * req.para_dimensions.para_w;

    app::AppTensorDesc input_desc;
    input_desc.para_name = "input_tensor";
    input_desc.para_dtype = app::AppDataType::FLOAT32;
    input_desc.para_shape = {req.para_dimensions.para_n, req.para_dimensions.para_c,
                             req.para_dimensions.para_h, req.para_dimensions.para_w};
    for (uint32_t i = 0; i < total; ++i) {
        input_desc.para_data_f32.push_back(data_dist(rng));
    }
    req.para_inputs["input_tensor"] = input_desc;

    app::AppTensorDesc exp_desc;
    exp_desc.para_name = "exponent";
    exp_desc.para_dtype = app::AppDataType::INT32;
    exp_desc.para_data_i32.push_back(2);
    req.para_parameters["exponent"] = exp_desc;

    std::uniform_int_distribution<int> bank_dist(0, 7);
    int input_bank = bank_dist(rng);
    int output_bank = bank_dist(rng);
    while (output_bank == input_bank) {
        output_bank = bank_dist(rng);
    }

    const uint32_t words_needed = (total + 3) / 4;
    int max_start = static_cast<int>(256u - words_needed);
    if (max_start < 0) {
        max_start = 0;
    }
    std::uniform_int_distribution<int> addr_dist(0, max_start);
    int input_addr = addr_dist(rng);
    int output_addr = addr_dist(rng);

    auto set_i32_param = [&](const std::string& key, int value) {
        app::AppTensorDesc desc;
        desc.para_data_i32.push_back(value);
        req.para_parameters[key] = desc;
    };
    set_i32_param("input_bank", input_bank);
    set_i32_param("input_addr", input_addr);
    set_i32_param("output_bank", output_bank);
    set_i32_param("output_addr", output_addr);
}

void print_pow_instructions(const PowOpInstructions& insts) {
    std::cout << "=== Pow(x^2) Instructions ===\n";
    std::cout << "  total_steps: " << insts.para_total_steps << "\n";
    std::cout << "  total_elements: " << insts.para_total_elements << "\n";
    std::cout << "  total_cycles: " << insts.para_total_cycles << "\n";
    std::cout << "  fpmul_inst: 0x" << std::hex << static_cast<int>(insts.para_fpmul_inst)
              << std::dec << "\n";
}

REGISTER_OP(PowOp);

}  // namespace op
}  // namespace aiacc

/**
 * @file expand_op.cpp
 * @brief Expand 算子核心实现：STB/LDB 数据搬运版本。
 */

#include "expand_op.h"

#include <algorithm>
#include <cstring>

#include "../../app/fp16_utils.h"

namespace aiacc {
namespace op {

namespace {
constexpr uint32_t kUrWordBytes = 16;
constexpr uint32_t kUrBankAddrStride = 0x1000;
constexpr uint32_t kMaxUrWords = 256;

// v4.19 / release testbench layout: STB=24, LDB=26.
constexpr uint32_t kIqIdStb = 24;
constexpr uint32_t kIqIdLdb = 26;

void append_scalar(std::vector<uint8_t>& bin, float value, app::AppDataType dtype) {
    if (dtype == app::AppDataType::FLOAT16) {
        uint16_t bits = app::float32_to_float16(value);
        bin.push_back(bits & 0xFF);
        bin.push_back((bits >> 8) & 0xFF);
    } else {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(float));
        bin.push_back(bits & 0xFF);
        bin.push_back((bits >> 8) & 0xFF);
        bin.push_back((bits >> 16) & 0xFF);
        bin.push_back((bits >> 24) & 0xFF);
    }
}

void write_tensor_data(std::vector<uint8_t>& bin, const app::AppTensorDesc& tensor) {
    for (float v : tensor.para_data_f32) {
        append_scalar(bin, v, tensor.para_dtype);
    }
}

uint64_t pack_lsu_header(uint16_t loops, uint8_t dly, uint16_t inc_bytes) {
    // Header layout from fields_iq_stb/ldb:
    // VLD(1), JUMP(1), EMBED(3), EMBED_END(6), LOOPS(10),
    // COND(7), DLY(3), INC(13), INC_EMBED(6) = 50 bits.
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

    // STB code layout:
    // tid(2), smc_id_en(5), inst_id(4), line_stride(6),
    // line_byte_cnt(9), ur_rd_line_cnt(8), ur_addr(15), vld(1) = 50 bits.
    uint64_t code = 0;
    code = (code << 2) | 0u;                         // tid
    code = (code << 5) | 0x7u;                       // smc_id_en, same as LSU examples
    code = (code << 4) | 0u;                         // inst_id
    code = (code << 6) | 0u;                         // line_stride
    code = (code << 9) | (kUrWordBytes - 1);         // line_byte_cnt: 16B -> 0xf
    code = (code << 8) | 1u;                         // one UR line per issue
    code = (code << 15) | make_ur_addr(bank, byte_addr);
    code = (code << 1) | 1u;                         // vld

    unsigned __int128 inst = (static_cast<unsigned __int128>(header) << 50) | code;
    std::vector<uint8_t> bytes;
    append_big_endian(bytes, inst, 13);              // 100 bits -> 13 bytes
    return bytes;
}

std::vector<uint8_t> make_ldb_instruction(uint32_t words, uint8_t bank, uint16_t byte_addr) {
    const uint16_t loops = static_cast<uint16_t>((words > 0) ? words - 1 : 0);
    const uint64_t header = pack_lsu_header(loops, 0, kUrWordBytes);

    // LDB code layout:
    // smc_id_en(5), inst_id(4), post_fill(1), pre_fill(1), const(6),
    // line_stride(6), line_byte_cnt(9), ur_wd_line_cnt(8), ur_addr(15), vld(1) = 56 bits.
    uint64_t code = 0;
    code = (code << 5) | 0x7u;                       // smc_id_en
    code = (code << 4) | 0u;                         // inst_id
    code = (code << 1) | 0u;                         // post_fill
    code = (code << 1) | 0u;                         // pre_fill
    code = (code << 6) | 0u;                         // const
    code = (code << 6) | 0u;                         // line_stride
    code = (code << 9) | (kUrWordBytes - 1);         // line_byte_cnt: 16B -> 0xf
    code = (code << 8) | 1u;                         // one UR line per issue
    code = (code << 15) | make_ur_addr(bank, byte_addr);
    code = (code << 1) | 1u;                         // vld

    unsigned __int128 inst = (static_cast<unsigned __int128>(header) << 56) | code;
    std::vector<uint8_t> bytes;
    append_big_endian(bytes, inst, 14);              // 106 bits -> 14 bytes
    return bytes;
}

} // namespace

ExpandOpInstructions ExpandOp::compile(const ExpandOpParams& para_params) {
    ExpandOpInstructions result;
    result.para_dtype = para_params.para_dtype;
    result.para_input_bank = para_params.para_input_bank;
    result.para_input_addr_bytes = para_params.para_input_addr_bytes;
    result.para_output_bank = para_params.para_output_bank;
    result.para_output_addr_bytes = para_params.para_output_addr_bytes;

    const uint32_t total_elems = para_params.para_n * para_params.para_c *
                                 para_params.para_h * para_params.para_w;
    const uint32_t elems_per_word = para_params.get_elems_per_word();
    result.para_total_steps = (total_elems + elems_per_word - 1) / elems_per_word;
    result.para_total_elements = total_elems;
    return result;
}

std::vector<IqInstructionFile> ExpandOpInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;
    const uint32_t words = std::min(para_total_steps, kMaxUrWords);

    {
        IqInstructionFile file;
        file.para_iq_id = kIqIdStb;
        file.para_iq_name = "stb";
        file.para_width_bits = 100;
        auto inst = make_stb_instruction(words, para_input_bank, para_input_addr_bytes);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        files.push_back(file);
    }

    {
        IqInstructionFile file;
        file.para_iq_id = kIqIdLdb;
        file.para_iq_name = "ldb";
        file.para_width_bits = 106;
        auto inst = make_ldb_instruction(words, para_output_bank, para_output_addr_bytes);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        files.push_back(file);
    }

    return files;
}

std::string ExpandOp::get_name() const {
    return "Expand";
}

OpInstructionsBase* ExpandOp::compile(const app::AppOperatorRequest& req) {
    ExpandOpParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;

    if (!req.para_inputs.empty()) {
        const auto& input = req.para_inputs.begin()->second;
        params.para_dtype = (input.para_dtype == app::AppDataType::FLOAT16)
                                ? ExpandDataType::FP16
                                : ExpandDataType::FP32;
    }

    auto* insts = new ExpandOpInstructions();
    *insts = compile(params);
    return insts;
}

bool ExpandOp::calculate_golden(const app::AppOperatorRequest& req,
                                std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();
    auto it = req.para_inputs.find("input_tensor");
    if (it == req.para_inputs.end()) return false;
    write_tensor_data(golden_bin, it->second);
    return true;
}

void ExpandOp::fill_random_request(app::AppOperatorRequest& req,
                                   std::mt19937& rng,
                                   std::uniform_real_distribution<float>& data_dist,
                                   const std::string& dtype_str) {
    req.para_operator = "Expand";

    app::AppDataType target_type = (dtype_str == "fp16") ? app::AppDataType::FLOAT16
                                                         : app::AppDataType::FLOAT32;
    const uint32_t elems_per_word = (target_type == app::AppDataType::FLOAT16) ? 8 : 4;

    uint32_t out_n = std::max(1u, req.para_dimensions.para_n);
    uint32_t out_c = std::max(1u, req.para_dimensions.para_c);
    uint32_t out_h = std::max(1u, req.para_dimensions.para_h);
    uint32_t out_w = elems_per_word;

    while (out_n * out_c * out_h > kMaxUrWords) {
        if (out_n > 1) out_n--;
        else if (out_c > 1) out_c--;
        else if (out_h > 1) out_h--;
        else break;
    }

    req.para_dimensions.para_n = out_n;
    req.para_dimensions.para_c = out_c;
    req.para_dimensions.para_h = out_h;
    req.para_dimensions.para_w = out_w;

    std::bernoulli_distribution make_broadcast(0.45);
    uint32_t in_n = (out_n > 1 && make_broadcast(rng)) ? 1 : out_n;
    uint32_t in_c = (out_c > 1 && make_broadcast(rng)) ? 1 : out_c;
    uint32_t in_h = (out_h > 1 && make_broadcast(rng)) ? 1 : out_h;
    uint32_t in_w = (out_w > 1 && make_broadcast(rng)) ? 1 : out_w;
    if (in_n == out_n && in_c == out_c && in_h == out_h && in_w == out_w && out_n > 1) {
        in_n = 1;
    }

    const uint32_t input_elems = in_n * in_c * in_h * in_w;
    std::vector<float> source(input_elems);
    for (float& v : source) v = data_dist(rng);

    std::vector<float> expanded(out_n * out_c * out_h * out_w);
    for (uint32_t n = 0; n < out_n; ++n) {
        for (uint32_t c = 0; c < out_c; ++c) {
            for (uint32_t h = 0; h < out_h; ++h) {
                for (uint32_t w = 0; w < out_w; ++w) {
                    uint32_t src_n = (in_n == 1) ? 0 : n;
                    uint32_t src_c = (in_c == 1) ? 0 : c;
                    uint32_t src_h = (in_h == 1) ? 0 : h;
                    uint32_t src_w = (in_w == 1) ? 0 : w;
                    uint32_t src_idx = ((src_n * in_c + src_c) * in_h + src_h) * in_w + src_w;
                    uint32_t dst_idx = ((n * out_c + c) * out_h + h) * out_w + w;
                    expanded[dst_idx] = source[src_idx];
                }
            }
        }
    }

    app::AppTensorDesc input_desc;
    input_desc.para_name = "input_tensor";
    input_desc.para_dtype = target_type;
    input_desc.para_shape = {out_n, out_c, out_h, out_w};
    input_desc.para_data_f32 = expanded;
    req.para_inputs["input_tensor"] = input_desc;

    app::AppTensorDesc shape_desc;
    shape_desc.para_name = "input_shape";
    shape_desc.para_dtype = app::AppDataType::INT32;
    shape_desc.para_shape = {4};
    shape_desc.para_data_i32 = {static_cast<int32_t>(in_n), static_cast<int32_t>(in_c),
                                static_cast<int32_t>(in_h), static_cast<int32_t>(in_w)};
    req.para_parameters["input_shape"] = shape_desc;
}

bool ExpandOp::generate_data(const app::AppOperatorRequest& req,
                             std::vector<uint8_t>& input_bin,
                             std::vector<uint8_t>& other_bin,
                             std::vector<uint8_t>& alpha_bin) {
    input_bin.clear();
    other_bin.clear();
    alpha_bin.clear();

    auto input_it = req.para_inputs.find("input_tensor");
    if (input_it != req.para_inputs.end()) write_tensor_data(input_bin, input_it->second);

    return true;
}

std::vector<uint8_t> ExpandOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto iq_files = get_iq_files();
    for (const auto& file : iq_files)
        result.insert(result.end(), file.para_data.begin(), file.para_data.end());
    return result;
}

REGISTER_OP(ExpandOp);

} // namespace op
} // namespace aiacc

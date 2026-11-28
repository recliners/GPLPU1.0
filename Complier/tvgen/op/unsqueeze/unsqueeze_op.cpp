/**
 * @file unsqueeze_op.cpp
 * @brief Unsqueeze 算子核心实现：STB/LDB 数据搬运版本。
 */

#include "unsqueeze_op.h"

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
    code = (code << 9) | (kUrWordBytes - 1);         // line_byte_cnt: 16B -> 0xf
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
    code = (code << 9) | (kUrWordBytes - 1);         // line_byte_cnt: 16B -> 0xf
    code = (code << 8) | 1u;                         // one UR line per issue
    code = (code << 15) | make_ur_addr(bank, byte_addr);
    code = (code << 1) | 1u;                         // vld

    unsigned __int128 inst = (static_cast<unsigned __int128>(header) << 56) | code;
    std::vector<uint8_t> bytes;
    append_big_endian(bytes, inst, 14);
    return bytes;
}

std::vector<uint32_t> insert_unsqueeze_dim(const std::vector<uint32_t>& src_shape, uint32_t dim) {
    std::vector<uint32_t> out_shape;
    out_shape.reserve(src_shape.size() + 1);
    dim = std::min<uint32_t>(dim, static_cast<uint32_t>(src_shape.size()));
    for (uint32_t i = 0; i <= src_shape.size(); ++i) {
        if (i == dim) out_shape.push_back(1);
        if (i < src_shape.size()) out_shape.push_back(src_shape[i]);
    }
    return out_shape;
}

uint32_t get_i32_param(const app::AppOperatorRequest& req, const std::string& key, uint32_t def) {
    auto it = req.para_parameters.find(key);
    if (it != req.para_parameters.end() && !it->second.para_data_i32.empty()) {
        return static_cast<uint32_t>(std::max<int32_t>(0, it->second.para_data_i32[0]));
    }
    return def;
}

} // namespace

UnsqueezeOpInstructions UnsqueezeOp::compile(const UnsqueezeOpParams& para_params) {
    UnsqueezeOpInstructions result;
    result.para_dtype = para_params.para_dtype;
    result.para_dim = para_params.para_dim;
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

std::vector<IqInstructionFile> UnsqueezeOpInstructions::get_iq_files() const {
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

std::string UnsqueezeOp::get_name() const {
    return "Unsqueeze";
}

OpInstructionsBase* UnsqueezeOp::compile(const app::AppOperatorRequest& req) {
    UnsqueezeOpParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;
    params.para_dim = get_i32_param(req, "unsqueeze_dim", 0);

    auto input_it = req.para_inputs.find("input_tensor");
    if (input_it != req.para_inputs.end()) {
        params.para_dtype = (input_it->second.para_dtype == app::AppDataType::FLOAT16)
                                ? UnsqueezeDataType::FP16
                                : UnsqueezeDataType::FP32;
    }

    auto* insts = new UnsqueezeOpInstructions();
    *insts = compile(params);
    return insts;
}

bool UnsqueezeOp::calculate_golden(const app::AppOperatorRequest& req,
                                   std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();
    auto it = req.para_inputs.find("input_tensor");
    if (it == req.para_inputs.end()) return false;
    write_tensor_data(golden_bin, it->second);
    return true;
}

void UnsqueezeOp::fill_random_request(app::AppOperatorRequest& req,
                                      std::mt19937& rng,
                                      std::uniform_real_distribution<float>& data_dist,
                                      const std::string& dtype_str) {
    req.para_operator = "Unsqueeze";

    app::AppDataType target_type = (dtype_str == "fp16") ? app::AppDataType::FLOAT16
                                                         : app::AppDataType::FLOAT32;
    const uint32_t elems_per_word = (target_type == app::AppDataType::FLOAT16) ? 8 : 4;

    uint32_t src_a = std::max(1u, req.para_dimensions.para_n);
    uint32_t src_b = std::max(1u, req.para_dimensions.para_c);
    uint32_t src_c = elems_per_word;

    while (src_a * src_b > kMaxUrWords) {
        if (src_a > 1) src_a--;
        else if (src_b > 1) src_b--;
        else break;
    }

    std::uniform_int_distribution<uint32_t> dim_dist(0, 3);
    const uint32_t dim = dim_dist(rng);
    const std::vector<uint32_t> src_shape{src_a, src_b, src_c};
    const std::vector<uint32_t> out_shape = insert_unsqueeze_dim(src_shape, dim);

    req.para_dimensions.para_n = out_shape[0];
    req.para_dimensions.para_c = out_shape[1];
    req.para_dimensions.para_h = out_shape[2];
    req.para_dimensions.para_w = out_shape[3];

    const uint32_t total_elems = src_a * src_b * src_c;
    std::vector<float> data(total_elems);
    for (float& v : data) v = data_dist(rng);

    app::AppTensorDesc input_desc;
    input_desc.para_name = "input_tensor";
    input_desc.para_dtype = target_type;
    input_desc.para_shape = out_shape;
    input_desc.para_data_f32 = data;
    req.para_inputs["input_tensor"] = input_desc;

    app::AppTensorDesc input_shape_desc;
    input_shape_desc.para_name = "input_shape";
    input_shape_desc.para_dtype = app::AppDataType::INT32;
    input_shape_desc.para_shape = {3};
    input_shape_desc.para_data_i32 = {static_cast<int32_t>(src_a),
                                      static_cast<int32_t>(src_b),
                                      static_cast<int32_t>(src_c)};
    req.para_parameters["input_shape"] = input_shape_desc;

    app::AppTensorDesc output_shape_desc;
    output_shape_desc.para_name = "output_shape";
    output_shape_desc.para_dtype = app::AppDataType::INT32;
    output_shape_desc.para_shape = {4};
    output_shape_desc.para_data_i32 = {static_cast<int32_t>(out_shape[0]),
                                       static_cast<int32_t>(out_shape[1]),
                                       static_cast<int32_t>(out_shape[2]),
                                       static_cast<int32_t>(out_shape[3])};
    req.para_parameters["output_shape"] = output_shape_desc;

    app::AppTensorDesc dim_desc;
    dim_desc.para_name = "unsqueeze_dim";
    dim_desc.para_dtype = app::AppDataType::INT32;
    dim_desc.para_shape = {1};
    dim_desc.para_data_i32 = {static_cast<int32_t>(dim)};
    req.para_parameters["unsqueeze_dim"] = dim_desc;
}

bool UnsqueezeOp::generate_data(const app::AppOperatorRequest& req,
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

std::vector<uint8_t> UnsqueezeOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto iq_files = get_iq_files();
    for (const auto& file : iq_files)
        result.insert(result.end(), file.para_data.begin(), file.para_data.end());
    return result;
}

REGISTER_OP(UnsqueezeOp);

} // namespace op
} // namespace aiacc

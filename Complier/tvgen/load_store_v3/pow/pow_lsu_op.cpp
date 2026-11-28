#include "pow_lsu_op.h"

#include <cstdlib>
#include <cstring>

namespace aiacc {
namespace lsu {

LsuComputeDesc PowLsuOp::default_compute_desc() {
    // 元素行数可用环境变量 LSU_WC 覆盖（默认 255），便于用质数等验证 bulk 通用性
    uint16_t wc = 255;
    if (const char* e = std::getenv("LSU_WC")) {
        int v = std::atoi(e);
        if (v > 0 && v <= 255) wc = static_cast<uint16_t>(v);
    }
    LsuComputeDesc d;
    d.inputs["input"] = {0, 0, wc};  // bank0: x
    d.output = {1, 0, wc};           // bank1: x^2（与 compute 默认 diff-bank 一致）
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;  // LDB 用 ur_wr_line_cnt 一条搬完；LDBAXI 16拍主体+余数
    return d;
}

std::vector<op::IqInstructionFile> PowLsuOp::generate_compute_iq_files() const {
    op::PowOpParams params;
    params.para_n = 1;
    params.para_c = 1;
    params.para_h = 1;
    params.para_w = desc_.output.word_count * 4;  // 255 words * 4 fp32/word
    params.para_dtype = op::PowDataType::FP32;

    auto it_input = desc_.inputs.find("input");
    if (it_input != desc_.inputs.end()) {
        params.para_input_bank = it_input->second.bank;
        params.para_input_addr = static_cast<uint8_t>(it_input->second.word_offset);
    }
    params.para_output_bank = desc_.output.bank;
    params.para_output_addr = static_cast<uint8_t>(desc_.output.word_offset);

    op::PowOp pow_op;
    auto insts = pow_op.compile(params);
    return insts.get_iq_files();
}

void PowLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {

    auto it_inp = input_datas.find("input");
    if (it_inp == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& inp = it_inp->second;

    uint32_t num_fp32 = static_cast<uint32_t>(inp.size()) / 4;
    golden_out.resize(num_fp32 * 4);

    for (uint32_t i = 0; i < num_fp32; ++i) {
        uint32_t a_bits = 0;
        std::memcpy(&a_bits, &inp[i * 4], 4);

        float a;
        std::memcpy(&a, &a_bits, 4);

        float result = a * a;

        uint32_t r_bits;
        std::memcpy(&r_bits, &result, 4);
        golden_out[i * 4 + 0] = static_cast<uint8_t>(r_bits & 0xFF);
        golden_out[i * 4 + 1] = static_cast<uint8_t>((r_bits >> 8) & 0xFF);
        golden_out[i * 4 + 2] = static_cast<uint8_t>((r_bits >> 16) & 0xFF);
        golden_out[i * 4 + 3] = static_cast<uint8_t>((r_bits >> 24) & 0xFF);
    }
}

}  // namespace lsu
}  // namespace aiacc

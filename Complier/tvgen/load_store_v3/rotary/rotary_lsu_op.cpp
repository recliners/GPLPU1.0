#include "rotary_lsu_op.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace aiacc {
namespace lsu {

static uint32_t env_u32(const char* name, uint32_t def) {
    if (const char* e = std::getenv(name)) {
        char* end = nullptr;
        unsigned long v = std::strtoul(e, &end, 10);
        if (end != e) return static_cast<uint32_t>(v);
    }
    return def;
}

LsuComputeDesc RotaryLsuOp::default_compute_desc() {
    LsuComputeDesc d;
    d.inputs["input"] = {0, 0, WORDS_PER_TILE};   // self 完整 token (256 word)
    d.inputs["other"] = {1, 0, OTHER_WORDS};      // 只 8 word = 64 fp16(不展开)
    d.output          = {2, 0, WORDS_PER_TILE};
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> RotaryLsuOp::generate_compute_iq_files() const {
    op::MulOpParams params;
    params.para_n = 1;
    params.para_c = 1;
    params.para_h = 1;
    params.para_w = desc_.output.word_count * FP16_PER_WORD;   // 256*8 = 2048 fp16
    params.para_dtype = op::MulDataType::FP16;

    auto it_input = desc_.inputs.find("input");
    auto it_other = desc_.inputs.find("other");
    if (it_input != desc_.inputs.end()) {
        params.para_input_bank = it_input->second.bank;
        params.para_input_addr = static_cast<uint8_t>(it_input->second.word_offset);
    }
    if (it_other != desc_.inputs.end()) {
        params.para_other_bank = it_other->second.bank;
        params.para_other_addr = static_cast<uint8_t>(it_other->second.word_offset);
    }
    params.para_output_bank = desc_.output.bank;
    params.para_output_addr = static_cast<uint8_t>(desc_.output.word_offset);
    // 片上广播:other 每8 word回绕重读,32个head各乘一遍同一64维。
    params.para_other_bcast_period = BCAST_PERIOD;

    op::MulOp mul_op;
    auto insts = mul_op.compile(params);
    return insts.get_iq_files();
}

// 驻留连续布局的 HBM 预置(与 assemble_full_case_resident 偏移一致):
//   in_base=0, oth_base=M*256*16, out_base=oth_base+M*8*16。
// tile j(local):gt = base + smc*M + j;token = gt。
//   input  区 tile j: self[token*2048 : +2048]
//   other  区 tile j: other[token*64 : +64](不展开;片上广播)
//   output 区: 0
void RotaryLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t /*seed*/,
                                    std::vector<uint8_t>& hbm_bytes) const {
    const uint32_t M    = env_u32("ROT_TILES_PER_SIM", 64);
    const uint32_t base = env_u32("ROT_BASE_TILE", 0);
    const char* self_p  = std::getenv("ROT_SELF_BIN");
    const char* other_p = std::getenv("ROT_OTHER_BIN");

    const uint32_t in_w  = WORDS_PER_TILE;   // 256
    const uint32_t oth_w = OTHER_WORDS;      // 8
    const uint32_t out_w = WORDS_PER_TILE;   // 256
    const uint64_t in_base  = 0;
    const uint64_t oth_base = static_cast<uint64_t>(M) * in_w * 16u;
    const uint64_t out_base = oth_base + static_cast<uint64_t>(M) * oth_w * 16u;
    const uint64_t total    = out_base + static_cast<uint64_t>(M) * out_w * 16u;

    hbm_bytes.assign(static_cast<size_t>(total), 0);

    std::ifstream self_f(self_p ? self_p : "", std::ios::binary);
    std::ifstream other_f(other_p ? other_p : "", std::ios::binary);
    if (!self_f || !other_f) {
        std::cerr << "[Rotary] ERROR: 打不开 self/other bin (ROT_SELF_BIN/ROT_OTHER_BIN)\n";
        return;
    }

    const uint32_t self_bytes = FP16_PER_TILE * 2;   // 2048 fp16 = 4096 bytes
    const uint32_t oth_bytes  = HEAD_DIM * 2;         // 64 fp16 = 128 bytes
    std::vector<uint8_t> self_buf(self_bytes), oth_buf(oth_bytes);
    for (uint32_t j = 0; j < M; ++j) {
        uint32_t gt = base + static_cast<uint32_t>(smc_id) * M + j;
        if (gt >= TOTAL_TILES) break;
        uint32_t token = gt;

        std::fill(self_buf.begin(), self_buf.end(), 0);
        std::fill(oth_buf.begin(), oth_buf.end(), 0);
        uint64_t self_elem0 = static_cast<uint64_t>(token) * FP16_PER_TOKEN;
        self_f.seekg(static_cast<std::streamoff>(self_elem0) * 2, std::ios::beg);
        self_f.read(reinterpret_cast<char*>(self_buf.data()), self_bytes);
        uint64_t oth_elem0 = static_cast<uint64_t>(token) * HEAD_DIM;
        other_f.seekg(static_cast<std::streamoff>(oth_elem0) * 2, std::ios::beg);
        other_f.read(reinterpret_cast<char*>(oth_buf.data()), oth_bytes);

        std::memcpy(&hbm_bytes[in_base + static_cast<uint64_t>(j) * in_w * 16u],
                    self_buf.data(), self_bytes);
        std::memcpy(&hbm_bytes[oth_base + static_cast<uint64_t>(j) * oth_w * 16u],
                    oth_buf.data(), oth_bytes);
    }
}

void RotaryLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    auto it_inp = input_datas.find("input");
    if (it_inp == input_datas.end()) { golden_out.clear(); return; }
    golden_out.assign(it_inp->second.size(), 0);
}

} // namespace lsu
} // namespace aiacc

#include "lnorm_weight_lsu_op.h"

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

LsuComputeDesc LnormWeightLsuOp::default_compute_desc() {
    LsuComputeDesc d;
    d.inputs["input"] = {0, 0, WORDS_PER_TILE};   // self 半行 = 256 word
    d.inputs["other"] = {1, 0, OTHER_SEG_WORDS};  // 单 tile 读 weight 半段 = 256 word
    d.output          = {2, 0, WORDS_PER_TILE};
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> LnormWeightLsuOp::generate_compute_iq_files() const {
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
    params.para_other_bcast_period = 0;   // tile 内纯逐元素(256×256);跨行复用靠共享 other 区

    op::MulOp mul_op;
    auto insts = mul_op.compile(params);
    return insts.get_iq_files();
}

// 驻留连续布局的 HBM 预置(与 assemble_full_case_resident 的偏移完全一致):
//   in_base=0, oth_base=M*256*16, out_base=oth_base+512*16。
//   input 区 tile j: self[gt] 半行(gt=base+smc*M+j; row=gt/2, col=gt%2)
//   other 区: weight[0:4096] = 512 word,只存一份([half0|half1])
//   output 区: 0
void LnormWeightLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t /*seed*/,
                                         std::vector<uint8_t>& hbm_bytes) const {
    const uint32_t M    = env_u32("LNW_M", 126);
    const uint32_t base = env_u32("LNW_BASE_TILE", 0);
    const char* self_p  = std::getenv("LNW_SELF_BIN");
    const char* weight_p= std::getenv("LNW_OTHER_BIN");

    const uint32_t in_w  = WORDS_PER_TILE;          // 256
    const uint32_t out_w = WORDS_PER_TILE;          // 256
    const uint64_t in_base  = 0;
    const uint64_t oth_base = static_cast<uint64_t>(M) * in_w * 16u;
    const uint64_t out_base = oth_base + static_cast<uint64_t>(OTHER_REGION_WORDS) * 16u;
    const uint64_t total    = out_base + static_cast<uint64_t>(M) * out_w * 16u;

    hbm_bytes.assign(static_cast<size_t>(total), 0);

    std::ifstream self_f(self_p ? self_p : "", std::ios::binary);
    std::ifstream w_f(weight_p ? weight_p : "", std::ios::binary);
    if (!self_f || !w_f) {
        std::cerr << "[LnormWeight] ERROR: 打不开 self/weight bin (LNW_SELF_BIN/LNW_OTHER_BIN)\n";
        return;
    }

    // other 区只存一份原始顺序的 weight[0:4096]：
    // [weight前半256 word | weight后半256 word]，所有 SMC 完全相同。
    {
        std::vector<uint8_t> wbuf(static_cast<size_t>(OTHER_REGION_WORDS) * 16u, 0);
        w_f.seekg(0, std::ios::beg);
        w_f.read(reinterpret_cast<char*>(wbuf.data()), wbuf.size());  // 4096 fp16 = 8192 bytes
        std::memcpy(&hbm_bytes[oth_base], wbuf.data(), wbuf.size());
    }

    // input 区:每 tile 半行 self
    const uint32_t tile_bytes = FP16_PER_TILE * 2;   // 2048 fp16 = 4096 bytes
    std::vector<uint8_t> sbuf(tile_bytes);
    for (uint32_t j = 0; j < M; ++j) {
        uint32_t gt = base + static_cast<uint32_t>(smc_id) * M + j;
        if (gt >= TOTAL_TILES) break;
        uint32_t row = gt / TILES_PER_ROW;
        uint32_t col = gt % TILES_PER_ROW;
        uint64_t self_elem0 = static_cast<uint64_t>(row) * DIM + static_cast<uint64_t>(col) * FP16_PER_TILE;
        std::fill(sbuf.begin(), sbuf.end(), 0);
        self_f.seekg(static_cast<std::streamoff>(self_elem0) * 2, std::ios::beg);
        self_f.read(reinterpret_cast<char*>(sbuf.data()), tile_bytes);
        std::memcpy(&hbm_bytes[in_base + static_cast<uint64_t>(j) * in_w * 16u], sbuf.data(), tile_bytes);
    }
}

void LnormWeightLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    auto it = input_datas.find("input");
    if (it == input_datas.end()) { golden_out.clear(); return; }
    golden_out.assign(it->second.size(), 0);
}

} // namespace lsu
} // namespace aiacc

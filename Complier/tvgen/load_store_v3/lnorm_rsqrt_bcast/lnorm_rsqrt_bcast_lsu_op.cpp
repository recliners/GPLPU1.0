#include "lnorm_rsqrt_bcast_lsu_op.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace aiacc {
namespace lsu {

static uint32_t env_u32(const char* name, uint32_t fallback) {
    if (const char* value = std::getenv(name)) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end != value) return static_cast<uint32_t>(parsed);
    }
    return fallback;
}

LsuComputeDesc LnormRsqrtBcastLsuOp::default_compute_desc() {
    LsuComputeDesc desc;
    desc.inputs["input"] = {0, 0, WORDS_PER_TILE};
    desc.inputs["other"] = {1, 0, OTHER_WORDS};
    desc.output = {2, 0, WORDS_PER_TILE};
    desc.num_smc = 8;
    desc.smc_id_en = 7;
    desc.gr_intlv_addr = 0x10000000ULL;
    desc.bulk_mode = true;
    return desc;
}

std::vector<op::IqInstructionFile>
LnormRsqrtBcastLsuOp::generate_compute_iq_files() const {
    op::MulOpParams params;
    params.para_n = 1;
    params.para_c = 1;
    params.para_h = 1;
    params.para_w = FP32_PER_TILE;
    params.para_dtype = op::MulDataType::FP32;
    params.para_input_bank = desc_.inputs.at("input").bank;
    params.para_input_addr =
        static_cast<uint8_t>(desc_.inputs.at("input").word_offset);
    params.para_other_bank = desc_.inputs.at("other").bank;
    params.para_other_addr =
        static_cast<uint8_t>(desc_.inputs.at("other").word_offset);
    params.para_output_bank = desc_.output.bank;
    params.para_output_addr = static_cast<uint8_t>(desc_.output.word_offset);
    params.para_other_bcast_period = BCAST_PERIOD;

    op::MulOp mul_op;
    return mul_op.compile(params).get_iq_files();
}

// 驻留连续布局:
//   in_base=0, oth_base=M*256*16, out_base=oth_base+M*2*16
void LnormRsqrtBcastLsuOp::generate_hbm_data(
    uint8_t smc_id, uint32_t, std::vector<uint8_t>& hbm_bytes) const {
    const uint32_t M = env_u32("LNORM_BCAST_TILES_PER_SIM", 64);
    const uint32_t base = env_u32("LNORM_BCAST_BASE_TILE", 0);
    const char* self_path = std::getenv("LNORM_BCAST_SELF_BIN");
    const char* other_path = std::getenv("LNORM_BCAST_OTHER_BIN");

    const uint32_t in_w = WORDS_PER_TILE;
    const uint32_t oth_w = OTHER_WORDS;
    const uint32_t out_w = WORDS_PER_TILE;
    const uint64_t in_base = 0;
    const uint64_t oth_base = static_cast<uint64_t>(M) * in_w * 16u;
    const uint64_t out_base = oth_base + static_cast<uint64_t>(M) * oth_w * 16u;
    const uint64_t total = out_base + static_cast<uint64_t>(M) * out_w * 16u;
    hbm_bytes.assign(static_cast<size_t>(total), 0);

    std::ifstream self_file(self_path ? self_path : "", std::ios::binary);
    std::ifstream other_file(other_path ? other_path : "", std::ios::binary);
    if (!self_file || !other_file) {
        std::cerr << "[LnormRsqrtBcast] cannot open input bins\n";
        return;
    }

    std::vector<uint8_t> self_tile(FP32_PER_TILE * sizeof(float));
    for (uint32_t local = 0; local < M; ++local) {
        const uint32_t global =
            base + static_cast<uint32_t>(smc_id) * M + local;
        if (global >= TOTAL_TILES) break;
        const uint32_t row = global / TILES_PER_ROW;

        self_file.seekg(
            static_cast<std::streamoff>(global) * FP32_PER_TILE * sizeof(float),
            std::ios::beg);
        self_file.read(reinterpret_cast<char*>(self_tile.data()),
                       self_tile.size());

        float scalar = 0.0f;
        other_file.seekg(
            static_cast<std::streamoff>(row) * sizeof(float), std::ios::beg);
        other_file.read(reinterpret_cast<char*>(&scalar), sizeof(float));

        std::memcpy(&hbm_bytes[in_base + static_cast<uint64_t>(local) * in_w * 16u],
                    self_tile.data(), self_tile.size());
        const uint64_t oth_addr =
            oth_base + static_cast<uint64_t>(local) * oth_w * 16u;
        for (uint32_t lane = 0; lane < 4; ++lane) {
            std::memcpy(&hbm_bytes[oth_addr + lane * sizeof(float)],
                        &scalar, sizeof(float));
        }
    }
}

void LnormRsqrtBcastLsuOp::generate_golden_for_smc(
    uint8_t,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    const auto input_it = input_datas.find("input");
    if (input_it == input_datas.end()) {
        golden_out.clear();
        return;
    }
    golden_out.assign(input_it->second.size(), 0);
}

} // namespace lsu
} // namespace aiacc

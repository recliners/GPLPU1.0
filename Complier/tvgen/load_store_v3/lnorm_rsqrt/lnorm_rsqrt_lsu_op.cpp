#include "lnorm_rsqrt_lsu_op.h"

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

LsuComputeDesc LnormRsqrtLsuOp::default_compute_desc() {
    LsuComputeDesc d;
    d.inputs["input"] = {0, 0, WORDS_PER_TILE};   // self 段
    d.inputs["other"] = {1, 0, WORDS_PER_TILE};   // 行标量已在 HBM 铺满 512 份
    d.output          = {2, 0, WORDS_PER_TILE};
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> LnormRsqrtLsuOp::generate_compute_iq_files() const {
    op::MulOpParams params;
    params.para_n = 1;
    params.para_c = 1;
    params.para_h = 1;
    params.para_w = desc_.output.word_count * 4;   // 256*4 = 1024 fp32
    params.para_dtype = op::MulDataType::FP32;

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
    params.para_other_bcast_period = 0;   // other 已在内存铺满,纯逐元素乘

    op::MulOp mul_op;
    auto insts = mul_op.compile(params);
    return insts.get_iq_files();
}

// 多-tile:一次仿真 K 个 tile,把 self/other 按三段布局铺进 HBM。
// tile j(local):global gt = base + smc*K + j;row = gt / TILES_PER_ROW。
//   input  @ j*tile_stride + 0            : self[gt] 的 1024 fp32
//   other  @ j*tile_stride + 256 word     : other[row] 复制 1024 份(纯逐元素)
//   output @ j*tile_stride + 512 word     : 0
void LnormRsqrtLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t /*seed*/,
                                        std::vector<uint8_t>& hbm_bytes) const {
    const uint32_t K    = env_u32("LNORM_TILES_PER_SIM", 80);
    const uint32_t base = env_u32("LNORM_BASE_TILE", 0);
    const char* self_p  = std::getenv("LNORM_SELF_BIN");
    const char* other_p = std::getenv("LNORM_OTHER_BIN");

    const uint64_t tile_stride = tile_stride_bytes();          // 768*16 bytes
    const uint64_t in_off  = input_gr_base("input");            // 0
    const uint64_t oth_off = input_gr_base("other");            // 4096
    const uint64_t out_off = store_gr_base();                   // 8192

    hbm_bytes.assign(static_cast<size_t>(K) * tile_stride, 0);

    std::ifstream self_f(self_p ? self_p : "", std::ios::binary);
    std::ifstream other_f(other_p ? other_p : "", std::ios::binary);
    if (!self_f || !other_f) {
        std::cerr << "[LnormRsqrt] ERROR: 打不开 self/other bin (LNORM_SELF_BIN/LNORM_OTHER_BIN)\n";
        return;
    }

    std::vector<float> self_tile(FP32_PER_TILE);
    for (uint32_t j = 0; j < K; ++j) {
        uint32_t gt = base + static_cast<uint32_t>(smc_id) * K + j;
        if (gt >= TOTAL_TILES) break;
        uint32_t row = gt / TILES_PER_ROW;

        // self 段
        self_f.seekg(static_cast<std::streamoff>(gt) * FP32_PER_TILE * 4, std::ios::beg);
        self_f.read(reinterpret_cast<char*>(self_tile.data()), FP32_PER_TILE * 4);

        // 行标量
        float scalar = 0.0f;
        other_f.seekg(static_cast<std::streamoff>(row) * 4, std::ios::beg);
        other_f.read(reinterpret_cast<char*>(&scalar), 4);

        uint64_t j_off = static_cast<uint64_t>(j) * tile_stride;
        uint64_t in_base  = j_off + in_off;
        uint64_t oth_base = j_off + oth_off;
        for (uint32_t e = 0; e < FP32_PER_TILE; ++e) {
            std::memcpy(&hbm_bytes[in_base  + e * 4], &self_tile[e], 4);
            std::memcpy(&hbm_bytes[oth_base + e * 4], &scalar, 4);
        }
        (void)out_off;   // output 段保持 0
    }
}

void LnormRsqrtLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    // 多-tile 校验从 HBM dump 读,这里仅为满足基类接口:逐元素乘。
    auto it_inp = input_datas.find("input");
    auto it_oth = input_datas.find("other");
    if (it_inp == input_datas.end() || it_oth == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& inp = it_inp->second;
    const auto& oth = it_oth->second;
    uint32_t n = static_cast<uint32_t>(std::min(inp.size(), oth.size()) / 4);
    golden_out.resize(n * 4);
    for (uint32_t i = 0; i < n; ++i) {
        float a, b;
        std::memcpy(&a, &inp[i * 4], 4);
        std::memcpy(&b, &oth[i * 4], 4);
        float r = a * b;
        std::memcpy(&golden_out[i * 4], &r, 4);
    }
}

} // namespace lsu
} // namespace aiacc

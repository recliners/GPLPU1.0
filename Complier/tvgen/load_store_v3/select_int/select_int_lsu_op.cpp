#include "select_int_lsu_op.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ostream>
#include <random>

#include "../../app/fp16_utils.h"

namespace aiacc {
namespace lsu {

namespace {

void write_u16_le(std::vector<uint8_t>& out, size_t off, uint16_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(std::vector<uint8_t>& out, size_t off, uint32_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_fp32(std::vector<uint8_t>& out, size_t off, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    write_u32_le(out, off, bits);
}

uint32_t effective_output_bytes(uint32_t configured_bytes,
                                uint16_t output_words) {
    if (configured_bytes != 0) return configured_bytes;
    return static_cast<uint32_t>(output_words) * 16u;
}

} // namespace

LsuComputeDesc SelectIntLsuOp::default_compute_desc(uint16_t input_words,
                                                    uint16_t output_words,
                                                    uint16_t /*source_offset_words*/) {
    if (const char* e = std::getenv("LSU_WC")) {
        int v = std::atoi(e);
        if (v > 0 && v <= 255) {
            input_words = static_cast<uint16_t>(v);
            output_words = static_cast<uint16_t>(v);
        }
    }
    LsuComputeDesc d;
    // LLAMA select_int is lowered as a DDR slice load: the selected source
    // window is loaded directly into the output UR bank, then stored back.
    d.inputs["input"] = {2, 0, input_words};
    d.output = {2, 0, output_words};
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> SelectIntLsuOp::generate_compute_iq_files() const {
    // The reliable v4.19 DDR implementation for LLAMA select_int performs the
    // selection in the load address.  No SMC arithmetic/UR-copy stage is needed.
    // The old UVR_WDATA0 direct copy path is intentionally not used here.
    return {};
}

// 填单个输入端口（"input"）的数据：按 dtype_ 生成 fp16/int32/fp32。
// int32 时受 output_bytes_ 限长（只填 DDR 实际有效的字节），其余 dtype 填满整段。
void SelectIntLsuOp::fill_port_bytes(const PortInfo& port,
                                     std::mt19937& rng,
                                     std::vector<uint8_t>& out) const {
    out.assign(static_cast<size_t>(port.word_count) * 16u, 0);

    if (dtype_ == app::AppDataType::FLOAT16) {
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (size_t off = 0; off + 1 < out.size(); off += 2) {
            write_u16_le(out, off, app::float32_to_float16(dist(rng)));
        }
        return;
    }

    if (dtype_ == app::AppDataType::INT32) {
        std::uniform_int_distribution<int32_t> dist(-100000, 100000);
        size_t fill_bytes = out.size();
        if (output_bytes_ != 0) {
            fill_bytes = std::min(fill_bytes, static_cast<size_t>(output_bytes_));
        }
        for (size_t off = 0; off + 3 < fill_bytes; off += 4) {
            write_u32_le(out, off, static_cast<uint32_t>(dist(rng)));
        }
        return;
    }

    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t off = 0; off + 3 < out.size(); off += 4) {
        write_fp32(out, off, dist(rng));
    }
}

// 覆写 HBM 数据生成：bulk 对齐布局下把 input 段放到 input_gr_base("input")，
// 数据按 dtype_ 生成（自包含实现，不依赖基类 per-port 回调钩子）。
void SelectIntLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                       std::vector<uint8_t>& hbm_bytes) const {
    std::mt19937 rng(seed + smc_id * 1000);

    // bulk：每段放在 input_gr_base(name) 对齐基址，段间空隙补 0。
    uint64_t total = 0;
    for (auto& [name, port] : desc_.inputs) {
        total = std::max(total, input_gr_base(name) +
                                static_cast<uint64_t>(port.word_count) * 16u);
    }
    hbm_bytes.assign(static_cast<size_t>(total), 0);

    for (auto& [name, port] : desc_.inputs) {
        std::vector<uint8_t> seg;
        fill_port_bytes(port, rng, seg);
        const uint64_t base = input_gr_base(name);
        const size_t copy_bytes = std::min(seg.size(),
                                           static_cast<size_t>(hbm_bytes.size() - base));
        std::copy(seg.begin(), seg.begin() + copy_bytes, hbm_bytes.begin() + base);
    }
}

void SelectIntLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {

    auto it = input_datas.find("input");
    if (it == input_datas.end()) {
        golden_out.clear();
        return;
    }

    const auto& inp = it->second;
    // The HBM input window already starts at the selected tensor slice.
    const size_t src_off = 0;
    const size_t out_bytes = effective_output_bytes(output_bytes_, desc_.output.word_count);
    const size_t out_lines = static_cast<size_t>(desc_.output.word_count) * 16u;
    // This file is also used as final-UR golden by RTL compare.  The DDR
    // operator output is the first out_words lines, but the UR bank keeps the
    // whole loaded source window after store.
    golden_out.assign(std::max(inp.size(), std::max(out_bytes, out_lines)), 0);
    if (src_off >= inp.size()) {
        return;
    }
    const size_t copy_bytes = inp.size() - src_off;
    std::copy(inp.begin() + src_off, inp.begin() + src_off + copy_bytes, golden_out.begin());
}

} // namespace lsu
} // namespace aiacc

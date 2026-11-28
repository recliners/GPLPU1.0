#include "cat_lsu_op.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "fp16_utils.h"
#include "iq/iq_id_defs.h"

namespace aiacc {
namespace lsu {
namespace {

void append_files(std::vector<op::IqInstructionFile>& out,
                  std::vector<op::IqInstructionFile>&& files) {
    for (auto& f : files) out.push_back(std::move(f));
}

std::string env_or_empty(const char* key) {
    const char* v = std::getenv(key);
    return v ? std::string(v) : std::string();
}

uint32_t env_u32(const char* key, uint32_t def) {
    const char* v = std::getenv(key);
    if (!v || !*v) return def;
    return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
}

// Read half-heads [head_base, head_base+HEADS) of token from (T,32,64) FP16 bin.
bool load_token_half_heads(const std::string& path, uint32_t token,
                           uint32_t head_base, std::vector<uint8_t>& out_bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const std::streamoff sz = in.tellg();
    in.seekg(0, std::ios::beg);
    if (sz <= 0) return false;
    std::vector<uint8_t> all(static_cast<size_t>(sz));
    in.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(all.size()));
    if (!in && !in.eof()) return false;

    constexpr uint32_t FULL_HEADS = 32;
    const size_t token_bytes =
        static_cast<size_t>(FULL_HEADS) * CatLsuOp::HEAD_DIM_HALF * sizeof(uint16_t);
    if (all.size() < (static_cast<size_t>(token) + 1u) * token_bytes) return false;
    if (head_base + CatLsuOp::HEADS > FULL_HEADS) return false;

    out_bytes.assign(CatLsuOp::A_WORDS * 16u, 0);
    const size_t src0 = static_cast<size_t>(token) * token_bytes +
                        static_cast<size_t>(head_base) * CatLsuOp::HEAD_DIM_HALF *
                            sizeof(uint16_t);
    const size_t nbytes =
        static_cast<size_t>(CatLsuOp::HEADS) * CatLsuOp::HEAD_DIM_HALF * sizeof(uint16_t);
    std::memcpy(out_bytes.data(), all.data() + src0, nbytes);
    return true;
}

bool find_dump_bins(const std::string& dump_dir, std::string& a_path,
                    std::string& b_path) {
    const char* pairs[][2] = {
        {"00000-1x32x64xfloat16-tensors.0.bin",
         "00001-1x32x64xfloat16-tensors.1.bin"},
        {"00000-1147x32x64xfloat16-tensors.0.bin",
         "00001-1147x32x64xfloat16-tensors.1.bin"},
    };
    for (auto& p : pairs) {
        const std::string ap = dump_dir + "/" + p[0];
        const std::string bp = dump_dir + "/" + p[1];
        std::ifstream fa(ap, std::ios::binary);
        std::ifstream fb(bp, std::ios::binary);
        if (fa && fb) {
            a_path = ap;
            b_path = bp;
            return true;
        }
    }
    return false;
}

} // namespace

LsuComputeDesc CatLsuOp::default_compute_desc() {
    LsuComputeDesc d;
    d.inputs["input_a"] = {0, 0, static_cast<uint16_t>(A_WORDS)};
    d.inputs["input_b"] = {1, 0, static_cast<uint16_t>(B_WORDS)};
    d.output = {UR_BANK, 0, static_cast<uint16_t>(Y_WORDS)};
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> CatLsuOp::generate_load_iq_files() const {
    std::vector<op::IqInstructionFile> out;
    const uint64_t gr_a = input_gr_base("input_a");
    const uint64_t gr_b = input_gr_base("input_b");

    {
        op::LsuLoadParams p = build_load_params(UR_BANK, 0, WORDS_PER_HALF, 0);
        p.para_ur_addr = 0;
        p.para_ur_wr_line_cnt = 0;
        p.para_gr_base_addr = 0;
        p.para_ldb_embed = 1;
        p.para_ldb_loops = static_cast<uint16_t>(HEADS - 1);
        p.para_ldb_inc = LDB_UR_INC;
        p.para_ldb_inc_embed = 0;
        p.para_ldb_embed_end = 0;
        p.para_ldbaxi_embed = 1;
        p.para_ldbaxi_loops = static_cast<uint16_t>(HEADS - 1);
        p.para_ldbaxi_inc = LDBAXI_GR_INC;
        p.para_ldbaxi_inc_embed = 0;
        p.para_ldbaxi_embed_end = 0;
        p.para_brst = 0;
        p.para_inst_id = 0;
        append_files(out, op::emit_load_iq_files(p));
    }

    {
        op::LsuLoadParams p =
            build_load_params(UR_BANK, 0, WORDS_PER_HALF, gr_a);
        p.para_ur_wr_line_cnt = static_cast<uint8_t>(WORDS_PER_HALF);
        p.para_ldb_embed = 0;
        p.para_ldb_loops = 0;
        p.para_ldb_inc = 0;
        p.para_ldb_inc_embed = 0x01;
        p.para_ldb_embed_end = 0;
        p.para_ldbaxi_embed = 0;
        p.para_ldbaxi_loops = 0;
        p.para_ldbaxi_inc = 0;
        p.para_ldbaxi_inc_embed = 0x01;
        p.para_ldbaxi_embed_end = 0;
        p.para_brst = static_cast<uint8_t>((WORDS_PER_HALF - 1) & 0x0F);
        p.para_inst_id = 0;
        append_files(out, op::emit_load_iq_files(p));
    }

    {
        op::LsuLoadParams p =
            build_load_params(UR_BANK, WORDS_PER_HALF, WORDS_PER_HALF, gr_b);
        p.para_ur_wr_line_cnt = static_cast<uint8_t>(WORDS_PER_HALF);
        p.para_ldb_embed = 0;
        p.para_ldb_loops = 0;
        p.para_ldb_inc = 0;
        p.para_ldb_inc_embed = 0x01;
        p.para_ldb_embed_end = 0x01;
        p.para_ldbaxi_embed = 0;
        p.para_ldbaxi_loops = 0;
        p.para_ldbaxi_inc = 0;
        p.para_ldbaxi_inc_embed = 0x01;
        p.para_ldbaxi_embed_end = 0x01;
        p.para_brst = static_cast<uint8_t>((WORDS_PER_HALF - 1) & 0x0F);
        p.para_inst_id = 1;
        append_files(out, op::emit_load_iq_files(p));
    }

    return out;
}

std::vector<op::IqInstructionFile> CatLsuOp::generate_compute_iq_files() const {
    return {};
}

std::vector<op::IqInstructionFile> CatLsuOp::generate_store_iq_files() const {
    std::vector<op::IqInstructionFile> out;
    // 64-word chunks: more stable across tile-boundary cfg_rst (see multitile LSU note).
    constexpr uint16_t kChunk = 64;
    const uint64_t gr0 = store_gr_base();
    for (uint16_t done = 0; done < static_cast<uint16_t>(Y_WORDS); done += kChunk) {
        const uint16_t wc =
            std::min<uint16_t>(kChunk, static_cast<uint16_t>(Y_WORDS - done));
        append_bulk_store(out, UR_BANK, done, wc, gr0 + static_cast<uint64_t>(done) * 16u);
    }
    return out;
}

void CatLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                 std::vector<uint8_t>& hbm_bytes) const {
    const uint32_t M = env_u32("CAT_TILES_PER_SIM", 1);
    const uint32_t base = env_u32("CAT_BASE_TILE", 0);
    const uint32_t total = env_u32("CAT_TOTAL_TILES", M);

    // 布局基址按流程区分：
    // - M<=1（LCS/multistage，run_rtl_test_v3.sh）：LDB（generate_load_iq_files）
    //   与 golden 提取（assemble 的 input_gr_base 切片）都按 4096 对齐槽位寻址
    //   （A@slot0、B@slot1），与通用 bulk 布局一致；Y 由 STB 写到 store_gr_base()，
    //   init 里不预留 Y 区。此前紧排 [A|B|Y] 让 B 落在 2048，而 LDB/golden 都
    //   从 4096 取数——取到的是 Y 区全零，B 通路从未被真实数据验证（空转通过）。
    // - M>1（resident 多 tile，run_cat_part.sh）：保持紧排 [A×M | B×M | Y×M]，
    //   其 LDB 按紧排基址寻址，行为不变。
    const bool resident = (M > 1);
    const uint64_t a_tile_b = static_cast<uint64_t>(A_WORDS) * 16u;
    const uint64_t b_tile_b = static_cast<uint64_t>(B_WORDS) * 16u;
    const uint64_t y_tile_b = static_cast<uint64_t>(Y_WORDS) * 16u;
    const uint64_t a_base = resident ? 0 : input_gr_base("input_a");
    const uint64_t b_base = resident ? static_cast<uint64_t>(M) * a_tile_b
                                     : input_gr_base("input_b");
    const uint64_t y_base = b_base + static_cast<uint64_t>(M) * b_tile_b;
    const uint64_t total_bytes = resident
        ? y_base + static_cast<uint64_t>(M) * y_tile_b
        : std::max<uint64_t>(a_base + static_cast<uint64_t>(M) * a_tile_b,
                             b_base + static_cast<uint64_t>(M) * b_tile_b);

    hbm_bytes.assign(static_cast<size_t>(total_bytes), 0);

    const std::string dump_dir = env_or_empty("CAT_DUMP_DIR");
    std::string a_path, b_path;
    const bool have_dump = !dump_dir.empty() && find_dump_bins(dump_dir, a_path, b_path);

    auto place_ab = [&](uint32_t j, const std::vector<uint8_t>& a,
                        const std::vector<uint8_t>& b) {
        const size_t ao =
            static_cast<size_t>(a_base + static_cast<uint64_t>(j) * a_tile_b);
        const size_t bo =
            static_cast<size_t>(b_base + static_cast<uint64_t>(j) * b_tile_b);
        std::memcpy(&hbm_bytes[ao], a.data(), a.size());
        std::memcpy(&hbm_bytes[bo], b.data(), b.size());
    };

    if (have_dump) {
        for (uint32_t j = 0; j < M; ++j) {
            const uint32_t gt = base + static_cast<uint32_t>(smc_id) * M + j;
            if (gt >= total) continue;
            const uint32_t token = gt / 2u;
            const uint32_t head_base = (gt % 2u) * HEADS;
            std::vector<uint8_t> a, b;
            if (!load_token_half_heads(a_path, token, head_base, a) ||
                !load_token_half_heads(b_path, token, head_base, b)) {
                std::cerr << "[cat] dump load fail gt=" << gt << " token=" << token
                          << " head_base=" << head_base << "\n";
                continue;
            }
            place_ab(j, a, b);
        }
        if (smc_id == 0) {
            std::cout << "[cat] resident dump: dir=" << dump_dir << " M=" << M
                      << " base=" << base << " total=" << total
                      << " a_base=" << a_base << " b_base=" << b_base
                      << " y_base=" << y_base << " (Y zero-filled)\n";
        }
        return;
    }

    std::mt19937 rng(seed + static_cast<uint32_t>(smc_id) * 1000u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (uint32_t j = 0; j < M; ++j) {
        std::vector<uint8_t> a(A_WORDS * 16u, 0), b(B_WORDS * 16u, 0);
        for (uint32_t h = 0; h < HEADS; ++h) {
            for (uint32_t e = 0; e < HEAD_DIM_HALF; ++e) {
                const size_t off =
                    (static_cast<size_t>(h) * HEAD_DIM_HALF + e) * 2u;
                const uint16_t ha = app::float32_to_float16(dist(rng));
                const uint16_t hb = app::float32_to_float16(dist(rng));
                std::memcpy(&a[off], &ha, sizeof(ha));
                std::memcpy(&b[off], &hb, sizeof(hb));
            }
        }
        place_ab(j, a, b);
    }
}

void CatLsuOp::generate_golden_for_smc(
    uint8_t,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    const auto& a = input_datas.at("input_a");
    const auto& b = input_datas.at("input_b");
    golden_out.assign(Y_WORDS * 16u, 0);
    for (uint32_t h = 0; h < HEADS; ++h) {
        const size_t a_off = static_cast<size_t>(h) * WORDS_PER_HALF * 16u;
        const size_t b_off = static_cast<size_t>(h) * WORDS_PER_HALF * 16u;
        const size_t y_off = static_cast<size_t>(h) * WORDS_PER_FULL * 16u;
        std::memcpy(&golden_out[y_off], &a[a_off], WORDS_PER_HALF * 16u);
        std::memcpy(&golden_out[y_off + WORDS_PER_HALF * 16u], &b[b_off],
                    WORDS_PER_HALF * 16u);
    }
}

} // namespace lsu
} // namespace aiacc

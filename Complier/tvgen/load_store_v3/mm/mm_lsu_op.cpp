#include "mm_lsu_op.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

#include "../../app/fp16_utils.h"
#include "../../iq/iq_id_defs.h"
#include "../../op/common/lsu_emit.h"

namespace aiacc {
namespace lsu {

namespace {

void mkdir_p(const std::string& path) {
    (void)system((std::string("mkdir -p \"") + path + "\"").c_str());
}

void write_hex_file(const std::string& path, const std::vector<uint8_t>& data,
                    uint32_t line_width_bytes) {
    std::ofstream ofs(path);
    if (!ofs) return;
    const uint32_t lines = static_cast<uint32_t>(data.size()) / line_width_bytes;
    for (uint32_t l = 0; l < lines; ++l) {
        for (int b = static_cast<int>(line_width_bytes) - 1; b >= 0; --b) {
            const uint8_t byte = data[l * line_width_bytes + static_cast<uint32_t>(b)];
            ofs << std::hex << std::setfill('0') << std::setw(2)
                << static_cast<unsigned>(byte);
        }
        ofs << "\n";
    }
}

void write_zero_bank(const std::string& path, uint32_t lines) {
    std::ofstream ofs(path);
    if (!ofs) return;
    const std::string zero_line(32, '0');
    for (uint32_t i = 0; i < lines; ++i) {
        ofs << zero_line << "\n";
    }
}

void write_bank_with_prefix(const std::string& path, const std::vector<uint8_t>& prefix,
                            uint32_t total_lines) {
    std::vector<uint8_t> bank(total_lines * 16u, 0u);
    const size_t n = std::min(prefix.size(), bank.size());
    std::copy(prefix.begin(), prefix.begin() + static_cast<ptrdiff_t>(n), bank.begin());
    write_hex_file(path, bank, 16);
}

std::string iq_filename_from_name(uint32_t /*id*/, const std::string& raw_name) {
    if (raw_name == "ldbaxi") return "ldb_axi";
    if (raw_name == "stbaxi") return "stb_axi";
    if (raw_name == "ur_rdata_0") return "ur-r0";
    if (raw_name == "ur_rdata_1") return "ur-r1";
    if (raw_name == "ur_rdata_2") return "ur-r2";
    if (raw_name == "ur_rdata_3") return "ur-r3";
    if (raw_name == "ur_wdata_0") return "ur-w0";
    if (raw_name == "ur_wdata_1") return "ur-w1";
    if (raw_name == "ur_wdata_2") return "ur-w2";
    if (raw_name == "ur_wdata_3") return "ur-w3";
    return raw_name;
}

std::string iq_queue_key(const op::IqInstructionFile& f) {
    return std::to_string(f.para_iq_id) + ":" + std::to_string(f.para_width_bits);
}

void iq_strip_jump_end(op::IqInstructionFile& f) {
    const size_t inst_bytes = (static_cast<size_t>(f.para_width_bits) + 7u) / 8u;
    if (inst_bytes > 0 && f.para_data.size() >= inst_bytes) {
        f.para_data.resize(f.para_data.size() - inst_bytes);
    }
}

void iq_push_idle_file(std::vector<op::IqInstructionFile>& iqs, const op::IqInstructionFile& ref,
                       uint16_t cycles) {
    if (cycles == 0) return;
    op::IqInstructionFile idle = ref;
    idle.para_data = op::make_iq_idle_instruction(ref.para_width_bits, cycles);
    iqs.push_back(std::move(idle));
}

void write_iq_hex_files(const std::string& dir,
                        const std::vector<op::IqInstructionFile>& load_iqs,
                        const std::vector<op::IqInstructionFile>& compute_iqs,
                        const std::vector<op::IqInstructionFile>& store_iqs = {}) {
    struct IqFileEntry {
        std::vector<uint8_t> data;
        uint32_t width_bits{0};
    };
    std::map<std::string, IqFileEntry> file_map;
    auto collect_iq = [&](const std::vector<op::IqInstructionFile>& files) {
        for (auto& f : files) {
            std::string fname = iq_filename_from_name(f.para_iq_id, f.para_iq_name);
            auto& entry = file_map[fname];
            entry.data.insert(entry.data.end(), f.para_data.begin(), f.para_data.end());
            if (entry.width_bits == 0) entry.width_bits = f.para_width_bits;
        }
    };
    collect_iq(load_iqs);
    collect_iq(compute_iqs);
    collect_iq(store_iqs);

    mkdir_p(dir);
    for (auto& [fname, entry] : file_map) {
        std::string path = dir + "/iq_" + fname + ".hex";
        std::ofstream ofs(path);
        if (!ofs) continue;
        const uint32_t inst_bytes = (entry.width_bits + 7) / 8;
        const uint32_t num_insts = static_cast<uint32_t>(entry.data.size()) / inst_bytes;
        for (uint32_t n = 0; n < num_insts; ++n) {
            for (uint32_t b = 0; b < inst_bytes; ++b) {
                ofs << std::hex << std::setfill('0') << std::setw(2)
                    << static_cast<unsigned>(entry.data[n * inst_bytes + b]);
            }
            ofs << "\n";
        }
    }
}

}  // namespace

namespace {

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return static_cast<bool>(ifs);
}

}  // namespace

uint32_t MmLsuOp::m_rows() const {
    if (const char* e = std::getenv("MM_M")) {
        const int v = std::atoi(e);
        if (v == 1 || v == 8) return static_cast<uint32_t>(v);
    }
    return 8u;
}

bool MmLsuOp::is_fp16() const {
    if (const char* e = std::getenv("MM_QUANT")) {
        if (std::strcmp(e, "fp16") == 0 || std::strcmp(e, "FP16") == 0) return true;
    }
    return false;
}

uint32_t MmLsuOp::k_chunk() const {
    return is_m1() ? op::kMmM1KTile : op::kMmM8KChunk;
}

uint32_t MmLsuOp::a_words_per_smc() const {
    // M=1/M=8：2-word 间插后均为 4 word/SMC（M=1 靠 shiftup 广播补齐）。
    return 4u;
}

uint32_t MmLsuOp::b_words_per_smc() const {
    if (is_fp16()) {
        // fp16×fp16 v1：仅 M=8；32×32 fp16 → 128B×32 / 8 SMC = 16 word/SMC。
        if (is_m1()) {
            throw std::runtime_error("MmLsuOp: MM_QUANT=fp16 does not support M=1 yet");
        }
        return 16u;
    }
    // M=1：256×32 int4 → 256 个 128b word / 8 SMC = 32 word/SMC。
    return is_m1() ? 32u : 4u;
}

uint32_t MmLsuOp::out_words() const { return is_m1() ? 1u : 8u; }

void MmLsuOp::ensure_external_loaded() const {
    if (ext_.attempted) return;
    ext_.attempted = true;
    const char* dir_env = std::getenv("MM_TENSOR_DIR");
    if (!dir_env || dir_env[0] == '\0') return;

    const std::string dir(dir_env);
    const uint32_t kTot = k_total();
    const size_t kARows = static_cast<size_t>(m_rows());
    constexpr size_t kNCols = 64u;

    std::vector<uint8_t> raw_a;
    std::vector<uint8_t> raw_bq;
    std::vector<uint8_t> raw_zp;
    std::vector<uint8_t> raw_sc;
    const std::string a_pref = is_m1() ? "a_1x" : "a_8x";
    if (!read_file_bytes(dir + "/" + a_pref + "4096_f32.bin", raw_a) &&
        !read_file_bytes(dir + "/" + a_pref + std::to_string(kTot) + "_f32.bin", raw_a) &&
        !(is_m1() && read_file_bytes(dir + "/a_8x" + std::to_string(kTot) + "_f32.bin", raw_a))) {
        std::cerr << "[MmLsuOp] WARN: MM_TENSOR_DIR set but A bin missing under " << dir
                  << std::endl;
        return;
    }
    // M=1 若误读到 8×K 文件，只取第一行。
    size_t expect_a = kARows * kTot * sizeof(float);
    if (is_m1() && raw_a.size() == 8u * kTot * sizeof(float)) {
        expect_a = 8u * kTot * sizeof(float);
    }
    if (raw_a.size() != expect_a && raw_a.size() != kARows * kTot * sizeof(float)) {
        std::cerr << "[MmLsuOp] WARN: A size mismatch got=" << raw_a.size()
                  << " expect=" << (kARows * kTot * sizeof(float)) << std::endl;
        return;
    }
    if (is_m1() && raw_a.size() == 8u * kTot * sizeof(float)) {
        ext_.a.resize(kTot);
        std::memcpy(ext_.a.data(), raw_a.data(), kTot * sizeof(float));
    } else {
        ext_.a.resize(kARows * kTot);
        std::memcpy(ext_.a.data(), raw_a.data(), kARows * kTot * sizeof(float));
    }

    // fp16×fp16：稠密 B 为 K×64 f32；无 zp/scale。
    if (is_fp16()) {
        std::vector<uint8_t> raw_b;
        const std::string b_name =
            dir + "/b_" + std::to_string(kTot) + "x" + std::to_string(kNCols) + "_f32.bin";
        if (!read_file_bytes(b_name, raw_b)) {
            std::cerr << "[MmLsuOp] WARN: missing " << b_name << std::endl;
            return;
        }
        const size_t expect_b = static_cast<size_t>(kTot) * kNCols * sizeof(float);
        if (raw_b.size() != expect_b) {
            std::cerr << "[MmLsuOp] WARN: B fp32 size mismatch got=" << raw_b.size()
                      << " expect=" << expect_b << std::endl;
            return;
        }
        ext_.b_fp32.resize(static_cast<size_t>(kTot) * kNCols);
        std::memcpy(ext_.b_fp32.data(), raw_b.data(), expect_b);
        ext_.bq.clear();
        ext_.zp.clear();
        ext_.scale.clear();
        ext_.group_size = 1u;
        ext_.num_groups = 1u;
        ext_.valid = true;
        std::cout << "[MmLsuOp] Loaded external fp16 tensors from " << dir << " (K=" << kTot
                  << ", Npack=64)" << std::endl;
        return;
    }

    const std::string bq_name =
        dir + "/bq_" + std::to_string(kTot) + "x" + std::to_string(kNCols) + "_u4.bin";
    if (!read_file_bytes(bq_name, raw_bq)) {
        std::cerr << "[MmLsuOp] WARN: missing " << bq_name << std::endl;
        return;
    }
    const size_t expect_bq = static_cast<size_t>(kTot) * kNCols;
    if (raw_bq.size() != expect_bq) {
        std::cerr << "[MmLsuOp] WARN: Bq size mismatch" << std::endl;
        return;
    }
    ext_.bq = std::move(raw_bq);

    if (const char* gs = std::getenv("MM_GROUP_SIZE")) {
        const int v = std::atoi(gs);
        if (v > 0) ext_.group_size = static_cast<uint32_t>(v);
    }
    if (kTot % ext_.group_size != 0) {
        std::cerr << "[MmLsuOp] WARN: K_TOTAL not divisible by group_size" << std::endl;
        return;
    }
    ext_.num_groups = kTot / ext_.group_size;

    const std::string zp_name = dir + "/zp_" + std::to_string(ext_.num_groups) + "x" +
                                std::to_string(kNCols) + "_u4.bin";
    const std::string sc_name = dir + "/scale_" + std::to_string(ext_.num_groups) + "x" +
                                std::to_string(kNCols) + "_f16.bin";
    if (!read_file_bytes(zp_name, raw_zp) || !read_file_bytes(sc_name, raw_sc)) {
        std::cerr << "[MmLsuOp] WARN: missing zp/scale under " << dir << std::endl;
        return;
    }
    const size_t expect_zp = static_cast<size_t>(ext_.num_groups) * kNCols;
    const size_t expect_sc = expect_zp * sizeof(uint16_t);
    if (raw_zp.size() != expect_zp || raw_sc.size() != expect_sc) {
        std::cerr << "[MmLsuOp] WARN: zp/scale size mismatch" << std::endl;
        return;
    }
    ext_.zp = std::move(raw_zp);
    ext_.scale.assign(expect_zp, 0.0f);
    for (size_t i = 0; i < expect_zp; ++i) {
        uint16_t h = static_cast<uint16_t>(raw_sc[i * 2 + 0]) |
                     (static_cast<uint16_t>(raw_sc[i * 2 + 1]) << 8);
        ext_.scale[i] = app::float16_to_float32(h);
    }
    ext_.valid = true;
    std::cout << "[MmLsuOp] Loaded external tensors from " << dir << " (K=" << kTot
              << ", groups=" << ext_.num_groups << ", group_size=" << ext_.group_size << ")"
              << std::endl;
}

LsuComputeDesc MmLsuOp::default_compute_desc() {
    LsuComputeDesc d;
    // 静态入口：按 MM_M / MM_QUANT 选 word 数（与实例方法口径一致）。
    uint32_t m = 8u;
    if (const char* e = std::getenv("MM_M")) {
        const int v = std::atoi(e);
        if (v == 1 || v == 8) m = static_cast<uint32_t>(v);
    }
    bool fp16 = false;
    if (const char* e = std::getenv("MM_QUANT")) {
        fp16 = (std::strcmp(e, "fp16") == 0 || std::strcmp(e, "FP16") == 0);
    }
    if (fp16 && m == 1u) {
        throw std::runtime_error("MmLsuOp::default_compute_desc: MM_QUANT=fp16 + M=1 not supported yet");
    }
    const uint16_t a_w = 4u;  // M=1/M=8 间插后均为 4 word/SMC
    const uint16_t b_w = fp16 ? 16u : static_cast<uint16_t>(m == 1u ? 32u : 4u);
    const uint16_t out_w = static_cast<uint16_t>(m == 1u ? 1u : 8u);
    d.inputs["a_tensor"] = {0, 0, a_w};
    d.inputs["b_tensor"] = {1, 0, b_w};
    if (!fp16) {
        // GPTQ：zp→bank4、scale→bank5。fp16 模式不载 zp/scale。
        const uint16_t zs_w = static_cast<uint16_t>(m == 1u ? 16u : 4u);
        d.inputs["zp_tensor"] = {4, 0, zs_w};
        d.inputs["scale_tensor"] = {5, 0, zs_w};
    }
    d.output = {7, 0, out_w};
    d.num_smc = 8;
    d.smc_id_en = 7;   // 最后一个 SMC 的下标(0基)=num_smc-1；LDB/STB 的 crd 完成信号只在 smc_id==smc_id_en 生成，误设为 8 会导致完成永不产生→load/store 卡死
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

uint32_t MmLsuOp::k_total() const {
    const uint32_t chunk = k_chunk();
    if (const char* e = std::getenv("K_TOTAL")) {
        const int v = std::atoi(e);
        if (v >= static_cast<int>(chunk) && (v % static_cast<int>(chunk)) == 0) {
            return static_cast<uint32_t>(v);
        }
    }
    return is_m1() ? op::kMmM1KTile : 64u;
}

uint32_t MmLsuOp::num_k_blocks() const { return k_total() / k_chunk(); }

uint32_t MmLsuOp::quant_group_size() const {
    ensure_external_loaded();
    return ext_.valid ? ext_.group_size : 64u;
}

uint32_t MmLsuOp::k_batch_size() const {
    // M=1 默认 1：单块已占 A/B 各 32 word，先稳 bring-up。
    uint32_t batch = is_m1() ? 1u : 4u;
    if (const char* e = std::getenv("MM_K_BATCH")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 64) batch = static_cast<uint32_t>(v);
    }
    constexpr uint32_t kUrBankWords = 256u;
    const uint32_t aw = std::max(1u, a_words_per_smc());
    const uint32_t bw = std::max(1u, b_words_per_smc());
    // A/B 各自连续占槽，batch 上限取两者更紧的约束（fp16：bw=16 → max 16）。
    uint32_t max_batch = std::min(kUrBankWords / aw, kUrBankWords / bw);
    if (!is_fp16()) {
        const uint32_t max_by_zs = kUrBankWords / kZpWordsPerSmc;
        max_batch = std::min(max_batch, max_by_zs);
    }
    if (batch > max_batch) {
        static bool warned = false;
        if (!warned) {
            std::cerr << "[MmLsuOp] MM_K_BATCH=" << batch << " clamped to " << max_batch
                      << " (UR bank 256-word 限制)" << std::endl;
            warned = true;
        }
        batch = max_batch;
    }
    return batch;
}

uint64_t MmLsuOp::seg_stride_bytes(uint16_t word_count) const {
    // 密铺：按真实 word 数占位。mm 每端口搬移量（4/16/32 word）远小于 4KB，
    // 单次 LDBAXI burst 不会跨 4KB 页；块级再对齐到 4KB（见 k_block_stride_bytes）。
    return static_cast<uint64_t>(word_count) * 16u;
}

uint64_t MmLsuOp::k_block_stride_bytes() const {
    uint64_t stride = 0;
    for (auto& [name, port] : desc_.inputs) {
        (void)name;
        stride += seg_stride_bytes(port.word_count);
    }
    // 整块对齐到 4KB：保证相邻 K 块边界落在页边界上，避免跨块地址把小 burst 逼近页尾。
    constexpr uint64_t kPage = 4096u;
    return (stride + kPage - 1u) / kPage * kPage;
}

uint64_t MmLsuOp::store_gr_base() const {
    // 所有 K 块输入连续密铺在 [0, num_k_blocks*k_block_stride)，store 结果放其后。
    // UR 侧：每块 Load 覆盖写到相同 bank 基址；HBM 侧：各块有独立源偏移（仿真 init 一次给齐）。
    return static_cast<uint64_t>(num_k_blocks()) * k_block_stride_bytes();
}

void MmLsuOp::append_load_port_iq(std::vector<op::IqInstructionFile>& all,
                                  uint8_t bank,
                                  uint16_t ur_word_offset,
                                  uint16_t word_count,
                                  uint64_t gr_base,
                                  uint8_t inst_id) const {
    auto p = build_load_params(bank, ur_word_offset, word_count, gr_base);
    p.para_inst_id = inst_id;
    if (!desc_.bulk_mode) {
        auto files = op::emit_load_iq_files(p);
        for (auto& f : files) all.push_back(std::move(f));
        return;
    }
    {
        auto lf = op::emit_load_iq_files(p);
        for (auto& f : lf) {
            if (f.para_iq_id == iq::IQ_ID_LDB) all.push_back(std::move(f));
        }
    }
    for (auto& seg : bulk_burst_segments(word_count)) {
        auto ps = p;
        ps.para_brst = static_cast<uint8_t>((seg.beats - 1) & 0x0F);
        ps.para_ldbaxi_loops = static_cast<uint16_t>(seg.num - 1);
        ps.para_ldbaxi_inc = 0x0100;
        ps.para_gr_base_addr = gr_base + seg.byte_off;
        auto sf = op::emit_load_iq_files(ps);
        for (auto& f : sf) {
            if (f.para_iq_id == iq::IQ_ID_LDBAXI) all.push_back(std::move(f));
        }
    }
}

std::vector<op::IqInstructionFile> MmLsuOp::generate_load_iq_files_for_k_block(
    uint32_t k_block) const {
    return generate_load_iq_files_for_k_batch(k_block, 1u);
}

std::vector<op::IqInstructionFile> MmLsuOp::generate_load_iq_files_for_k_batch(
    uint32_t kb_begin, uint32_t batch_n) const {
    std::vector<op::IqInstructionFile> all;
    if (batch_n == 0) return all;

    for (uint32_t i = 0; i < batch_n; ++i) {
        const uint32_t kb = kb_begin + i;
        const uint64_t k_base = static_cast<uint64_t>(kb) * k_block_stride_bytes();
        const uint8_t inst_id = static_cast<uint8_t>(kb & 0xFu);

        // A/B：第 i 块写到 UR 连续槽位 word_offset + i*words
        for (const char* name : {"a_tensor", "b_tensor"}) {
            auto it = desc_.inputs.find(name);
            if (it == desc_.inputs.end()) continue;
            const auto& port = it->second;
            const uint16_t ur_off = static_cast<uint16_t>(
                port.word_offset + i * port.word_count);
            append_load_port_iq(all, port.bank, ur_off, port.word_count,
                                k_base + input_gr_base(name), inst_id);
        }
    }

    // zp/scale：GPTQ 才灌；fp16 模式跳过。
    if (!is_fp16()) {
        const uint32_t gsz = std::max<uint32_t>(1u, quant_group_size());
        const uint32_t chunk = k_chunk();
        const uint32_t g0 = (kb_begin * chunk) / gsz;
        for (uint32_t i = 0; i < batch_n; ++i) {
            const uint32_t kb = kb_begin + i;
            const uint32_t g = (kb * chunk) / gsz;
            const uint32_t slot = g - g0;
            const uint16_t ur_off = static_cast<uint16_t>(slot * kZpWordsPerSmc);
            const uint64_t k_base = static_cast<uint64_t>(kb) * k_block_stride_bytes();
            const uint8_t inst_id = static_cast<uint8_t>(kb & 0xFu);
            for (const char* name : {"zp_tensor", "scale_tensor"}) {
                auto it = desc_.inputs.find(name);
                if (it == desc_.inputs.end()) continue;
                const auto& port = it->second;
                append_load_port_iq(all, port.bank, ur_off, port.word_count,
                                    k_base + input_gr_base(name), inst_id);
            }
        }
    }
    return all;
}

std::vector<op::IqInstructionFile> MmLsuOp::generate_compute_iq_files() const {
    return generate_compute_iq_files_for_k_block(0, 0, 0, 0, 0);
}

std::vector<op::IqInstructionFile> MmLsuOp::generate_compute_iq_files_for_k_block(
    uint8_t a_addr, uint8_t b_addr, uint32_t k_block,
    uint8_t zp_addr, uint8_t scale_addr) const {
    app::AppOperatorRequest req;
    std::mt19937 rng(cfg_.seed_base);
    std::uniform_real_distribution<float> data_dist(-1.0f, 1.0f);
    op::MmOp mm_op;
    mm_op.fill_random_request(req, rng, data_dist, "fp16");

    auto set_i32 = [&](const std::string& key, int32_t v) {
        app::AppTensorDesc d;
        d.para_data_i32.clear();
        d.para_data_i32.push_back(v);
        req.para_parameters[key] = d;
    };
    set_i32("M", static_cast<int32_t>(m_rows()));
    set_i32("K", static_cast<int32_t>(k_chunk()));
    if (is_m1()) set_i32("K_tile", static_cast<int32_t>(op::kMmM1KTile));
    set_i32("a_addr", a_addr);
    set_i32("b_addr", b_addr);
    set_i32("input_addr", a_addr);
    set_i32("other_addr", b_addr);
    set_i32("k_block", static_cast<int32_t>(k_block));
    set_i32("scale_addr", scale_addr);
    set_i32("zp_addr", zp_addr);
    set_i32("group_size", static_cast<int32_t>(quant_group_size()));
    set_i32("quantized", is_fp16() ? 0 : 1);

    std::unique_ptr<op::OpInstructionsBase> inst(mm_op.compile(req));
    return inst->get_iq_files();
}

uint16_t MmLsuOp::compute_body_cycles() const {
    app::AppOperatorRequest req;
    std::mt19937 rng(cfg_.seed_base);
    std::uniform_real_distribution<float> data_dist(-1.0f, 1.0f);
    op::MmOp mm_op;
    mm_op.fill_random_request(req, rng, data_dist, "fp16");

    app::AppTensorDesc k_param;
    k_param.para_data_i32.push_back(static_cast<int32_t>(k_chunk()));
    req.para_parameters["K"] = k_param;
    {
        app::AppTensorDesc m_param;
        m_param.para_data_i32.push_back(static_cast<int32_t>(m_rows()));
        req.para_parameters["M"] = m_param;
    }
    if (is_m1()) {
        app::AppTensorDesc kt;
        kt.para_data_i32.push_back(static_cast<int32_t>(op::kMmM1KTile));
        req.para_parameters["K_tile"] = kt;
    }
    {
        app::AppTensorDesc q;
        q.para_data_i32.push_back(is_fp16() ? 0 : 1);
        req.para_parameters["quantized"] = q;
    }

    std::unique_ptr<op::OpInstructionsBase> inst(mm_op.compile(req));
    return static_cast<uint16_t>(std::max<uint32_t>(1u, inst->get_total_steps()));
}

uint16_t MmLsuOp::load_block_cycles() const {
    if (const char* e = std::getenv("MM_LOAD_CYCLES")) {
        const int v = std::atoi(e);
        if (v > 0 && v <= 65535) return static_cast<uint16_t>(v);
    }
    return 64u;
}

uint16_t MmLsuOp::compute_after_load_gap() const {
    if (const char* e = std::getenv("MM_COMPUTE_GAP")) {
        const int v = std::atoi(e);
        if (v >= 0 && v <= 65535) return static_cast<uint16_t>(v);
    }
    return 10u;
}

void MmLsuOp::extract_zp_scale_cols(std::vector<uint8_t>& zp_col,
                                      std::vector<float>& scale_col,
                                      uint32_t k_block) const {
    constexpr size_t kDim = 64u;
    zp_col.assign(kDim, 0u);
    scale_col.assign(kDim, 1.0f);

    ensure_external_loaded();
    if (ext_.valid) {
        const uint32_t scale_group = (k_block * k_chunk()) / ext_.group_size;
        if (scale_group >= ext_.num_groups) return;
        const size_t base = static_cast<size_t>(scale_group) * kDim;
        for (size_t c = 0; c < kDim; ++c) {
            zp_col[c] = static_cast<uint8_t>(ext_.zp[base + c] & 0xFu);
            scale_col[c] = ext_.scale[base + c];
        }
        return;
    }

    app::AppOperatorRequest req;
    std::mt19937 rng(cfg_.seed_base);
    std::uniform_real_distribution<float> data_dist(-1.0f, 1.0f);
    op::MmOp mm_op;
    mm_op.fill_random_request(req, rng, data_dist, "fp16");
    const auto zp_it = req.para_inputs.find("zp_tensor");
    const auto sc_it = req.para_inputs.find("scale_tensor");
    if (zp_it != req.para_inputs.end()) {
        for (size_t c = 0; c < kDim && c < zp_it->second.para_data_i32.size(); ++c) {
            zp_col[c] = static_cast<uint8_t>(zp_it->second.para_data_i32[c] & 0xFu);
        }
    }
    if (sc_it != req.para_inputs.end()) {
        for (size_t c = 0; c < kDim && c < sc_it->second.para_data_f32.size(); ++c) {
            scale_col[c] = sc_it->second.para_data_f32[c];
        }
    }
    (void)k_block;
}

void MmLsuOp::build_test_tensors(uint8_t smc_id, uint32_t seed,
                                   std::vector<float>& a,
                                   std::vector<uint8_t>& bq_u4,
                                   std::vector<uint8_t>& zp_bank0,
                                   std::vector<uint8_t>& scale_bank0) const {
    std::vector<float> b_fp32_unused;
    build_test_tensors(smc_id, seed, a, bq_u4, b_fp32_unused, zp_bank0, scale_bank0);
}

void MmLsuOp::build_test_tensors(uint8_t smc_id, uint32_t seed,
                                   std::vector<float>& a,
                                   std::vector<uint8_t>& bq_u4,
                                   std::vector<float>& b_fp32,
                                   std::vector<uint8_t>& zp_bank0,
                                   std::vector<uint8_t>& scale_bank0) const {
    ensure_external_loaded();
    b_fp32.clear();
    if (ext_.valid) {
        a = ext_.a;
        bq_u4 = ext_.bq;
        b_fp32 = ext_.b_fp32;
    } else {
        app::AppOperatorRequest req;
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> data_dist(-1.0f, 1.0f);
        op::MmOp mm_op;
        mm_op.fill_random_request(req, rng, data_dist, "fp16");

        const auto a_it = req.para_inputs.find("a_tensor");
        const auto b_it = req.para_inputs.find("b_tensor");
        if (a_it == req.para_inputs.end() || b_it == req.para_inputs.end()) return;

        a = a_it->second.para_data_f32;
        constexpr size_t kNCols = 64u;
        const size_t kTot = static_cast<size_t>(k_total());
        if (is_fp16()) {
            b_fp32 = b_it->second.para_data_f32;
            if (b_fp32.size() < kTot * kNCols) {
                b_fp32.resize(kTot * kNCols, 0.0f);
            }
            bq_u4.clear();
        } else {
            bq_u4.assign(kTot * kNCols, 0u);
            for (size_t i = 0; i < bq_u4.size() && i < b_it->second.para_data_i32.size(); ++i) {
                const int32_t v = b_it->second.para_data_i32[i];
                bq_u4[i] = static_cast<uint8_t>(v & 0xFu);
            }
        }
    }

    zp_bank0.assign(static_cast<size_t>(kZpWordsPerSmc) * 16u, 0u);
    scale_bank0.assign(static_cast<size_t>(kScaleWordsPerSmc) * 16u, 0u);
    if (is_fp16()) return;

    std::vector<uint8_t> zp_col;
    std::vector<float> scale_col;
    extract_zp_scale_cols(zp_col, scale_col, 0u);

    std::vector<std::vector<uint8_t>> zp_smc;
    std::vector<std::vector<uint8_t>> scale_smc;
    op::MmOp::pack_zp_dense_interleave(zp_col, desc_.num_smc, kZpWordsPerSmc, zp_smc);
    op::MmOp::pack_scale_dense_interleave(scale_col, desc_.num_smc, kScaleWordsPerSmc, scale_smc);

    if (smc_id < zp_smc.size()) {
        const size_t n = std::min(zp_bank0.size(), zp_smc[smc_id].size());
        std::copy(zp_smc[smc_id].begin(), zp_smc[smc_id].begin() + static_cast<ptrdiff_t>(n),
                  zp_bank0.begin());
    }
    if (smc_id < scale_smc.size()) {
        const size_t n = std::min(scale_bank0.size(), scale_smc[smc_id].size());
        std::copy(scale_smc[smc_id].begin(), scale_smc[smc_id].begin() + static_cast<ptrdiff_t>(n),
                  scale_bank0.begin());
    }
}

void MmLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                  std::vector<uint8_t>& hbm_bytes) const {
    std::vector<float> a;
    std::vector<uint8_t> bq_u4;
    std::vector<float> b_fp32;
    std::vector<uint8_t> zp_dummy;
    std::vector<uint8_t> scale_dummy;
    build_test_tensors(smc_id, seed, a, bq_u4, b_fp32, zp_dummy, scale_dummy);

    const uint64_t per_block = k_block_stride_bytes();
    const uint64_t total_bytes = per_block * static_cast<uint64_t>(num_k_blocks());
    hbm_bytes.assign(total_bytes, 0u);

    // DDR/HBM 布局（多 stage 与扁平统一）：A、B 各自「列优先密铺」+ 2-word 间插。
    // 间插2 下 SMC s 拿到原矩阵列 {2s, 2s+1, 2s+16, 2s+17}（smc0 = {0,1,16,17}）。
    std::vector<std::vector<uint8_t>> smc_a;
    std::vector<std::vector<uint8_t>> smc_b;
    for (uint32_t kb = 0; kb < num_k_blocks(); ++kb) {
        if (is_fp16()) {
            op::MmOp::pack_a_dense_interleave_kblock(a, desc_.num_smc, a_words_per_smc(), kb, smc_a);
            std::vector<uint16_t> b_bits(b_fp32.size(), 0u);
            for (size_t i = 0; i < b_fp32.size(); ++i) {
                b_bits[i] = app::float32_to_float16(b_fp32[i]);
            }
            op::MmOp::pack_b_fp16_dense_interleave_kblock(b_bits, desc_.num_smc, b_words_per_smc(),
                                                           kb, smc_b);
        } else if (is_m1()) {
            op::MmOp::pack_a_m1_dense_interleave_kblock(a, desc_.num_smc, a_words_per_smc(), kb,
                                                          smc_a, /*replicate=*/false);
            op::MmOp::pack_bq_m1_dense_interleave_kblock(bq_u4, desc_.num_smc, b_words_per_smc(),
                                                           kb, smc_b);
        } else {
            op::MmOp::pack_a_dense_interleave_kblock(a, desc_.num_smc, a_words_per_smc(), kb, smc_a);
            op::MmOp::pack_bq_dense_interleave_kblock(bq_u4, desc_.num_smc, b_words_per_smc(), kb,
                                                       smc_b);
        }
        if (smc_a.size() <= smc_id || smc_b.size() <= smc_id) continue;

        const uint64_t block_base = static_cast<uint64_t>(kb) * per_block;
        const uint64_t a_base = block_base + input_gr_base("a_tensor");
        const uint64_t b_base = block_base + input_gr_base("b_tensor");
        const size_t a_n =
            std::min(smc_a[smc_id].size(), static_cast<size_t>(a_words_per_smc()) * 16u);
        const size_t b_n =
            std::min(smc_b[smc_id].size(), static_cast<size_t>(b_words_per_smc()) * 16u);
        std::copy(smc_a[smc_id].begin(), smc_a[smc_id].begin() + static_cast<ptrdiff_t>(a_n),
                  hbm_bytes.begin() + static_cast<ptrdiff_t>(a_base));
        std::copy(smc_b[smc_id].begin(), smc_b[smc_id].begin() + static_cast<ptrdiff_t>(b_n),
                  hbm_bytes.begin() + static_cast<ptrdiff_t>(b_base));

        if (smc_id == 0 && std::getenv("MM_DUMP_GOLDEN_BLOCKS")) {
            auto dump_rev16 = [](const char* tag, uint32_t kb2, const std::vector<uint8_t>& v) {
                std::fprintf(stderr, "[MS_DBG][hbm] smc0 kb%u %s word0=", kb2, tag);
                for (int i = 15; i >= 0 && i < static_cast<int>(v.size()); --i)
                    std::fprintf(stderr, "%02x", v[static_cast<size_t>(i)]);
                std::fprintf(stderr, "\n");
            };
            dump_rev16("bank0(A)", kb, smc_a[smc_id]);
            dump_rev16(is_fp16() ? "bank1(Bfp16)" : "bank1(Bq)", kb, smc_b[smc_id]);
        }

        if (is_fp16()) continue;

        // zp/scale：随 K 块切换量化组（GPTQ group_size=64）。
        // M=8：每 kb 写 1 组。
        // M=1：K_tile=256 含 4 组，按组序密铺到 zp/scale 区（槽0..3 → word 0,4,8,12）。
        if (is_m1()) {
            const uint32_t gsz = std::max<uint32_t>(1u, quant_group_size());
            const uint32_t groups_per_tile = std::max<uint32_t>(1u, k_chunk() / gsz);
            const uint64_t zp_base = block_base + input_gr_base("zp_tensor");
            const uint64_t sc_base = block_base + input_gr_base("scale_tensor");
            for (uint32_t gi = 0; gi < groups_per_tile; ++gi) {
                const uint32_t abs_g = (kb * k_chunk()) / gsz + gi;
                std::vector<uint8_t> zp_col;
                std::vector<float> scale_col;
                // 复用 extract：临时用「假 k_block」使 scale_group=abs_g
                // extract 公式： (k_block * k_chunk) / gsz == abs_g → k_block = abs_g * gsz / k_chunk
                // 对 M=1：abs_g * 64 / 256 = abs_g / 4，仅当 abs_g%4==0 时精确。
                // 改为直接从 ext_ / 单组填充：
                zp_col.assign(64u, 0u);
                scale_col.assign(64u, 1.0f);
                ensure_external_loaded();
                if (ext_.valid && abs_g < ext_.num_groups) {
                    const size_t base = static_cast<size_t>(abs_g) * 64u;
                    for (size_t c = 0; c < 64u; ++c) {
                        zp_col[c] = static_cast<uint8_t>(ext_.zp[base + c] & 0xFu);
                        scale_col[c] = ext_.scale[base + c];
                    }
                } else {
                    extract_zp_scale_cols(zp_col, scale_col, kb);  // random：各组相同
                }
                std::vector<std::vector<uint8_t>> zp_smc, scale_smc;
                op::MmOp::pack_zp_dense_interleave(zp_col, desc_.num_smc, kZpWordsPerSmc, zp_smc);
                op::MmOp::pack_scale_dense_interleave(scale_col, desc_.num_smc, kScaleWordsPerSmc,
                                                        scale_smc);
                const uint64_t slot_off =
                    static_cast<uint64_t>(gi) * static_cast<uint64_t>(kZpWordsPerSmc) * 16u;
                if (smc_id < zp_smc.size() && desc_.inputs.count("zp_tensor")) {
                    const size_t zp_n = std::min(zp_smc[smc_id].size(),
                                                 static_cast<size_t>(kZpWordsPerSmc) * 16u);
                    std::copy(zp_smc[smc_id].begin(),
                              zp_smc[smc_id].begin() + static_cast<ptrdiff_t>(zp_n),
                              hbm_bytes.begin() + static_cast<ptrdiff_t>(zp_base + slot_off));
                }
                if (smc_id < scale_smc.size() && desc_.inputs.count("scale_tensor")) {
                    const size_t sc_n = std::min(scale_smc[smc_id].size(),
                                                 static_cast<size_t>(kScaleWordsPerSmc) * 16u);
                    std::copy(scale_smc[smc_id].begin(),
                              scale_smc[smc_id].begin() + static_cast<ptrdiff_t>(sc_n),
                              hbm_bytes.begin() + static_cast<ptrdiff_t>(sc_base + slot_off));
                }
            }
        } else {
        std::vector<uint8_t> zp_col;
        std::vector<float> scale_col;
        extract_zp_scale_cols(zp_col, scale_col, kb);
        std::vector<std::vector<uint8_t>> zp_smc;
        std::vector<std::vector<uint8_t>> scale_smc;
        op::MmOp::pack_zp_dense_interleave(zp_col, desc_.num_smc, kZpWordsPerSmc, zp_smc);
        op::MmOp::pack_scale_dense_interleave(scale_col, desc_.num_smc, kScaleWordsPerSmc,
                                                scale_smc);
        if (smc_id < zp_smc.size() && desc_.inputs.count("zp_tensor")) {
            const uint64_t zp_base = block_base + input_gr_base("zp_tensor");
            const size_t zp_n = std::min(zp_smc[smc_id].size(),
                                         static_cast<size_t>(kZpWordsPerSmc) * 16u);
            std::copy(zp_smc[smc_id].begin(), zp_smc[smc_id].begin() + static_cast<ptrdiff_t>(zp_n),
                      hbm_bytes.begin() + static_cast<ptrdiff_t>(zp_base));
        }
        if (smc_id < scale_smc.size() && desc_.inputs.count("scale_tensor")) {
            const uint64_t sc_base = block_base + input_gr_base("scale_tensor");
            const size_t sc_n = std::min(scale_smc[smc_id].size(),
                                         static_cast<size_t>(kScaleWordsPerSmc) * 16u);
            std::copy(scale_smc[smc_id].begin(),
                      scale_smc[smc_id].begin() + static_cast<ptrdiff_t>(sc_n),
                      hbm_bytes.begin() + static_cast<ptrdiff_t>(sc_base));
        }
        }  // !is_m1
    }
}

void MmLsuOp::generate_golden_for_smc(
    uint8_t smc_id,
    const std::map<std::string, std::vector<uint8_t>>& /*input_datas*/,
    std::vector<uint8_t>& golden_out) const {
    std::vector<float> a;
    std::vector<uint8_t> bq_u4;
    std::vector<float> b_fp32;
    std::vector<uint8_t> zp_bank0;
    std::vector<uint8_t> scale_bank0;
    build_test_tensors(smc_id, cfg_.seed_base, a, bq_u4, b_fp32, zp_bank0, scale_bank0);

    // K 全归约：逐 K 块算 partial（GPTQ 已×scale；fp16 无 scale），再 fp32 累加到 bank7。
    const uint32_t nkb = num_k_blocks();
    std::vector<float> acc;
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        std::vector<uint8_t> blk;
        bool ok = false;
        if (is_fp16()) {
            ok = op::MmOp::compute_bank2_golden_fp16_kchunk(smc_id, a, b_fp32, kb, blk);
        } else {
            std::vector<uint8_t> zp_col;
            std::vector<float> scale_col;
            extract_zp_scale_cols(zp_col, scale_col, kb);
            if (is_m1()) {
                ensure_external_loaded();
                if (ext_.valid) {
                    ok = op::MmOp::compute_bank2_golden_m1_ktile(
                        smc_id, a, bq_u4, ext_.zp, ext_.scale, kb, ext_.group_size, blk);
                } else {
                    ok = op::MmOp::compute_bank2_golden_m1_ktile(smc_id, a, bq_u4, zp_col, scale_col,
                                                                  kb, blk);
                }
            } else {
                ok = op::MmOp::compute_bank2_golden_kchunk(smc_id, a, bq_u4, zp_col, scale_col, kb,
                                                            blk);
            }
        }
        if (!ok) {
            golden_out.assign(static_cast<size_t>(out_words()) * 16u, 0u);
            return;
        }
        const size_t nfloats = blk.size() / 4u;
        if (acc.empty()) acc.assign(nfloats, 0.0f);
        for (size_t i = 0; i < nfloats && i < acc.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(blk[i * 4 + 0]) |
                            (static_cast<uint32_t>(blk[i * 4 + 1]) << 8) |
                            (static_cast<uint32_t>(blk[i * 4 + 2]) << 16) |
                            (static_cast<uint32_t>(blk[i * 4 + 3]) << 24);
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(v));
            acc[i] += v;
        }
        if (smc_id == 0 && std::getenv("MM_DUMP_GOLDEN_BLOCKS")) {
            std::fprintf(stderr, "[MS_DBG][golden] smc0 after kb%u  bank7[0] lanes=", kb);
            for (size_t i = 0; i < 4u && i < acc.size(); ++i) {
                uint32_t b = 0; std::memcpy(&b, &acc[i], sizeof(b));
                std::fprintf(stderr, "%08x ", b);
            }
            std::fprintf(stderr, "\n");
        }
    }
    if (acc.empty()) {
        golden_out.assign(static_cast<size_t>(out_words()) * 16u, 0u);
        return;
    }
    golden_out.assign(acc.size() * 4u, 0u);
    for (size_t i = 0; i < acc.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &acc[i], sizeof(bits));
        golden_out[i * 4 + 0] = static_cast<uint8_t>(bits & 0xFFu);
        golden_out[i * 4 + 1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        golden_out[i * 4 + 2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
        golden_out[i * 4 + 3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
    }
}

bool MmLsuOp::assemble_full_case() const {
    if (const char* e = std::getenv("MM_MULTISTAGE")) {
        if (e[0] == '1') return assemble_multistage_case();
    }

    const std::string case_root = cfg_.case_root;

    const uint16_t load_cycles = load_block_cycles();
    const uint16_t compute_cycles = compute_body_cycles();
    const uint16_t compute_gap = compute_after_load_gap();
    const uint32_t period = static_cast<uint32_t>(load_cycles) + static_cast<uint32_t>(compute_cycles);

    std::vector<op::IqInstructionFile> load_iqs;
    std::vector<op::IqInstructionFile> compute_iqs;
    const auto compute_body = generate_compute_iq_files();
    std::map<std::string, uint32_t> queue_pos;
    uint32_t compute_end_cycle = 0;  // 最后一个 k 块 compute 结束拍（store 需等其之后）

    for (uint32_t kb = 0; kb < num_k_blocks(); ++kb) {
        const uint16_t load_target = static_cast<uint16_t>(kb * period);
        // kb=0：ur_data 已预填 bank0/1（与 acb 一致），跳过 LDB，compute 从 cycle 0 启动。
        // kb>0：LDB 完成后再留 compute_gap 拍启动 compute（对齐 MM_K_DYNAMIC_PLAN §4.3）。
        const uint16_t compute_target =
            (kb == 0u) ? 0u
                         : static_cast<uint16_t>(load_target + load_cycles + compute_gap);
        compute_end_cycle = std::max<uint32_t>(
            compute_end_cycle, static_cast<uint32_t>(compute_target) + compute_cycles);

        if (kb > 0u) {
            auto lk = generate_load_iq_files_for_k_block(kb);
            std::set<std::string> load_prepended;
            for (auto& f : lk) {
                const std::string key = iq_queue_key(f);
                if (load_prepended.insert(key).second) {
                    const uint32_t pos = queue_pos[key];
                    if (load_target > pos) {
                        iq_push_idle_file(load_iqs, f, static_cast<uint16_t>(load_target - pos));
                    }
                    queue_pos[key] = static_cast<uint32_t>(load_target) + load_cycles;
                }
                load_iqs.push_back(std::move(f));
            }
        }

        std::set<std::string> compute_prepended;
        for (auto f : compute_body) {
            if (kb + 1u < num_k_blocks()) {
                iq_strip_jump_end(f);
            }
            const std::string key = iq_queue_key(f);
            if (compute_prepended.insert(key).second) {
                const uint32_t pos = queue_pos[key];
                if (compute_target > pos) {
                    iq_push_idle_file(compute_iqs, f, static_cast<uint16_t>(compute_target - pos));
                }
                queue_pos[key] = static_cast<uint32_t>(compute_target) + compute_cycles;
            }
            compute_iqs.push_back(std::move(f));
        }
    }

    // store：把 bank7 结果写回 DDR（STB/STBAXI）。注意 STB 的 IQ RAM 每条指令写到固定
    // AXI_ALIGN_ADDR，不能像算术队列那样前置 idle 指令（会与真正 STB 写到同一 RAM 地址而互相
    // 覆盖，破坏加载）。store 的发起延迟改用 STB/STBAXI 的 cond 字段等 compute 完成信号。
    (void)compute_end_cycle;
    auto store_iqs = generate_store_iq_files();

    // 多 SMC verification_v2：指令写在 case 根目录，供 generate_case_inst_list 扫描。
    write_iq_hex_files(case_root, load_iqs, compute_iqs, store_iqs);

    for (uint8_t smc = 0; smc < desc_.num_smc; ++smc) {
        std::string smc_dir = case_root + "/smc_" + std::to_string(smc);
        mkdir_p(smc_dir + "/ur_data");
        mkdir_p(smc_dir + "/output_bank");

        std::vector<uint8_t> zp_bank0;
        std::vector<uint8_t> scale_bank0;
        std::vector<float> a_tensor;
        std::vector<uint8_t> bq_u4;
        std::vector<float> b_fp32;
        build_test_tensors(smc, cfg_.seed_base, a_tensor, bq_u4, b_fp32, zp_bank0, scale_bank0);

        std::vector<std::vector<uint8_t>> smc_a;
        std::vector<std::vector<uint8_t>> smc_b;
        if (is_fp16()) {
            op::MmOp::pack_a_dense_interleave_kblock(a_tensor, desc_.num_smc, a_words_per_smc(), 0,
                                                       smc_a);
            std::vector<uint16_t> b_bits(b_fp32.size(), 0u);
            for (size_t i = 0; i < b_fp32.size(); ++i) {
                b_bits[i] = app::float32_to_float16(b_fp32[i]);
            }
            op::MmOp::pack_b_fp16_dense_interleave_kblock(b_bits, desc_.num_smc, b_words_per_smc(),
                                                           0, smc_b);
        } else if (is_m1()) {
            op::MmOp::pack_a_m1_dense_interleave_kblock(a_tensor, desc_.num_smc, a_words_per_smc(),
                                                          0, smc_a, /*replicate=*/false);
            op::MmOp::pack_bq_m1_dense_interleave_kblock(bq_u4, desc_.num_smc, b_words_per_smc(), 0,
                                                           smc_b);
        } else {
            op::MmOp::pack_a_per_smc_kblock(a_tensor, desc_.num_smc, a_words_per_smc(), 0, smc_a);
            op::MmOp::pack_bq_u4_per_smc_kblock(bq_u4, desc_.num_smc, 0, smc_b);
        }

        for (int b = 0; b < 8; ++b) {
            const std::string bank_path = smc_dir + "/ur_data/bank" + std::to_string(b) + ".hex";
            if (b == 0 && smc_a.size() > smc) {
                write_bank_with_prefix(bank_path, smc_a[smc], 256);
            } else if (b == 1 && smc_b.size() > smc) {
                write_bank_with_prefix(bank_path, smc_b[smc], 256);
            } else if (b == 4 && !is_fp16()) {
                write_bank_with_prefix(bank_path, zp_bank0, 256);
            } else if (b == 5 && !is_fp16()) {
                write_bank_with_prefix(bank_path, scale_bank0, 256);
            } else {
                write_zero_bank(bank_path, 256);
            }
        }

        std::vector<uint8_t> hbm_data;
        generate_hbm_data(smc, cfg_.seed_base, hbm_data);
        const std::string hbm_path =
            cfg_.hbm_init_dir + "/memory_init" + std::to_string(smc + 1) + ".hex";
        write_hex_file(hbm_path, hbm_data, 16);

        std::vector<uint8_t> golden;
        generate_golden_for_smc(smc, {}, golden);
        if (golden.size() / 16 < 256u) golden.resize(256u * 16u, 0u);
        write_hex_file(smc_dir + "/output_bank/bank" + std::to_string(desc_.output.bank) +
                           "_final.hex",
                       golden, 16);
    }

    {
        std::ofstream mf(case_root + "/meta_v3.json");
        if (mf) {
            mf << "{\n";
            mf << "  \"op\": \"" << get_name() << "\",\n";
            mf << "  \"num_smc\": " << static_cast<int>(desc_.num_smc) << ",\n";
            mf << "  \"m_rows\": " << m_rows() << ",\n";
            mf << "  \"k_total\": " << k_total() << ",\n";
            mf << "  \"k_chunk\": " << k_chunk() << ",\n";
            mf << "  \"num_k_blocks\": " << num_k_blocks() << ",\n";
            mf << "  \"load_block_cycles\": " << load_cycles << ",\n";
            mf << "  \"compute_after_load_gap\": " << compute_gap << ",\n";
            mf << "  \"compute_body_cycles\": " << compute_cycles << ",\n";
            mf << "  \"k_block_stride_bytes\": " << k_block_stride_bytes() << ",\n";
            mf << "  \"store_byte_base\": " << store_gr_base() << ",\n";
            mf << "  \"out_bank\": " << static_cast<int>(desc_.output.bank) << ",\n";
            mf << "  \"out_words\": " << desc_.output.word_count << ",\n";
            mf << "  \"word_bytes\": 16,\n";
            mf << "  \"inputs\": [\n";
            size_t i = 0;
            const size_t ni = desc_.inputs.size();
            for (auto& [name, port] : desc_.inputs) {
                mf << "    {\"name\": \"" << name << "\", \"words\": " << port.word_count
                   << ", \"word_offset\": " << port.word_offset << "}"
                   << (++i < ni ? "," : "") << "\n";
            }
            mf << "  ]\n";
            mf << "}\n";
        }
    }

    std::cout << "[MmLsuOp] Case assembled: " << case_root << " (M=" << m_rows()
              << ", K_total=" << k_total() << ", num_k_blocks=" << num_k_blocks() << ", "
              << static_cast<int>(desc_.num_smc) << " SMCs)" << std::endl;
    return true;
}

bool MmLsuOp::assemble_multistage_case() const {
    const std::string case_root = cfg_.case_root;

    // 多 K 块 stage 编排：
    //   MM_K_BATCH=1（旧）：[load(kb), compute(kb)] × nkb + store
    //   MM_K_BATCH=N（默认 4）：[load_batch(N→A/B 连续 + zp/scale 按 group 多槽), compute×N]… + store
    // 累加口径：bank7 跨 compute 保留；Phase B 每块 bank7 += bank2×scale。
    const uint32_t nkb = num_k_blocks();
    const uint32_t batch = k_batch_size();
    const uint32_t gsz = std::max<uint32_t>(1u, quant_group_size());
    const std::string smi_root = case_root + "/smi_iq_inst";

    auto store_iqs = generate_store_iq_files();

    uint32_t stage_idx = 0u;
    uint32_t num_load_stages = 0u;
    uint32_t num_compute_stages = 0u;
    for (uint32_t kb = 0; kb < nkb; kb += batch) {
        const uint32_t n = std::min(batch, nkb - kb);
        auto load_iqs = generate_load_iq_files_for_k_batch(kb, n);
        write_iq_hex_files(smi_root + "/stage_" + std::to_string(stage_idx++), load_iqs, {}, {});
        ++num_load_stages;
        const uint32_t g0 = (kb * k_chunk()) / gsz;
        for (uint32_t i = 0; i < n; ++i) {
            // 与 load_batch 一致：A/B 各自按本端口 word_count 连续占槽。
            // fp16 下 a_words=4、b_words=16，不可共用 i*a_words 当 b_addr。
            const uint8_t a_addr = static_cast<uint8_t>(i * a_words_per_smc());
            const uint8_t b_addr = static_cast<uint8_t>(i * b_words_per_smc());
            const uint32_t g = ((kb + i) * k_chunk()) / gsz;
            const uint8_t zs_addr = static_cast<uint8_t>((g - g0) * kZpWordsPerSmc);
            auto compute_iqs =
                generate_compute_iq_files_for_k_block(a_addr, b_addr, kb + i, zs_addr, zs_addr);
            write_iq_hex_files(smi_root + "/stage_" + std::to_string(stage_idx++), {},
                               compute_iqs, {});
            ++num_compute_stages;
        }
    }
    write_iq_hex_files(smi_root + "/stage_" + std::to_string(stage_idx++), {}, {}, store_iqs);
    const uint32_t total_stages = stage_idx;

    // ===== 每 SMC：ur_data（真 LDB 场景 bank0/1 起始为 0，scale/zp 作配置预填）+ HBM init + golden =====
    for (uint8_t smc = 0; smc < desc_.num_smc; ++smc) {
        const std::string smc_dir = case_root + "/smc_" + std::to_string(smc);
        mkdir_p(smc_dir + "/ur_data");
        mkdir_p(smc_dir + "/output_bank");

        std::vector<uint8_t> zp_bank0;
        std::vector<uint8_t> scale_bank0;
        std::vector<float> a_tensor;
        std::vector<uint8_t> bq_u4;
        build_test_tensors(smc, cfg_.seed_base, a_tensor, bq_u4, zp_bank0, scale_bank0);

        // bank0/1(A/B) 与 bank4/5(zp/scale) 全部由 stage_0 的 LDB 从 HBM DMA 载入，
        // ur_data 起始一律置 0，以真实验证 load 落地（不再预填 zp/scale）。
        (void)zp_bank0;
        (void)scale_bank0;
        for (int b = 0; b < 8; ++b) {
            const std::string bank_path = smc_dir + "/ur_data/bank" + std::to_string(b) + ".hex";
            write_zero_bank(bank_path, 256);
        }

        std::vector<uint8_t> hbm_data;
        generate_hbm_data(smc, cfg_.seed_base, hbm_data);
        const std::string hbm_path =
            cfg_.hbm_init_dir + "/memory_init" + std::to_string(smc + 1) + ".hex";
        write_hex_file(hbm_path, hbm_data, 16);

        std::vector<uint8_t> golden;
        generate_golden_for_smc(smc, {}, golden);
        if (golden.size() / 16 < 256u) golden.resize(256u * 16u, 0u);
        write_hex_file(
            smc_dir + "/output_bank/bank" + std::to_string(desc_.output.bank) + "_final.hex",
            golden, 16);
    }

    // meta_v3.json：供 verify_ddr_v3.py 定位 store 落点比对 golden。
    {
        std::ofstream mf(case_root + "/meta_v3.json");
        if (mf) {
            mf << "{\n";
            mf << "  \"op\": \"" << get_name() << "\",\n";
            mf << "  \"mode\": \"multistage\",\n";
            mf << "  \"num_smc\": " << static_cast<int>(desc_.num_smc) << ",\n";
            mf << "  \"m_rows\": " << m_rows() << ",\n";
            mf << "  \"k_total\": " << k_total() << ",\n";
            mf << "  \"k_chunk\": " << k_chunk() << ",\n";
            mf << "  \"num_k_blocks\": " << num_k_blocks() << ",\n";
            mf << "  \"k_batch\": " << batch << ",\n";
            mf << "  \"k_block_stride_bytes\": " << k_block_stride_bytes() << ",\n";
            mf << "  \"store_byte_base\": " << store_gr_base() << ",\n";
            mf << "  \"out_bank\": " << static_cast<int>(desc_.output.bank) << ",\n";
            mf << "  \"out_words\": " << desc_.output.word_count << ",\n";
            mf << "  \"word_bytes\": 16\n";
            mf << "}\n";
        }
    }

    std::cout << "[MmLsuOp] Multistage case assembled: " << case_root
              << " (stages=" << total_stages << " = " << num_load_stages << "×load_batch + "
              << num_compute_stages << "×compute + store; M=" << m_rows()
              << ", K_total=" << k_total() << ", num_k_blocks=" << nkb << ", k_batch=" << batch
              << ", " << static_cast<int>(desc_.num_smc) << " SMCs)" << std::endl;
    return true;
}

}  // namespace lsu
}  // namespace aiacc

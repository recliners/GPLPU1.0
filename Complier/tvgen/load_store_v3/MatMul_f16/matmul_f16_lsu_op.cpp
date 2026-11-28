#include "matmul_f16_lsu_op.h"

#include <algorithm>
#include <array>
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

uint32_t MatmulF16LsuOp::m_rows() const {
    if (const char* e = std::getenv("MM_M")) {
        const int v = std::atoi(e);
        if (v == 1 || v == 8) return static_cast<uint32_t>(v);
    }
    return 8u;
}

bool MatmulF16LsuOp::is_fp16() const {
    // MatMul_f16：纯 fp16 算子，恒 true（不读 MM_QUANT，与 op 侧 parse_request 同口径）。
    return true;
}

uint32_t MatmulF16LsuOp::k_chunk() const {
    return is_m1() ? op::kMatmulF16M1KTile : op::kMatmulF16M8KChunk;
}

uint32_t MatmulF16LsuOp::a_words_per_smc() const {
    // M=1/M=8：2-word 间插后均为 4 word/SMC（M=1 靠 shiftup 广播补齐）。
    return 4u;
}

uint32_t MatmulF16LsuOp::b_words_per_smc() const {
    if (is_fp16()) {
        // fp16×fp16：M=8 → 32×32 fp16 → 16 word/SMC；
        // M=1 GEMV：K_tile=256 的 B 按 8 段×K32 叠放（每段转置 128 字全图）
        // 拼成 1024 字全图 → 2-word 间插 → 128 word/SMC（与 compute 的 seg=r/4 读址一致）。
        // A1（64 列）：8 段×32 word/段 = 256 word/SMC（恰满 UR bank1；seg=r/8 读址）。
        return is_m1() ? (m1_gemv_a1() ? 256u : 128u) : 16u;
    }
    // M=1：256×32 int4 → 256 个 128b word / 8 SMC = 32 word/SMC。
    return is_m1() ? 32u : 4u;
}

uint32_t MatmulF16LsuOp::out_words() const {
    // M=1：2 word（32 列版 1 有效 + 1 补零——STBAXI/LDBAXI 不支持 brst=0 单拍 burst，
    // 同 NT M=1 口径；A1 版 2 个全真 word = 8 列，落点字节布局不变、语义变全有效）。
    return is_m1() ? 2u : 8u;
}

uint32_t MatmulF16LsuOp::n_total() const {
    // 全局 N 列数（B 文件宽；LM-head 场景 32000）。每仿真打包一个 tile（32 列，A1 64 列）。
    if (const char* e = std::getenv("MM_N")) {
        const long v = std::atol(e);
        if (v >= 32 && v <= 65535) return static_cast<uint32_t>(v);
    }
    return 64u;
}

uint32_t MatmulF16LsuOp::n_tile_idx() const {
    if (const char* e = std::getenv("MM_N_TILE_START")) {
        const long v = std::atol(e);
        if (v >= 0 && v <= 2047) return static_cast<uint32_t>(v);
    }
    return 0u;
}

uint32_t MatmulF16LsuOp::col_base() const { return n_tile_idx() * tile_cols(); }

uint32_t MatmulF16LsuOp::n_tile_count() const {
    // 单次仿真连续打包的 tile 数（受 TB 每通道 1MiB HBM 容量限制，默认 1 = 旧行为）。
    if (const char* e = std::getenv("MM_N_TILE_COUNT")) {
        const long v = std::atol(e);
        if (v >= 1 && v <= 4096) return static_cast<uint32_t>(v);
    }
    return 1u;
}

uint64_t MatmulF16LsuOp::per_tile_footprint_bytes() const {
    // 单 tile 每通道脚印 = 输入区域之后紧跟 store 区（bursts 个 256B round），末端 256B 对齐。
    uint64_t bytes = 0;
    for (const auto& [name, port] : desc_.inputs) {
        (void)name;
        bytes += region_stride_bytes(port.word_count);
    }
    bytes += static_cast<uint64_t>(out_words() / 2u) * 256u;
    return (bytes + 255u) & ~uint64_t(255u);
}

bool MatmulF16LsuOp::slot_map_fixed() {
    const char* e = std::getenv("MM_SLOT_MAP");
    return e && e[0] != '\0' && std::string(e) == "fixed";
}

bool MatmulF16LsuOp::m1_gemv_a1() {
    const char* e = std::getenv("MM_M1_GEMV_A1");
    return e && e[0] != '\0' && e[0] != '0';
}

uint64_t MatmulF16LsuOp::fixed_slice_bytes() {
    // A1：B 单 SMC 每 K 块 256 word×16B = 4096B（32 列版 128 word = 2048B）。
    return m1_gemv_a1() ? 4096u : 2048u;
}

uint32_t MatmulF16LsuOp::tile_cols() const {
    return (is_m1() && m1_gemv_a1()) ? 64u : 32u;
}

uint64_t MatmulF16LsuOp::fixed_block_bytes() const {
    // 固定槽位图：每 K 块的 HBM 镜像含全部 SMC 切片 → 块间 stride = num_smc × 切片宽。
    return static_cast<uint64_t>(desc_.num_smc) * fixed_slice_bytes();
}

void MatmulF16LsuOp::ensure_external_loaded() const {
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
        std::cerr << "[MatmulF16LsuOp] WARN: MM_TENSOR_DIR set but A bin missing under " << dir
                  << std::endl;
        return;
    }
    // M=1 若误读到 8×K 文件，只取第一行。
    size_t expect_a = kARows * kTot * sizeof(float);
    if (is_m1() && raw_a.size() == 8u * kTot * sizeof(float)) {
        expect_a = 8u * kTot * sizeof(float);
    }
    if (raw_a.size() != expect_a && raw_a.size() != kARows * kTot * sizeof(float)) {
        std::cerr << "[MatmulF16LsuOp] WARN: A size mismatch got=" << raw_a.size()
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

    // fp16×fp16：稠密 B 为 K×N f32（N=MM_N，默认 64；LM-head: 32000）；无 zp/scale。
    if (is_fp16()) {
        std::vector<uint8_t> raw_b;
        const size_t nCols = n_total();
        const std::string b_name =
            dir + "/b_" + std::to_string(kTot) + "x" + std::to_string(nCols) + "_f32.bin";
        if (!read_file_bytes(b_name, raw_b)) {
            std::cerr << "[MatmulF16LsuOp] WARN: missing " << b_name << std::endl;
            return;
        }
        const size_t expect_b = static_cast<size_t>(kTot) * nCols * sizeof(float);
        if (raw_b.size() != expect_b) {
            std::cerr << "[MatmulF16LsuOp] WARN: B fp32 size mismatch got=" << raw_b.size()
                      << " expect=" << expect_b << std::endl;
            return;
        }
        ext_.b_fp32.resize(static_cast<size_t>(kTot) * nCols);
        std::memcpy(ext_.b_fp32.data(), raw_b.data(), expect_b);
        ext_.bq.clear();
        ext_.zp.clear();
        ext_.scale.clear();
        ext_.group_size = 1u;
        ext_.num_groups = 1u;
        ext_.valid = true;
        std::cout << "[MatmulF16LsuOp] Loaded external fp16 tensors from " << dir << " (K=" << kTot
                  << ", Npack=" << nCols << ")" << std::endl;
        return;
    }

    const std::string bq_name =
        dir + "/bq_" + std::to_string(kTot) + "x" + std::to_string(kNCols) + "_u4.bin";
    if (!read_file_bytes(bq_name, raw_bq)) {
        std::cerr << "[MatmulF16LsuOp] WARN: missing " << bq_name << std::endl;
        return;
    }
    const size_t expect_bq = static_cast<size_t>(kTot) * kNCols;
    if (raw_bq.size() != expect_bq) {
        std::cerr << "[MatmulF16LsuOp] WARN: Bq size mismatch" << std::endl;
        return;
    }
    ext_.bq = std::move(raw_bq);

    if (const char* gs = std::getenv("MM_GROUP_SIZE")) {
        const int v = std::atoi(gs);
        if (v > 0) ext_.group_size = static_cast<uint32_t>(v);
    }
    if (kTot % ext_.group_size != 0) {
        std::cerr << "[MatmulF16LsuOp] WARN: K_TOTAL not divisible by group_size" << std::endl;
        return;
    }
    ext_.num_groups = kTot / ext_.group_size;

    const std::string zp_name = dir + "/zp_" + std::to_string(ext_.num_groups) + "x" +
                                std::to_string(kNCols) + "_u4.bin";
    const std::string sc_name = dir + "/scale_" + std::to_string(ext_.num_groups) + "x" +
                                std::to_string(kNCols) + "_f16.bin";
    if (!read_file_bytes(zp_name, raw_zp) || !read_file_bytes(sc_name, raw_sc)) {
        std::cerr << "[MatmulF16LsuOp] WARN: missing zp/scale under " << dir << std::endl;
        return;
    }
    const size_t expect_zp = static_cast<size_t>(ext_.num_groups) * kNCols;
    const size_t expect_sc = expect_zp * sizeof(uint16_t);
    if (raw_zp.size() != expect_zp || raw_sc.size() != expect_sc) {
        std::cerr << "[MatmulF16LsuOp] WARN: zp/scale size mismatch" << std::endl;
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
    std::cout << "[MatmulF16LsuOp] Loaded external tensors from " << dir << " (K=" << kTot
              << ", groups=" << ext_.num_groups << ", group_size=" << ext_.group_size << ")"
              << std::endl;
}

LsuComputeDesc MatmulF16LsuOp::default_compute_desc() {
    LsuComputeDesc d;
    // 静态入口：按 MM_M 选 word 数（与实例方法口径一致）。
    uint32_t m = 8u;
    if (const char* e = std::getenv("MM_M")) {
        const int v = std::atoi(e);
        if (v == 1 || v == 8) m = static_cast<uint32_t>(v);
    }
    constexpr bool fp16 = true;  // MatMul_f16 固定 fp16（不读 MM_QUANT）。
    const uint16_t a_w = 4u;  // M=1/M=8 间插后均为 4 word/SMC
    // fp16：M=8 → 16 word/SMC（32×32 fp16）；M=1 GEMV → 128 word/SMC（8 段×K32 叠放）；
    // M=1 + A1（MM_M1_GEMV_A1=1，64 列/tile）→ 256 word/SMC（8 段×32 word，恰满 bank1）。
    const uint16_t b_w =
        fp16 ? static_cast<uint16_t>(m == 1u ? (m1_gemv_a1() ? 256u : 128u) : 16u)
             : static_cast<uint16_t>(m == 1u ? 32u : 4u);
    // M=1：2 word（32 列版 1 有效 + 1 补零，避免 brst=0 挂死；A1 版 2 个全真）；M=8：8 word。
    const uint16_t out_w = static_cast<uint16_t>(m == 1u ? 2u : 8u);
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
    if (slot_map_fixed()) {
        // 固定槽位图（demo）：8 个 SMC 共享同一槽窗（slice8），loads 切片 stride=2048B；
        // store 切片 = out_words×16（M=1 32B / M=8 128B），全部 SMC 写 out0@0x7000_0000。
        d.gr_intlv_addr = fixed_slice_bytes();
        d.store_gr_intlv_addr = static_cast<uint64_t>(out_w) * 16u;
    } else {
        // load 侧保持历史 0x10000000（每 SMC 独占通道；改小会让 per-SMC load 地址错位）。
        d.gr_intlv_addr = 0x10000000ULL;
        // store 侧（照 MatMul_NT_w4f16 的 D5 口径）：逐 round 32B burst 落到 gr_base + k*256，
        // SMC s 的 32B 落在块内偏移 s*32 —— 只有 store intlv=0x20 才会拼成连续 256B 块。
        // 但 RTL 有陈旧数据坑：TB 把 intlv=0x20 的全部地址路由到同一个 1MB SRAM 通道，
        // 多 SMC 持续流挤一个口时 STBAXI 的 64B 环形 buffer 会吐出整环(64B=4 word)之前的
        // 陈旧数据（NT 阶梯 2 实测：smc_1..7 大面积错，波形显示流入 STBAXI 的 beat 全对、
        // 错误出现在自身 AXI W 口，RTL 未修）。本算子每 SMC 只有 4×32B = 32 个 burst、
        // burst 间有空隙，规模远小于 NT，但同样不把 0x20 设成默认：
        //   RTL 验证默认每 SMC 独占通道（0x10000000，与历史所有 PASS 算子同拓扑），
        //   拼接后的扁平顺序由 verify_ddr_v3.py 按地址重建；
        //   FPGA 拼接用 MM_STORE_INTLV=0x20 显式打开（该拼接地址算术本身已被
        //   NT 阶梯 1（M=8，2 rounds，8 SMC）端到端验证）。
        uint64_t intlv = 0x10000000ULL;
        if (const char* e = std::getenv("MM_STORE_INTLV")) {
            intlv = std::strtoull(e, nullptr, 0);   // 支持 0x20 等显式值（FPGA / 单窗口拼接）
        }
        d.store_gr_intlv_addr = intlv;
    }
    d.bulk_mode = true;
    return d;
}

uint32_t MatmulF16LsuOp::k_total() const {
    const uint32_t chunk = k_chunk();
    if (const char* e = std::getenv("K_TOTAL")) {
        const int v = std::atoi(e);
        if (v >= static_cast<int>(chunk) && (v % static_cast<int>(chunk)) == 0) {
            return static_cast<uint32_t>(v);
        }
    }
    return is_m1() ? op::kMatmulF16M1KTile : 64u;
}

uint32_t MatmulF16LsuOp::num_k_blocks() const { return k_total() / k_chunk(); }

uint32_t MatmulF16LsuOp::quant_group_size() const {
    ensure_external_loaded();
    return ext_.valid ? ext_.group_size : 64u;
}

uint32_t MatmulF16LsuOp::k_batch_size() const {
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
            std::cerr << "[MatmulF16LsuOp] MM_K_BATCH=" << batch << " clamped to " << max_batch
                      << " (UR bank 256-word 限制)" << std::endl;
            warned = true;
        }
        batch = max_batch;
    }
    return batch;
}

uint64_t MatmulF16LsuOp::region_stride_bytes(uint16_t word_count) const {
    // 一个张量区域 = 其所有 K 块密铺：num_k_blocks × word_count×16 字节。
    // 区域 stride 向上对齐 256B：保证后续区域基址 256B 对齐，burst(≤256B) 永不跨 4KB 页
    // （块内步长 word_count×16 均整除 4096：64/128/256/512B）。
    const uint64_t bytes = static_cast<uint64_t>(num_k_blocks()) * word_count * 16u;
    constexpr uint64_t kAlign = 256u;
    return (bytes + kAlign - 1u) / kAlign * kAlign;
}

uint64_t MatmulF16LsuOp::tensor_region_base(const std::string& name) const {
    if (slot_map_fixed()) {
        // 固定槽位图：in0=a@0x0、in1=b@0x1000_0000（in2..in6 本算子未用）。
        // 窗口 = 通道 = addr[31:28]：a→ch0、b→ch1（TB memory_init<ch+1>.hex）。
        // 多 tile：A 跨 tile 共享（GEMV 激活各 tile 相同）不偏移；B 逐 tile
        // +t×(nkb×fixed_block_bytes) 窗内后移（fixed_tile_b_off_，仅装配阶段设置）。
        if (name == "a_tensor") return 0x0ull + gr_tile_offset_;
        if (name == "b_tensor") return 0x10000000ull + gr_tile_offset_ + fixed_tile_b_off_;
        return 0x0ull + gr_tile_offset_;
    }
    uint64_t offset = 0;
    for (auto& [n, port] : desc_.inputs) {
        if (n == name) return offset + gr_tile_offset_;
        offset += region_stride_bytes(port.word_count);
    }
    return offset + gr_tile_offset_;
}

uint64_t MatmulF16LsuOp::tensor_block_base(const std::string& name, uint32_t kb) const {
    if (slot_map_fixed()) {
        // slice8：每 K 块 = num_smc 个切片×kFixedSliceBytes（镜像含全 SMC 切片）；
        // 某 SMC 的切片落在 gr_base + smc×gr_intlv_addr（RTL phys 公式，指令带 intlv）。
        return tensor_region_base(name) + static_cast<uint64_t>(kb) * fixed_block_bytes();
    }
    auto it = desc_.inputs.find(name);
    const uint64_t chunk =
        (it != desc_.inputs.end()) ? static_cast<uint64_t>(it->second.word_count) * 16u : 0u;
    return tensor_region_base(name) + static_cast<uint64_t>(kb) * chunk;
}

uint64_t MatmulF16LsuOp::store_gr_base() const {
    // 固定槽位图：out0@0x7000_0000（ch7）；RTL phys = base + smc×store_intlv(32B)。
    // 多 tile：+t×(num_smc×out_words×16)（fixed_tile_store_off_，仅装配阶段设置）。
    if (slot_map_fixed()) return 0x70000000ull + gr_tile_offset_ + fixed_tile_store_off_;
    // store 落在所有输入区域之后（区域 stride 已 256B 对齐，末端天然对齐）。
    uint64_t offset = 0;
    for (auto& [name, port] : desc_.inputs) {
        (void)name;
        offset += region_stride_bytes(port.word_count);
    }
    return offset + gr_tile_offset_;
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_store_iq_files() const {
    // fixed 槽位图走基类（8 SMC 写同一槽窗内的各自切片，与逐 round 32B 不是同一套）。
    if (slot_map_fixed()) return LsuOpBase::generate_store_iq_files();
    return generate_store_iq_files_for_tile(desc_.output.word_offset, store_gr_base());
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_store_iq_files_for_tile(
    uint16_t word_offset, uint64_t gr_base) const {
    // 逐 round 32B 发码（照 MatMul_NT_w4f16 的 D5）：bank7 的 word_count 个 f32 word
    //   → word_count/2 个 256B 块（每块 2 行 × 32 列），第 k 块落到 gr_base + k*256，
    //   SMC s 的 32B 在该块内偏移 s*32（store intlv=0x20 时拼成连续 256B；默认
    //   0x10000000 时各 SMC 独占通道，由 verify_ddr_v3.py 按地址重建扁平顺序）。
    // 2 拍(32B) 是 STBAXI 的最小安全 burst（brst=0 单拍会挂死 AXI）。
    // M=1（2 word → 1 burst）与基类 append_bulk_store 的结果逐字节等价；M=8 → 4 burst。
    // word_offset：STB 从 bank7 读起的 word 基址（多 tile 时 = tile_j*out_words）。
    const uint16_t words = desc_.output.word_count;
    std::vector<op::IqInstructionFile> all;
    auto p = build_store_params(desc_.output.bank, word_offset, words, gr_base);
    for (auto& f : op::emit_store_iq_files(p)) {
        if (f.para_iq_id == iq::IQ_ID_STB) all.push_back(std::move(f));
    }
    const uint16_t bursts = static_cast<uint16_t>(words / 2u);
    for (uint16_t k = 0; k < bursts; ++k) {
        auto ps = p;
        ps.para_brst = 1;             // 2 拍 = 32B
        ps.para_stbaxi_loops = 0;
        ps.para_stbaxi_inc = 0x0100;  // 段间 256B（仅 k=1 时用得到，与下面 base 步进一致）
        ps.para_gr_base_addr = gr_base + static_cast<uint64_t>(k) * 256u;
        for (auto& f : op::emit_store_iq_files(ps)) {
            if (f.para_iq_id == iq::IQ_ID_STBAXI) all.push_back(std::move(f));
        }
    }
    return all;
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_store_iq_files_fixed_tile(
    uint16_t word_offset, uint64_t gr_base) const {
    // fixed 槽位图的参数化发码：与基类 LsuOpBase::generate_store_iq_files() 逐字节
    // 同构（store intlv=out_words×16，8 SMC 各写槽窗内自己切片），仅 word_offset/gr_base
    // 显式传入（多 tile：word_offset=t×out_words，gr_base=0x7000_0000+t×256B）。
    if (!desc_.bulk_mode) {
        auto p = build_store_params(desc_.output.bank, word_offset,
                                    desc_.output.word_count, gr_base);
        return op::emit_store_iq_files(p);
    }
    std::vector<op::IqInstructionFile> all;
    append_bulk_store(all, desc_.output.bank, word_offset, desc_.output.word_count, gr_base);
    return all;
}

void MatmulF16LsuOp::append_load_port_iq(std::vector<op::IqInstructionFile>& all,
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
        // ur_wr_line_cnt 仅 8bit（LDB 指令域 [23:16]）：word_count>255 时
        // build_load_params 的 (word_count & 0xFF) 回绕（256→0），LDB FSM 的
        // 退出条件 line_cnt==line_sum-1 永不成立 → load stage 卡死（A1 的
        // b_words=256 触发；ur_wr_line_sum=0*per_line=0，0-1 回绕 8191）。
        // 拆成多条 ≤255 行的 LDB：数据由 LDBAXI 按 FIFO 序供给，逐条顺序消费，
        // LDBAXI 侧无需改动。chunk 取 128（2 的幂；UR 字地址仅 8bit，单 bank
        // 256 word，拆分后各条 ur_off+chunk 不得跨 256 界）。word_count≤255
        // 时循环恰走一遍，产物与原单条路径逐字节一致。
        uint16_t remaining = word_count;
        uint16_t ur_off = ur_word_offset;
        while (remaining > 0) {
            const uint16_t chunk = (remaining > 255u) ? 128u : remaining;
            if (static_cast<uint32_t>(ur_off) + chunk > 256u) {
                throw std::runtime_error(
                    "append_load_port_iq: LDB split crosses 256-word UR bank boundary");
            }
            auto pc = p;
            pc.para_ur_addr = compose_ur_addr(bank, ur_off);
            pc.para_ur_wr_line_cnt = static_cast<uint8_t>(chunk);
            auto lf = op::emit_load_iq_files(pc);
            for (auto& f : lf) {
                if (f.para_iq_id == iq::IQ_ID_LDB) all.push_back(std::move(f));
            }
            remaining = static_cast<uint16_t>(remaining - chunk);
            ur_off = static_cast<uint16_t>(ur_off + chunk);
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

uint64_t MatmulF16LsuOp::bank_clear_zero_base() const {
    // D6 零区基址（bank7 零区 32KB 足迹 @ 返回值，bank6 零区 32KB @ +0x8000，
    // 共 64KB——slice8 交错 phys=gr_base+smc×4096，每 bank 8 SMC×4KB）。
    // 要求：落在 HBM init 镜像覆盖范围内且内容确定为 0（FPGA HBM 上电内容不定，
    // 未覆盖地址读回随机值会让清零失效）——fixed 由 assemble 在窗口图像显式填零，
    // channel 由 generate_hbm_data 把覆盖范围扩到本基址+0x2000。
    if (slot_map_fixed()) {
        // A 窗（ch0 @0x0）内 A 数据总跨度之后 64KB 对齐处。A 跨 tile 共享：
        // 跨度 = nkb×fixed_block_bytes，不随 tile 数增长，A 窗余量远大于 B 窗
        // （B 窗在 2 tile 仿真时恰满 1MiB，装不下零区；130 tile FPGA 包 B 窗
        // 68MB 顶到窗沿同理）。slice8 交错下清零 LDBAXI 的物理地址 =
        // gr_base + smc×gr_intlv_addr(=4096)，bank7+bank6 两路 256 词
        // 共覆盖 [base, base+64KB)（每 SMC 每 bank 连续 4KB 切片），
        // A 窗 1MiB 内放得下（K=4096 时 A 数据 512KB）。
        const uint64_t a_span = static_cast<uint64_t>(num_k_blocks()) * fixed_block_bytes();
        return (a_span + 0xFFFFull) & ~0xFFFFull;
    }
    // channel：镜像覆盖 [0, img_end)（见 generate_hbm_data 的 total_bytes），
    // 零区取镜像末之后 64KB 对齐 + 再隔 64KB（与 store 落点留足间隔，照 NT D6 口径）。
    const uint32_t tiles = std::max(1u, n_tile_count());
    const uint64_t img_end =
        (store_gr_base() - gr_tile_offset_) +
        (tiles > 1u ? static_cast<uint64_t>(tiles - 1u) * per_tile_footprint_bytes() : 0u);
    return ((img_end + 0xFFFFull) & ~0xFFFFull) + 0x10000ull;
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_bank_clear_iq_files() const {
    // D6：launch 首 stage，bank7 整 256 词 + bank6 整 256 词从 HBM 零区 bulk-load 全零
    // （设计说明见 .h 声明注释）。每条 ≤128 词，规避 ur_wr_line_cnt 8bit 回绕
    // （256→0 卡死，见 append_load_port_iq 注释）；LDBAXI 侧由 append_load_port_iq
    // 按 word_count 自带 burst 段，无需特判。
    std::vector<op::IqInstructionFile> all;
    const uint64_t z7 = bank_clear_zero_base();
    // slice8 交错：phys = gr_base + smc×4096，每 bank 的 2×128 词（2×2048B）在
    // 每个 SMC 的 4KB 切片内恰好拼成连续 4KB（第二条 LDB 的 gr_base+0x800 接上
    // 第一条的 2048B 末端）→ 每 bank 实际足迹 = 8 SMC×4KB = 32KB 连续。
    // bank6 零区放 z7+0x8000（+32KB），两 bank 共 [z7, z7+64KB)。
    // channel 布局 intlv=0x10000000（各 SMC 独占通道、窗内同偏移），footprint
    // 每通道仍是 [z7, z7+64KB) 的同形区域，同一偏移安排两式通用。
    const uint64_t z6 = z7 + 0x8000ull;
    append_load_port_iq(all, 7u, 0u,   128u, z7,          0u);
    append_load_port_iq(all, 7u, 128u, 128u, z7 + 0x800u, 0u);
    append_load_port_iq(all, 6u, 0u,   128u, z6,          0u);
    append_load_port_iq(all, 6u, 128u, 128u, z6 + 0x800u, 0u);
    return all;
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_load_iq_files_for_k_block(
    uint32_t k_block) const {
    return generate_load_iq_files_for_k_batch(k_block, 1u);
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_load_iq_files_for_k_batch(
    uint32_t kb_begin, uint32_t batch_n) const {
    std::vector<op::IqInstructionFile> all;
    if (batch_n == 0) return all;

    for (uint32_t i = 0; i < batch_n; ++i) {
        const uint32_t kb = kb_begin + i;
        const uint8_t inst_id = static_cast<uint8_t>(kb & 0xFu);

        // A/B：第 i 块写到 UR 连续槽位 word_offset + i*words；HBM 源 = 各自张量区域内第 kb 块
        for (const char* name : {"a_tensor", "b_tensor"}) {
            auto it = desc_.inputs.find(name);
            if (it == desc_.inputs.end()) continue;
            const auto& port = it->second;
            const uint16_t ur_off = static_cast<uint16_t>(
                port.word_offset + i * port.word_count);
            append_load_port_iq(all, port.bank, ur_off, port.word_count,
                                tensor_block_base(name, kb), inst_id);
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
            const uint8_t inst_id = static_cast<uint8_t>(kb & 0xFu);
            for (const char* name : {"zp_tensor", "scale_tensor"}) {
                auto it = desc_.inputs.find(name);
                if (it == desc_.inputs.end()) continue;
                const auto& port = it->second;
                append_load_port_iq(all, port.bank, ur_off, port.word_count,
                                    tensor_block_base(name, kb), inst_id);
            }
        }
    }
    return all;
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_compute_iq_files() const {
    return generate_compute_iq_files_for_k_block(0, 0, 0, 0, 0);
}

std::vector<op::IqInstructionFile> MatmulF16LsuOp::generate_compute_iq_files_for_k_block(
    uint8_t a_addr, uint8_t b_addr, uint32_t k_block,
    uint8_t zp_addr, uint8_t scale_addr, uint8_t out_addr) const {
    app::AppOperatorRequest req;
    std::mt19937 rng(cfg_.seed_base);
    std::uniform_real_distribution<float> data_dist(-1.0f, 1.0f);
    op::MatmulF16Op mm_op;
    mm_op.fill_random_request(req, rng, data_dist, "fp16");

    auto set_i32 = [&](const std::string& key, int32_t v) {
        app::AppTensorDesc d;
        d.para_data_i32.clear();
        d.para_data_i32.push_back(v);
        req.para_parameters[key] = d;
    };
    set_i32("M", static_cast<int32_t>(m_rows()));
    set_i32("K", static_cast<int32_t>(k_chunk()));
    if (is_m1()) set_i32("K_tile", static_cast<int32_t>(op::kMatmulF16M1KTile));
    set_i32("a_addr", a_addr);
    set_i32("b_addr", b_addr);
    set_i32("input_addr", a_addr);
    set_i32("other_addr", b_addr);
    set_i32("k_block", static_cast<int32_t>(k_block));
    set_i32("scale_addr", scale_addr);
    set_i32("zp_addr", zp_addr);
    // bank7 累加器 word 基址（Phase A 的 bank2 暂存与 Phase B 的 bank7 读写都随它平移，
    // 见 matmul_f16_op.cpp para_out_addr）；多 tile 时 = (tile_j % acc_slots)*out_words
    // （acc_slots=256/out_words）。t<acc_slots 各 tile 槽位互不覆盖、靠 UR 起始全零；
    // t≥acc_slots 回绕复用，由 op 层 k_block==0 覆写语义清残留（读恒零 bank6）。
    set_i32("out_addr", static_cast<int32_t>(out_addr));
    set_i32("output_addr", static_cast<int32_t>(out_addr));
    set_i32("group_size", static_cast<int32_t>(quant_group_size()));
    set_i32("quantized", is_fp16() ? 0 : 1);

    std::unique_ptr<op::OpInstructionsBase> inst(mm_op.compile(req));
    return inst->get_iq_files();
}

uint16_t MatmulF16LsuOp::compute_body_cycles() const {
    app::AppOperatorRequest req;
    std::mt19937 rng(cfg_.seed_base);
    std::uniform_real_distribution<float> data_dist(-1.0f, 1.0f);
    op::MatmulF16Op mm_op;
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
        kt.para_data_i32.push_back(static_cast<int32_t>(op::kMatmulF16M1KTile));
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

uint16_t MatmulF16LsuOp::load_block_cycles() const {
    if (const char* e = std::getenv("MM_LOAD_CYCLES")) {
        const int v = std::atoi(e);
        if (v > 0 && v <= 65535) return static_cast<uint16_t>(v);
    }
    return 64u;
}

uint16_t MatmulF16LsuOp::compute_after_load_gap() const {
    if (const char* e = std::getenv("MM_COMPUTE_GAP")) {
        const int v = std::atoi(e);
        if (v >= 0 && v <= 65535) return static_cast<uint16_t>(v);
    }
    return 10u;
}

void MatmulF16LsuOp::extract_zp_scale_cols(std::vector<uint8_t>& zp_col,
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
    op::MatmulF16Op mm_op;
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

void MatmulF16LsuOp::build_test_tensors(uint8_t smc_id, uint32_t seed,
                                   std::vector<float>& a,
                                   std::vector<uint8_t>& bq_u4,
                                   std::vector<uint8_t>& zp_bank0,
                                   std::vector<uint8_t>& scale_bank0) const {
    std::vector<float> b_fp32_unused;
    build_test_tensors(smc_id, seed, a, bq_u4, b_fp32_unused, zp_bank0, scale_bank0);
}

void MatmulF16LsuOp::build_test_tensors(uint8_t smc_id, uint32_t seed,
                                   std::vector<float>& a,
                                   std::vector<uint8_t>& bq_u4,
                                   std::vector<float>& b_fp32,
                                   std::vector<uint8_t>& zp_bank0,
                                   std::vector<uint8_t>& scale_bank0,
                                   uint32_t b_cols) const {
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
        op::MatmulF16Op mm_op;
        mm_op.fill_random_request(req, rng, data_dist, "fp16");

        const auto a_it = req.para_inputs.find("a_tensor");
        const auto b_it = req.para_inputs.find("b_tensor");
        if (a_it == req.para_inputs.end() || b_it == req.para_inputs.end()) return;

        a = a_it->second.para_data_f32;
        constexpr size_t kNCols = 64u;
        const size_t kTot = static_cast<size_t>(k_total());
        if (is_fp16()) {
            // 窗口宽度：b_cols==0 → n_total() 全宽（旧行为）；多 tile 时只建
            // 32×n_tile_count 列的窗口（多 tile 路径的 n_stride/col 都相对窗口）。
            const size_t cols = b_cols ? static_cast<size_t>(b_cols) : static_cast<size_t>(n_total());
            b_fp32 = b_it->second.para_data_f32;
            // 窗口起点：多 tile 且 col_base()>0 时先物化到 col_base()+cols 宽，再按行
            // 切片 [col_base, col_base+cols)（旧实现窗口恒从全局列 0 起、无视
            // col_base ⇒ START>0 且 COUNT>1 时 pack/golden 都拿错列——自洽仍 PASS
            // 但 meta 的 col_base 说谎）。col_base==0 时逐字节等价于旧行为。
            // 注意：窗口值依赖物化宽度（rng 顺填），同 (START,COUNT,seed) 的
            // channel 与 fixed 产物窗口逐字节一致，可交叉验证。
            const size_t col0 =
                (b_cols && col_base() > 0) ? static_cast<size_t>(col_base()) : 0u;
            const size_t src_w = col0 + cols;
            // MM_N>64：源请求只有 64 列，扩展列继续用同一 rng 随机填充（确定性随 seed）。
            const size_t want_b = kTot * src_w;
            if (b_fp32.size() < want_b) {
                const size_t old_n = b_fp32.size();
                b_fp32.resize(want_b, 0.0f);
                for (size_t i = old_n; i < want_b; ++i) b_fp32[i] = data_dist(rng);
            }
            if (b_fp32.size() > want_b) b_fp32.resize(want_b);
            if (col0 > 0) {
                std::vector<float> win(kTot * cols);
                for (size_t k = 0; k < kTot; ++k) {
                    std::copy_n(b_fp32.begin() + static_cast<ptrdiff_t>(k * src_w + col0),
                                static_cast<ptrdiff_t>(cols),
                                win.begin() + static_cast<ptrdiff_t>(k * cols));
                }
                b_fp32.swap(win);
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
    op::MatmulF16Op::pack_zp_dense_interleave(zp_col, desc_.num_smc, kZpWordsPerSmc, zp_smc);
    op::MatmulF16Op::pack_scale_dense_interleave(scale_col, desc_.num_smc, kScaleWordsPerSmc, scale_smc);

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

void MatmulF16LsuOp::pack_smc_kblock_tensors(
    const std::vector<float>& a, const std::vector<uint8_t>& bq_u4,
    const std::vector<float>& b_fp32, uint32_t kb,
    std::vector<std::vector<uint8_t>>& smc_a,
    std::vector<std::vector<uint8_t>>& smc_b,
    size_t n_stride_ovr, size_t col_base_ovr,
    const std::vector<uint16_t>* b16_pre) const {
    const size_t n_stride = n_stride_ovr ? n_stride_ovr : static_cast<size_t>(n_total());
    const size_t col0 = (col_base_ovr == ~size_t(0)) ? static_cast<size_t>(col_base())
                                                     : col_base_ovr;
    if (is_fp16()) {
        std::vector<uint16_t> b_bits_local;
        const std::vector<uint16_t>* bits = b16_pre;
        if (!bits) {
            b_bits_local.resize(b_fp32.size(), 0u);
            for (size_t i = 0; i < b_fp32.size(); ++i) {
                b_bits_local[i] = app::float32_to_float16(b_fp32[i]);
            }
            bits = &b_bits_local;
        }
        if (is_m1()) {
            // M=1 GEMV：A 1×K_tile fake 8×32 间插；B 8 段×K32 叠放（n_stride/col_base 列窗）。
            // A1（MM_M1_GEMV_A1=1）：64 列/tile，8 段×(K32×64) 叠放 + 64-word 块置换
            // → 256 word/SMC；本地槽 n = 列 8s+4*(n/4)+(3-n%4)，2 全真 out word（无 pad）。
            op::MatmulF16Op::pack_a_m1_dense_interleave_kblock(
                a, desc_.num_smc, a_words_per_smc(), kb, smc_a, /*replicate=*/false);
            if (m1_gemv_a1()) {
                op::MatmulF16Op::pack_b_fp16_m1_a1_dense_interleave_kblock(
                    *bits, desc_.num_smc, b_words_per_smc(), kb, smc_b, n_stride, col0);
            } else {
                op::MatmulF16Op::pack_b_fp16_m1_dense_interleave_kblock(
                    *bits, desc_.num_smc, b_words_per_smc(), kb, smc_b, n_stride, col0);
            }
        } else {
            op::MatmulF16Op::pack_a_dense_interleave_kblock(a, desc_.num_smc, a_words_per_smc(), kb,
                                                            smc_a);
            op::MatmulF16Op::pack_b_fp16_dense_interleave_kblock(
                *bits, desc_.num_smc, b_words_per_smc(), kb, smc_b, n_stride, col0);
        }
    } else if (is_m1()) {
        op::MatmulF16Op::pack_a_m1_dense_interleave_kblock(a, desc_.num_smc, a_words_per_smc(), kb,
                                                           smc_a, /*replicate=*/false);
        op::MatmulF16Op::pack_bq_m1_dense_interleave_kblock(bq_u4, desc_.num_smc, b_words_per_smc(),
                                                            kb, smc_b);
    } else {
        op::MatmulF16Op::pack_a_dense_interleave_kblock(a, desc_.num_smc, a_words_per_smc(), kb,
                                                        smc_a);
        op::MatmulF16Op::pack_bq_dense_interleave_kblock(bq_u4, desc_.num_smc, b_words_per_smc(), kb,
                                                         smc_b);
    }
}

void MatmulF16LsuOp::build_hbm_slot_images(
    std::map<uint32_t, std::map<uint64_t, std::array<uint8_t, 16>>>& win) const {
    // 固定槽位图（slice8）：8 个 SMC 共享同一槽窗，镜像按「窗口（=addr[31:28]）→ 行→16B」摊布。
    //   ch0 @0x0        → 全 SMC × 全 K 块的 A 切片（行 (kb*8+s)*128 + w）
    //   ch1 @0x1000_0000 → 全 SMC × 全 K 块的 B 切片
    // 与 LDBAXI 的实际物理地址 phys = gr_base + smc × gr_intlv_addr(=2048) 严格一致。
    auto put_bytes = [&](uint64_t addr, const uint8_t* p, size_t n) {
        for (size_t off = 0; off < n; off += 16) {
            const uint64_t a64 = addr + off;
            const uint32_t ch = static_cast<uint32_t>((a64 >> 28) & 0x7u);
            // 行号必须取完整窗内偏移（28bit）：TB 的 1MiB SRAM 只认 addr&0xFFFFF，
            // 但镜像文件是给 runner 流式灌整块 HBM 的；fixed 多 tile 的 B 窗可超
            // 1MiB（MM_HBM_BYTES 放宽），照旧掩 20bit 会让 tile≥4 回绕覆盖前 4 个
            // tile 的数据。偏移 <1MiB 时两式相等，旧产物逐字节不变。
            const uint64_t line = (a64 & 0x0FFFFFFFu) >> 4;
            auto& word = win[ch][line];
            const size_t take = std::min<size_t>(16u, n - off);
            std::memcpy(word.data(), p + off, take);
        }
    };

    // 多 tile：B 只建 tile_cols()×tiles 列窗口（含 col_base 偏移，与 pack/golden 同源）；
    // tile t 的 B 切片经 fixed_tile_b_off_ = t×nkb×fixed_block_bytes 平移到窗内后段，
    // A 跨 tile 共享（GEMV 激活相同）仅 t==0 铺一次。单 tile 全宽（旧行为）。
    const uint32_t tiles = n_tile_count();
    const uint32_t b_cols = (tiles > 1u) ? tile_cols() * tiles : 0u;
    const size_t n_stride =
        (tiles > 1u) ? static_cast<size_t>(tile_cols() * tiles) : static_cast<size_t>(n_total());
    const uint64_t saved_b_off = fixed_tile_b_off_;

    for (uint8_t smc = 0; smc < desc_.num_smc; ++smc) {
        std::vector<float> a;
        std::vector<uint8_t> bq_u4;
        std::vector<float> b_fp32;
        std::vector<uint8_t> zp_dummy;
        std::vector<uint8_t> scale_dummy;
        build_test_tensors(smc, cfg_.seed_base, a, bq_u4, b_fp32, zp_dummy, scale_dummy, b_cols);

        // fp16 转换提升：本 SMC 一次性转完窗口，各 (tile,kb) 复用（旧做法每个
        // (smc,kb) pack 调用各转一遍全幅 B，是 host 侧最大耗时点）。
        std::vector<uint16_t> b16;
        const std::vector<uint16_t>* b16p = nullptr;
        if (is_fp16()) {
            b16.resize(b_fp32.size(), 0u);
            for (size_t i = 0; i < b_fp32.size(); ++i) {
                b16[i] = app::float32_to_float16(b_fp32[i]);
            }
            b16p = &b16;
        }

        for (uint32_t t = 0; t < tiles; ++t) {
            if (tiles > 1u) {
                fixed_tile_b_off_ = static_cast<uint64_t>(t) * num_k_blocks() *
                                    fixed_block_bytes();
            }
            const size_t col0 =
                (tiles > 1u) ? (static_cast<size_t>(t) * tile_cols()) : ~size_t(0);
            for (uint32_t kb = 0; kb < num_k_blocks(); ++kb) {
                std::vector<std::vector<uint8_t>> smc_a;
                std::vector<std::vector<uint8_t>> smc_b;
                pack_smc_kblock_tensors(a, bq_u4, b_fp32, kb, smc_a, smc_b,
                                        n_stride, col0, b16p);
                if (smc_a.size() <= smc || smc_b.size() <= smc) continue;

                const uint64_t smc_off = static_cast<uint64_t>(smc) * fixed_slice_bytes();
                if (t == 0) {  // A 跨 tile 共享：只铺一次
                    const uint64_t a_base = tensor_block_base("a_tensor", kb) + smc_off;
                    const size_t a_n =
                        std::min(smc_a[smc].size(), static_cast<size_t>(a_words_per_smc()) * 16u);
                    put_bytes(a_base, smc_a[smc].data(), a_n);
                }
                const uint64_t b_base = tensor_block_base("b_tensor", kb) + smc_off;
                const size_t b_n =
                    std::min(smc_b[smc].size(), static_cast<size_t>(b_words_per_smc()) * 16u);
                put_bytes(b_base, smc_b[smc].data(), b_n);
            }
        }
    }
    fixed_tile_b_off_ = saved_b_off;
}

void MatmulF16LsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                  std::vector<uint8_t>& hbm_bytes) const {

    if (slot_map_fixed()) {
        // 固定槽位图：镜像按窗口（通道）生成，见 build_hbm_slot_images / assemble_multistage_case。
        // 本函数按 SMC 出图（channel-private），store_gr_base=0x7000_0000 会要求 2GB 缓冲，禁用。
        hbm_bytes.clear();
        return;
    }
    std::vector<float> a;
    std::vector<uint8_t> bq_u4;
    std::vector<float> b_fp32;
    std::vector<uint8_t> zp_dummy;
    std::vector<uint8_t> scale_dummy;
    // 多 tile：B 只建 tile_cols()×tiles 列窗口（n_stride 同步按窗口）；单 tile 全宽（旧行为）。
    const uint32_t tiles = n_tile_count();
    const uint32_t b_cols = (tiles > 1u) ? tile_cols() * tiles : 0u;
    build_test_tensors(smc_id, seed, a, bq_u4, b_fp32, zp_dummy, scale_dummy, b_cols);
    const size_t n_stride = (tiles > 1u) ? static_cast<size_t>(tile_cols() * tiles)
                                         : static_cast<size_t>(n_total());
    const uint64_t per_tile = per_tile_footprint_bytes();

    // fp16 转换提升：本 SMC 一次性转完窗口（旧做法在每个 (smc,kb) pack 调用里
    // 各转一遍全幅 B：单 tile ≈128 遍、多 tile 会再乘 tiles，是 host 侧最大耗时点）。
    std::vector<uint16_t> b16;
    const std::vector<uint16_t>* b16p = nullptr;
    if (is_fp16()) {
        b16.resize(b_fp32.size(), 0u);
        for (size_t i = 0; i < b_fp32.size(); ++i) {
            b16[i] = app::float32_to_float16(b_fp32[i]);
        }
        b16p = &b16;
    }

    // HBM init 覆盖 [0, store_gr_base)：tensor-major 布局下 = 所有输入区域末端。
    // 多 tile：末 tile 的输入区末端 = (tiles-1)*per_tile + 本地脚印（中间 tile 的 store
    // 区在镜像内为 0，仿真中由 STBAXI 覆写，与单 tile 时 store 区不进镜像同口径）。
    // 另需覆盖 D6 清零 stage 的零区（bank_clear_zero_base() 起 64KB，内容全 0；
    // channel 布局各 SMC 独占通道、窗内足迹同形 [base, base+64KB)）。
    const uint64_t total_bytes = std::max<uint64_t>(
        (store_gr_base() - gr_tile_offset_) + (tiles > 1u ? (tiles - 1u) * per_tile : 0u),
        bank_clear_zero_base() + 0x10000u);
    hbm_bytes.assign(total_bytes, 0u);

    // DDR/HBM 布局（多 stage 与扁平统一，tensor-major）：每个张量的所有 K 块密铺成一个
    // 连续区域（A 区 | B 区，区域基址 256B 对齐），区域内按 K 块顺序排布。
    // A、B 各自「列优先密铺」+ 2-word 间插。
    // fp16 的 B 在间插2 之前先过一次 32-word 块置换，于是 SMC s 拿到**连续 4 列**：
    // 本地槽 n = 列 col_base+4s+(3-n)（倒序），写回时槽 n 落第 (3-n) 个 fp32
    // ⇒ 字内第 m 个 fp32 = 列 col_base+4s+m。
    // A 不走置换（列号即 GEMV 的行号），仍是 2-word 间插的 {2s, 2s+1, 2s+16, 2s+17}。
    // GPTQ 的 u4 分支属死代码（para_quantized 恒 false），未接置换。
    std::vector<std::vector<uint8_t>> smc_a;
    std::vector<std::vector<uint8_t>> smc_b;
    // 多 tile：tile t 的 A/B 数据经 gr_tile_offset_ = t*per_tile 错峰平移
    // （基类 tensor_block_base 加 gr_tile_offset_）；列窗 = 窗口内第 t*tile_cols() 列。
    const uint64_t saved_off = gr_tile_offset_;
    for (uint32_t t = 0; t < tiles; ++t) {
        if (tiles > 1u) gr_tile_offset_ = static_cast<uint64_t>(t) * per_tile;
        const size_t col0 =
            (tiles > 1u) ? (static_cast<size_t>(t) * tile_cols()) : ~size_t(0);
    for (uint32_t kb = 0; kb < num_k_blocks(); ++kb) {
        pack_smc_kblock_tensors(a, bq_u4, b_fp32, kb, smc_a, smc_b,
                                n_stride, col0, b16p);
        if (smc_a.size() <= smc_id || smc_b.size() <= smc_id) continue;

        const uint64_t a_base = tensor_block_base("a_tensor", kb);
        const uint64_t b_base = tensor_block_base("b_tensor", kb);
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
            const uint64_t zp_base = tensor_block_base("zp_tensor", kb);
            const uint64_t sc_base = tensor_block_base("scale_tensor", kb);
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
                op::MatmulF16Op::pack_zp_dense_interleave(zp_col, desc_.num_smc, kZpWordsPerSmc, zp_smc);
                op::MatmulF16Op::pack_scale_dense_interleave(scale_col, desc_.num_smc, kScaleWordsPerSmc,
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
        op::MatmulF16Op::pack_zp_dense_interleave(zp_col, desc_.num_smc, kZpWordsPerSmc, zp_smc);
        op::MatmulF16Op::pack_scale_dense_interleave(scale_col, desc_.num_smc, kScaleWordsPerSmc,
                                                scale_smc);
        if (smc_id < zp_smc.size() && desc_.inputs.count("zp_tensor")) {
            const uint64_t zp_base = tensor_block_base("zp_tensor", kb);
            const size_t zp_n = std::min(zp_smc[smc_id].size(),
                                         static_cast<size_t>(kZpWordsPerSmc) * 16u);
            std::copy(zp_smc[smc_id].begin(), zp_smc[smc_id].begin() + static_cast<ptrdiff_t>(zp_n),
                      hbm_bytes.begin() + static_cast<ptrdiff_t>(zp_base));
        }
        if (smc_id < scale_smc.size() && desc_.inputs.count("scale_tensor")) {
            const uint64_t sc_base = tensor_block_base("scale_tensor", kb);
            const size_t sc_n = std::min(scale_smc[smc_id].size(),
                                         static_cast<size_t>(kScaleWordsPerSmc) * 16u);
            std::copy(scale_smc[smc_id].begin(),
                      scale_smc[smc_id].begin() + static_cast<ptrdiff_t>(sc_n),
                      hbm_bytes.begin() + static_cast<ptrdiff_t>(sc_base));
        }
        }  // !is_m1
    }
    }  // tiles
    gr_tile_offset_ = saved_off;
}

void MatmulF16LsuOp::generate_golden_for_smc(
    uint8_t smc_id,
    const std::map<std::string, std::vector<uint8_t>>& /*input_datas*/,
    std::vector<uint8_t>& golden_out) const {
    // 单 tile 旧口径：全宽 B、列窗 col_base()。
    generate_golden_impl_for_smc(smc_id, 0u, static_cast<size_t>(n_total()),
                                 static_cast<size_t>(col_base()), golden_out);
}

void MatmulF16LsuOp::generate_golden_impl_for_smc(
    uint8_t smc_id, uint32_t b_cols, size_t n_stride, size_t col_base_n,
    std::vector<uint8_t>& golden_out) const {
    std::vector<float> a;
    std::vector<uint8_t> bq_u4;
    std::vector<float> b_fp32;
    std::vector<uint8_t> zp_bank0;
    std::vector<uint8_t> scale_bank0;
    build_test_tensors(smc_id, cfg_.seed_base, a, bq_u4, b_fp32, zp_bank0, scale_bank0, b_cols);

    // K 全归约：逐 K 块算 partial（GPTQ 已×scale；fp16 无 scale），再 fp32 累加到 bank7。
    const uint32_t nkb = num_k_blocks();
    std::vector<float> acc;
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        std::vector<uint8_t> blk;
        bool ok = false;
        if (is_fp16()) {
            if (is_m1()) {
                // M=1 GEMV golden：列窗 [col_base, col_base+tile_cols)，8 段 K32 partial
                // + fp32 求和；32 列版 → 1 word（另 1 word 补零 pad），A1 64 列版 → 2 全真 word。
                if (m1_gemv_a1()) {
                    ok = op::MatmulF16Op::compute_bank2_golden_fp16_m1_a1_ktile(
                        smc_id, a, b_fp32, kb, blk, n_stride, col_base_n);
                } else {
                    ok = op::MatmulF16Op::compute_bank2_golden_fp16_m1_ktile(
                        smc_id, a, b_fp32, kb, blk, n_stride, col_base_n);
                }
            } else {
                // M=8 golden：列窗与 pack 保持一致（n_stride/col_base）；列归属 = 4s+(3-n)。
                ok = op::MatmulF16Op::compute_bank2_golden_fp16_kchunk(
                    smc_id, a, b_fp32, kb, blk, n_stride, col_base_n);
            }
        } else {
            std::vector<uint8_t> zp_col;
            std::vector<float> scale_col;
            extract_zp_scale_cols(zp_col, scale_col, kb);
            if (is_m1()) {
                ensure_external_loaded();
                if (ext_.valid) {
                    ok = op::MatmulF16Op::compute_bank2_golden_m1_ktile(
                        smc_id, a, bq_u4, ext_.zp, ext_.scale, kb, ext_.group_size, blk);
                } else {
                    ok = op::MatmulF16Op::compute_bank2_golden_m1_ktile(smc_id, a, bq_u4, zp_col, scale_col,
                                                                  kb, blk);
                }
            } else {
                ok = op::MatmulF16Op::compute_bank2_golden_kchunk(smc_id, a, bq_u4, zp_col, scale_col, kb,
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

bool MatmulF16LsuOp::assemble_full_case() const {
    if (const char* e = std::getenv("MM_MULTISTAGE")) {
        if (e[0] == '1') return assemble_multistage_case();
    }

    if (is_m1()) {
        // M=1 GEMV：K_tile=256、B 128 word/SMC，需要逐 K 块 LDB 换入（多 stage），
        // 扁平 case 的「一次预填 + 块间 LDB」编排不支持该布局，禁止静默走错路。
        throw std::runtime_error(
            "MatmulF16LsuOp::assemble_full_case: M=1 仅支持 MM_MULTISTAGE=1（多 stage 编排）");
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
            op::MatmulF16Op::pack_a_dense_interleave_kblock(a_tensor, desc_.num_smc, a_words_per_smc(), 0,
                                                       smc_a);
            std::vector<uint16_t> b_bits(b_fp32.size(), 0u);
            for (size_t i = 0; i < b_fp32.size(); ++i) {
                b_bits[i] = app::float32_to_float16(b_fp32[i]);
            }
            op::MatmulF16Op::pack_b_fp16_dense_interleave_kblock(
                b_bits, desc_.num_smc, b_words_per_smc(), 0, smc_b,
                static_cast<size_t>(n_total()), static_cast<size_t>(col_base()));
        } else if (is_m1()) {
            op::MatmulF16Op::pack_a_m1_dense_interleave_kblock(a_tensor, desc_.num_smc, a_words_per_smc(),
                                                          0, smc_a, /*replicate=*/false);
            op::MatmulF16Op::pack_bq_m1_dense_interleave_kblock(bq_u4, desc_.num_smc, b_words_per_smc(), 0,
                                                           smc_b);
        } else {
            op::MatmulF16Op::pack_a_per_smc_kblock(a_tensor, desc_.num_smc, a_words_per_smc(), 0, smc_a);
            op::MatmulF16Op::pack_bq_u4_per_smc_kblock(bq_u4, desc_.num_smc, 0, smc_b);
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
            mf << "  \"layout\": \"tensor_major\",\n";
            // 同 assemble_multistage_case：store 逐 round 32B 版式（详见那边注释）。
            // 这里不补 slot_map/store_intlv —— 保持这条老路径 meta 的既有字段集不变。固定槽位图
            // 下落 fixed_slice，verify 走原有默认分支，行为与改动前一致。
            mf << "  \"store_layout\": \"" << (slot_map_fixed() ? "fixed_slice" : "smc_round_32b")
               << "\",\n";
            mf << "  \"store_round_bytes\": 32,\n";
            mf << "  \"store_round_stride\": 256,\n";
            mf << "  \"store_byte_base\": " << store_gr_base() << ",\n";
            mf << "  \"out_bank\": " << static_cast<int>(desc_.output.bank) << ",\n";
            mf << "  \"out_words\": " << desc_.output.word_count << ",\n";
            mf << "  \"word_bytes\": 16,\n";
            mf << "  \"inputs\": [\n";
            size_t i = 0;
            const size_t ni = desc_.inputs.size();
            for (auto& [name, port] : desc_.inputs) {
                mf << "    {\"name\": \"" << name << "\", \"words\": " << port.word_count
                   << ", \"word_offset\": " << port.word_offset
                   << ", \"byte_base\": " << tensor_region_base(name)
                   << ", \"block_bytes\": " << static_cast<uint64_t>(port.word_count) * 16u << "}"
                   << (++i < ni ? "," : "") << "\n";
            }
            mf << "  ]\n";
            mf << "}\n";
        }
    }

    std::cout << "[MatmulF16LsuOp] Case assembled: " << case_root << " (M=" << m_rows()
              << ", K_total=" << k_total() << ", num_k_blocks=" << num_k_blocks() << ", "
              << static_cast<int>(desc_.num_smc) << " SMCs)" << std::endl;
    return true;
}

bool MatmulF16LsuOp::assemble_multistage_case() const {
    const std::string case_root = cfg_.case_root;

    // N-tile 列窗合法性：本 case 打包 B[:, col_base : col_base + tile_cols()*tiles)。
    const uint32_t tiles = n_tile_count();
    if (static_cast<uint64_t>(col_base()) + static_cast<uint64_t>(tile_cols()) * tiles >
        n_total()) {
        throw std::runtime_error(
            "MatmulF16LsuOp: MM_N_TILE_START/MM_N_TILE_COUNT 越界："
            "col_base(=tile*tile_cols)+tile_cols*count > MM_N");
    }

    // 多 tile 门槛（一次仿真装 tiles 个 tile_cols() 列 tile）。channel 布局受 TB 每通道
    // 1MiB 限制；fixed 槽位图受各槽窗容量限制（仿真 TB 同样每窗 1MiB，FPGA 打包
    // 可用 MM_HBM_BYTES 放宽——FPGA 是整块 HBM，无 1MiB 窗限制）。
    if (tiles > 1u) {
        if (!is_m1() || !is_fp16()) {
            throw std::runtime_error(
                "MatmulF16LsuOp: MM_N_TILE_COUNT>1 暂仅支持 fp16 M=1（GEMV）");
        }
    }
    const uint64_t per_tile = per_tile_footprint_bytes();
    if (tiles > 1u) {
        uint64_t win_bytes = 1ull << 20;  // TB 每通道/窗 HBM SRAM 1MiB（65536×16B）
        if (const char* e = std::getenv("MM_HBM_BYTES")) {
            const uint64_t v = std::strtoull(e, nullptr, 0);
            if (v >= (1ull << 20)) win_bytes = v;  // FPGA 打包放宽窗口容量
        }
        if (slot_map_fixed()) {
            // fixed 各窗占用：A 一份（跨 tile 共享）= nkb×fixed_block_bytes；
            // B = tiles×nkb×fixed_block_bytes；out0 = tiles×num_smc×out_words×16。
            const uint64_t a_bytes =
                static_cast<uint64_t>(num_k_blocks()) * fixed_block_bytes();
            const uint64_t b_bytes = static_cast<uint64_t>(tiles) * a_bytes;
            const uint64_t o_bytes =
                static_cast<uint64_t>(tiles) * desc_.num_smc * out_words() * 16u;
            // D6 零区（A 数据后 64KB 对齐起 64KB：slice8 交错下 bank7/bank6 各
            // 8 SMC×4KB=32KB 足迹）同属 A 窗占用，一并计入。B 窗只计 B 数据。
            const uint64_t a_with_zero =
                ((a_bytes + 0xFFFFull) & ~0xFFFFull) + 0x10000ull;
            const uint64_t worst = std::max(a_with_zero, std::max(b_bytes, o_bytes));
            if (worst > win_bytes) {
                throw std::runtime_error(
                    "MatmulF16LsuOp: MM_N_TILE_COUNT 超出槽窗容量：max(A=" +
                    std::to_string(a_bytes) + ", B=" + std::to_string(b_bytes) +
                    ", out0=" + std::to_string(o_bytes) + ")B > 窗口 " +
                    std::to_string(win_bytes) +
                    "B（仿真 TB 每窗 1MiB ⇒ 上限 " +
                    std::to_string(a_bytes ? (win_bytes / a_bytes) : 0) +
                    " tile；FPGA 打包可设 MM_HBM_BYTES 放宽）");
            }
        } else {
            // D6 零区在图像末端 align64k+64KB 起再占 64KB（bank_clear_zero_base()），
            // 必须一并计入：超过 TB 每通道 1MiB 时 $readmemh 静默截断、清零 stage
            // 读到的是 X 而非 0，旧守卫只查 tiles*per_tile 拦不住（14 tile 即踩）。
            const bool d6_on = (std::getenv("MM_D6_DISABLE") == nullptr);
            const uint64_t need = std::max<uint64_t>(
                static_cast<uint64_t>(tiles) * per_tile,
                d6_on ? bank_clear_zero_base() + 0x10000ull : 0ull);
            const uint32_t cap = static_cast<uint32_t>(win_bytes / per_tile);
            if (need > win_bytes) {
                throw std::runtime_error(
                    "MatmulF16LsuOp: MM_N_TILE_COUNT 超出 HBM 容量：need=" +
                    std::to_string(need) + " > " + std::to_string(win_bytes) +
                    "（per_tile=" + std::to_string(per_tile) +
                    "B → 上限 " + std::to_string(cap) +
                    " tile/仿真；含 D6 零区再降 1-2 tile，MM_D6_DISABLE=1 复原旧口径）");
            }
        }
        // bank7 深度 256 word 不再是 tile 数上限：累加槽按 (t % acc_slots) 回绕复用，
        // 复用槽的残留由 op 层"k_block==0 覆写"语义清除（读恒零 bank6，见
        // matmul_f16_op.cpp Phase B 注释）。t < acc_slots 时产物逐字节不变。
    }

    // 多 K 块 stage 编排：
    //   MM_K_BATCH=1（旧）：[load(kb), compute(kb)] × nkb + store
    //   MM_K_BATCH=N（默认 4）：[load_batch(N→A/B 连续 + zp/scale 按 group 多槽), compute×N]… + store
    // 累加口径：bank7 跨 compute 保留；Phase B 每块 bank7 += bank2×scale。
    // 多 tile：上述序列逐 tile 重复（tile t 的 load/compute/store 各自错峰），
    //   stage 总数 = tiles × (⌈nkb/batch⌉ load + nkb compute + 1 store) ≤ MAX_MULTI_STAGES。
    const uint32_t nkb = num_k_blocks();
    const uint32_t batch = k_batch_size();
    const uint32_t gsz = std::max<uint32_t>(1u, quant_group_size());
    const std::string smi_root = case_root + "/smi_iq_inst";
    const bool fixed_map = slot_map_fixed();
    if (tiles > 1u) {
        const uint32_t stages_per_tile = (nkb + batch - 1u) / batch + nkb + 1u;
        // 上限 16896 = 512 tile × 33 stage。仿真 TB 侧 MAX_MULTI_STAGES=12288 仍
        // 存在（纯 TB localparam），超出 12288 的产物只能出 FPGA 包、不能跑仿真；
        // FPGA runner 无 stage 数上限（aiacc_u280_case_runner.py 按 stage_* 排序装载）。
        // +1 = D6 清零 stage（stage_0，见下）。
        if (static_cast<uint64_t>(tiles) * stages_per_tile + 1u > 16896u) {
            throw std::runtime_error(
                "MatmulF16LsuOp: 总 stage 数 " +
                std::to_string(static_cast<uint64_t>(tiles) * stages_per_tile) +
                " > 16896（生成器上限=512 tile；仿真 TB 另受 MAX_MULTI_STAGES=12288 限制）");
        }
    }

    // bank7 累加槽回绕基数：acc_slots = 256/out_words（M=1 每 tile 2 word → 128 槽）。
    // t < acc_slots 时与旧口径逐字节一致；t ≥ acc_slots 时复用槽位，
    // 由 op 层 k_block==0 覆写语义保证复用槽不受上一占用者残留污染。
    const uint32_t acc_slots = 256u / out_words();
    uint32_t stage_idx = 0u;
    uint32_t num_load_stages = 0u;
    uint32_t num_compute_stages = 0u;
    // D6：stage_0 = bank7+bank6 清零（launch 级重建"累加域恒零"前提，见
    // generate_bank_clear_iq_files 注释）。仿真 TB 下 bank 由 $readmemh 装 0，
    // 此 stage 无副作用；FPGA 全链下清除跨算子残留。此后原 load/compute/store
    // stage 全部后移 1（stage 总数 = tiles×(load+compute+store) + 1）。
    // [D6CTRL] 诊断对照：MM_D6_DISABLE=1 时跳过清零 stage（复现 pre-D6 几何）。
    if (std::getenv("MM_D6_DISABLE") == nullptr) {
        write_iq_hex_files(smi_root + "/stage_" + std::to_string(stage_idx++),
                           generate_bank_clear_iq_files(), {}, {});
        ++num_load_stages;
    }
    const uint64_t saved_off = gr_tile_offset_;
    const uint64_t saved_b_off = fixed_tile_b_off_;
    const uint64_t saved_s_off = fixed_tile_store_off_;
    for (uint32_t t = 0u; t < tiles; ++t) {
        // 多 tile：UR 侧 bank7 累加器基址 = (t % acc_slots)*out_words（compute out_addr
        // 与 STB word_offset 同源）。acc_slots = 256/out_words（M=1 → 128 槽）；
        // t ≥ acc_slots 时回绕复用槽位，残留由 op 层 k_block==0 覆写清除。HBM 侧错峰：
        //   channel → gr_tile_offset_ = t*per_tile（A/B/store 区域整体平移）；
        //   fixed   → A 共享不偏移；B 窗内 +t×(nkb×fixed_block_bytes)、
        //             out0 窗内 +t×(num_smc×out_words×16)（经 tensor_region_base /
        //             store_gr_base 的 fixed 分支生效）。
        if (tiles > 1u) {
            if (fixed_map) {
                fixed_tile_b_off_ = static_cast<uint64_t>(t) * nkb * fixed_block_bytes();
                fixed_tile_store_off_ =
                    static_cast<uint64_t>(t) * desc_.num_smc * out_words() * 16u;
            } else {
                gr_tile_offset_ = static_cast<uint64_t>(t) * per_tile;
            }
        }
        const uint8_t out_addr = static_cast<uint8_t>((t % acc_slots) * out_words());
        // fixed 单 tile 保持基类发码（旧产物逐字节一致）；fixed 多 tile 用同构参数化版。
        auto store_iqs =
            fixed_map
                ? (tiles > 1u ? generate_store_iq_files_fixed_tile(out_addr, store_gr_base())
                              : generate_store_iq_files())
                : generate_store_iq_files_for_tile(out_addr, store_gr_base());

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
                auto compute_iqs = generate_compute_iq_files_for_k_block(
                    a_addr, b_addr, kb + i, zs_addr, zs_addr, out_addr);
                write_iq_hex_files(smi_root + "/stage_" + std::to_string(stage_idx++), {},
                                   compute_iqs, {});
                ++num_compute_stages;
            }
        }
        write_iq_hex_files(smi_root + "/stage_" + std::to_string(stage_idx++), {}, {}, store_iqs);
    }
    gr_tile_offset_ = saved_off;
    fixed_tile_b_off_ = saved_b_off;
    fixed_tile_store_off_ = saved_s_off;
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

        if (!fixed_map) {
            std::vector<uint8_t> hbm_data;
            generate_hbm_data(smc, cfg_.seed_base, hbm_data);
            const std::string hbm_path =
                cfg_.hbm_init_dir + "/memory_init" + std::to_string(smc + 1) + ".hex";
            write_hex_file(hbm_path, hbm_data, 16);
        }

        // golden：单 tile 时 = 旧产物（bank7_final.hex 前 out_words 行有效）。
        // 多 tile：tile t 的结果按【线性】word t*out_words 打包（与 HBM 写回落点
        //   tile t*0x100 同序），bank7_final.hex = 逐 tile golden 顺序平铺——
        //   FPGA runner（aiacc_u280_case_runner.py compare_multitile_span）正是按
        //   golden 行 [t*out_words, (t+1)*out_words) 逐 tile 索引。旧版按
        //   (t%acc_slots)*out_words 回绕写（仿真末整库比对=最后占用者口径），
        //   >acc_slots(128) tile 时该口径是回绕图像，与 runner 线性索引错位，
        //   导致 500-tile 包真机从 tile_0 起全 FAIL（2026-10-23 实案）。
        //   buffer 保至少 256 行兼容 TB 整库 $readmemh；≤128 tile 时线性==
        //   回绕，产物与旧版逐字节一致。另按 tile 写 bank7_tile<t>.hex，
        //   供 verify_ddr_v3.py 逐 tile 的 DDR 比对切片读取。
        std::vector<uint8_t> golden;
        if (tiles == 1u) {
            generate_golden_for_smc(smc, {}, golden);
            if (golden.size() / 16 < 256u) golden.resize(256u * 16u, 0u);
        } else {
            const size_t golden_rows =
                std::max<size_t>(256u, static_cast<size_t>(tiles) * out_words());
            golden.assign(golden_rows * 16u, 0u);
            const uint32_t b_cols = tile_cols() * tiles;
            const size_t win_stride = static_cast<size_t>(b_cols);
            for (uint32_t t = 0u; t < tiles; ++t) {
                std::vector<uint8_t> g;
                generate_golden_impl_for_smc(smc, b_cols, win_stride,
                                             static_cast<size_t>(t) * tile_cols(), g);
                // 32 列版 g=1 word（16B，另 1 word 为 pad）；A1 版 g=2 全真 word（32B）。
                const size_t real =
                    std::min(g.size(), static_cast<size_t>(out_words()) * 16u);
                std::memcpy(&golden[static_cast<size_t>(t) * out_words() * 16u],
                            g.data(), real);
                std::vector<uint8_t> gf(static_cast<size_t>(out_words()) * 16u, 0u);
                std::memcpy(gf.data(), g.data(), real);
                write_hex_file(smc_dir + "/output_bank/bank" +
                                   std::to_string(desc_.output.bank) + "_tile" +
                                   std::to_string(t) + ".hex",
                               gf, 16);
            }
        }
        write_hex_file(
            smc_dir + "/output_bank/bank" + std::to_string(desc_.output.bank) + "_final.hex",
            golden, 16);
    }

    if (fixed_map) {
        // 固定槽位图：窗口 = 通道（addr[31:28]）。全 SMC×全 K 块的 A 切片 → ch0（memory_init1），
        // B 切片 → ch1（memory_init2）；out0@0x7000_0000 不初始化（store 写出、dumps 比对）。
        // 未用窗口写 1 行全零占位（TB 找不到文件只打非致命 [ERR]，但显式占位更干净）。
        std::map<uint32_t, std::map<uint64_t, std::array<uint8_t, 16>>> win;
        build_hbm_slot_images(win);
        // D6 零区显式覆盖：bank7/bank6 清零 stage 的 LDB 源区（ch0 A 窗内 64KB——
        // slice8 交错 phys=gr_base+smc×4096，每 bank 足迹 8×4KB=32KB，两 bank 共 64KB）。
        // init 文件只写到图像 max_line，零区必须落进覆盖范围且内容确定为 0——
        // FPGA HBM 上电内容不定，未覆盖地址读回随机值会让清零失效。
        {
            const uint64_t zline0 = (bank_clear_zero_base() & 0x0FFFFFFFull) >> 4;
            for (uint64_t ln = zline0; ln < zline0 + 4096u; ++ln) win[0][ln] = {};
        }
        static const char kHex[] = "0123456789abcdef";
        constexpr uint32_t kNumWin = 8u;
        for (uint32_t w = 0; w < kNumWin; ++w) {
            const std::string path =
                cfg_.hbm_init_dir + "/memory_init" + std::to_string(w + 1) + ".hex";
            std::ofstream ofs(path);
            if (!ofs) continue;
            const auto it = win.find(w);
            if (it == win.end() || it->second.empty()) {
                ofs << "00000000000000000000000000000000\n";
                continue;
            }
            const uint64_t max_line = it->second.rbegin()->first;
            for (uint64_t ln = 0; ln <= max_line; ++ln) {
                const auto lit = it->second.find(ln);
                if (lit == it->second.end()) {
                    ofs << "00000000000000000000000000000000\n";
                    continue;
                }
                // 与 write_hex_file 同格式：byte[15]..byte[0]，高位在前。
                for (int b = 15; b >= 0; --b) {
                    const uint8_t v = lit->second[static_cast<size_t>(b)];
                    ofs << kHex[v >> 4] << kHex[v & 0xF];
                }
                ofs << "\n";
            }
        }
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
            mf << "  \"layout\": \"" << (fixed_map ? "fixed_slot" : "tensor_major") << "\",\n";
            mf << "  \"slot_map\": \"" << (fixed_map ? "fixed" : "channel") << "\",\n";
            mf << "  \"gr_intlv_addr\": " << desc_.gr_intlv_addr << ",\n";
            mf << "  \"store_intlv\": "
               << (desc_.store_gr_intlv_addr ? desc_.store_gr_intlv_addr : desc_.gr_intlv_addr)
               << ",\n";
            // store 版式：fixed 槽位图 = 各 SMC 写同一槽窗内自己的切片；否则 = 逐 round 32B
            // （第 k round 落 store_byte_base + k*store_round_stride，SMC s 的 32B 在块内
            //   偏移 s*store_round_bytes；store intlv=0x20 时即拼成连续 256B 块）。
            // 注意：这里**不要**写 out_dtype —— verify_ddr_v3.py 用 meta 里的
            // out_dtype=="f16" 控制 relaxed 容差，误写会让本算子走严格比对而假 FAIL。
            mf << "  \"store_layout\": \"" << (fixed_map ? "fixed_slice" : "smc_round_32b")
               << "\",\n";
            mf << "  \"store_round_bytes\": 32,\n";
            mf << "  \"store_round_stride\": 256,\n";
            mf << "  \"n_total\": " << n_total() << ",\n";
            mf << "  \"n_tile_idx\": " << n_tile_idx() << ",\n";
            mf << "  \"col_base\": " << col_base() << ",\n";
            mf << "  \"store_byte_base\": " << store_gr_base() << ",\n";
            // 多 tile：逐 tile 的列窗起点/落点/bank7 槽位（verify_ddr_v3.py 按此循环比对）。
            // 顶上 4 个字段保持 tile0 口径，单 tile（count=1）时无 tiles 数组、行为不变。
            mf << "  \"n_tile_count\": " << tiles << ",\n";
            if (tiles > 1u) {
                // 逐 tile 落点：channel = store_gr_base()+t×per_tile；
                // fixed = 0x7000_0000 + t×(num_smc×out_words×16)（store_gr_base()
                // 此处 fixed_tile_store_off_ 已恢复 0，显式加窗内偏移）。
                const uint64_t tile_store_step =
                    fixed_map ? static_cast<uint64_t>(desc_.num_smc) * out_words() * 16u
                              : per_tile;
                mf << "  \"tiles\": [\n";
                for (uint32_t t = 0u; t < tiles; ++t) {
                    mf << "    {\"tile_idx\": " << (n_tile_idx() + t)
                       << ", \"col_base\": " << (col_base() + t * tile_cols())
                       << ", \"store_byte_base\": "
                       << (store_gr_base() + static_cast<uint64_t>(t) * tile_store_step)
                       << ", \"out_addr\": " << ((t % acc_slots) * out_words()) << "}"
                       << ((t + 1u < tiles) ? "," : "") << "\n";
                }
                mf << "  ],\n";
            }
            mf << "  \"out_bank\": " << static_cast<int>(desc_.output.bank) << ",\n";
            mf << "  \"out_words\": " << desc_.output.word_count << ",\n";
            mf << "  \"word_bytes\": 16,\n";
            mf << "  \"inputs\": [\n";
            {
                size_t i = 0;
                const size_t ni = desc_.inputs.size();
                for (auto& [name, port] : desc_.inputs) {
                    mf << "    {\"name\": \"" << name << "\", \"words\": " << port.word_count
                       << ", \"word_offset\": " << port.word_offset
                       << ", \"byte_base\": " << tensor_region_base(name)
                       << ", \"block_bytes\": " << static_cast<uint64_t>(port.word_count) * 16u
                       << "}" << (++i < ni ? "," : "") << "\n";
                }
            }
            mf << "  ]\n";
            mf << "}\n";
        }
    }

    std::cout << "[MatmulF16LsuOp] Multistage case assembled: " << case_root
              << " (stages=" << total_stages << " = " << num_load_stages << "×load_batch + "
              << num_compute_stages << "×compute + store; M=" << m_rows()
              << ", K_total=" << k_total() << ", num_k_blocks=" << nkb << ", k_batch=" << batch
              << ", N_total=" << n_total() << ", n_tile=" << n_tile_idx() << "(col_base=" << col_base()
              << ")"
              << (tiles > 1u ? (", n_tile_count=" + std::to_string(tiles) +
                                "(per_tile=" + std::to_string(per_tile) + "B)") : "")
              << (fixed_map ? ", slot_map=fixed(a@0x0 b@0x1000_0000 out@0x7000_0000)" : "")
              << ", " << static_cast<int>(desc_.num_smc) << " SMCs)" << std::endl;
    return true;
}

}  // namespace lsu
}  // namespace aiacc

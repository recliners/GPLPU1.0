#include "rotate_half_lsu_op.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

#include "../../app/fp16_utils.h"
#include "../../iq/iq_id_defs.h"

namespace aiacc {
namespace lsu {

namespace {

void write_u16_le(std::vector<uint8_t>& out, size_t off, uint16_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

uint16_t read_u16_le(const std::vector<uint8_t>& data, size_t off) {
    return static_cast<uint16_t>(data[off]) |
           static_cast<uint16_t>(static_cast<uint16_t>(data[off + 1]) << 8);
}

} // namespace

LsuComputeDesc RotateHalfLsuOp::default_compute_desc(uint16_t words) {
    if (const char* e = std::getenv("RH_WC")) {
        int v = std::atoi(e);
        // 必须是 16 的整数倍（row 粒度）且 <= 256
        if (v >= 16 && v <= 256 && (v % ROW_WORDS) == 0) {
            words = static_cast<uint16_t>(v);
        }
    }
    LsuComputeDesc d;
    d.inputs["input"] = {0, 0, words};   // X（自然布局；load 时半区交换）
    d.inputs["mask"]  = {1, 0, words};   // 展开掩码表（0x8000/0x0000）
    d.output          = {2, 0, words};
    d.num_smc = 8;
    d.smc_id_en = 7;
    // RTL 语义：物理地址 = gr_base + smc_id*gr_intlv（每 SMC 一片 intlv 宽窗口）。
    // 默认 0x1000_0000：每 SMC 私有 256MB 窗口（TB/紧凑布局必备，窗口截断后每 SMC 自洽）。
    // 槽位约定模式（RH_ADDR_SLOTS=1）：槽内 8 SMC 均分 → intlv = 256MB/8 = 32MB，
    // 否则各 SMC 窗口会跨槽互撞（smc7 的 in0 会落在 out0 槽里）。
    d.gr_intlv_addr = addr_slots_mode() ? SLOT_SMC_STRIDE : 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> RotateHalfLsuOp::generate_compute_iq_files() const {
    op::RotateHalfOpParams params;
    params.para_total_words = desc_.output.word_count;

    auto it_input = desc_.inputs.find("input");
    auto it_mask = desc_.inputs.find("mask");
    if (it_input != desc_.inputs.end()) {
        params.para_input_bank = it_input->second.bank;
        params.para_input_addr = static_cast<uint8_t>(it_input->second.word_offset);
    }
    if (it_mask != desc_.inputs.end()) {
        params.para_mask_bank = it_mask->second.bank;
        params.para_mask_addr = static_cast<uint8_t>(it_mask->second.word_offset);
    }
    params.para_output_bank = desc_.output.bank;
    params.para_output_addr = static_cast<uint8_t>(desc_.output.word_offset);
    params.para_smc_id_en = desc_.smc_id_en;

    op::RotateHalfOp op;
    auto insts = op.compile(params);
    // op 层只发 compute 段 IQ（UR_R0/R1、VIN/VOUT、rtovr、LOGIC、UR_W0），直接用。
    return insts.get_iq_files();
}

// input 端口：半区交换 load（每 row 两条 8-word LDB/LDBAXI）；
// mask  端口：标准 bulk load（同基类 generate_load_iq_files 的单端口逻辑）。
std::vector<op::IqInstructionFile> RotateHalfLsuOp::generate_load_iq_files() const {
    std::vector<op::IqInstructionFile> all;

    const auto& in_port = desc_.inputs.at("input");
    const uint64_t in_gr = input_gr_base("input");
    const uint16_t rows = static_cast<uint16_t>(in_port.word_count / ROW_WORDS);

    for (uint16_t r = 0; r < rows; ++r) {
        // A：DDR row r 高半 [+8w] -> UR row r 低半（将来与 0x8000 掩码异或 = -X2）
        {
            auto p = build_load_params(in_port.bank,
                                       static_cast<uint16_t>(r * ROW_WORDS),
                                       HALF_WORDS,
                                       in_gr + static_cast<uint64_t>(r * ROW_WORDS + HALF_WORDS) * 16u);
            auto fs = op::emit_load_iq_files(p);
            for (auto& f : fs) all.push_back(std::move(f));
        }
        // B：DDR row r 低半 -> UR row r 高半（与 0x0000 掩码异或 = X1 原样）
        {
            auto p = build_load_params(in_port.bank,
                                       static_cast<uint16_t>(r * ROW_WORDS + HALF_WORDS),
                                       HALF_WORDS,
                                       in_gr + static_cast<uint64_t>(r * ROW_WORDS) * 16u);
            auto fs = op::emit_load_iq_files(p);
            for (auto& f : fs) all.push_back(std::move(f));
        }
    }

    // mask：bulk load。注意 LDB 的 ur_wr_line_cnt 是 8bit 精确行数（RTL: line_cnt=0
    // 时 line_sum=0，RECV_DATA 永远跳不到 DONE，IQ 挂死），256 行必须拆段。
    // 这里按 <=128 行一段，每段一条 LDB；LDBAXI 仍按 burst 分段，数据顺序一致即可。
    const auto& mask_port = desc_.inputs.at("mask");
    const uint64_t mask_gr = input_gr_base("mask");
    auto p = build_load_params(mask_port.bank, mask_port.word_offset,
                               mask_port.word_count, mask_gr);
    constexpr uint16_t kMaskChunk = 128;
    for (uint16_t off = 0; off < mask_port.word_count; off += kMaskChunk) {
        const uint16_t lines =
            std::min<uint16_t>(kMaskChunk, mask_port.word_count - off);
        auto pc = build_load_params(mask_port.bank,
                                    static_cast<uint16_t>(mask_port.word_offset + off),
                                    lines,
                                    mask_gr + static_cast<uint64_t>(off) * 16u);
        auto lf = op::emit_load_iq_files(pc);
        for (auto& f : lf) {
            if (f.para_iq_id == iq::IQ_ID_LDB) all.push_back(std::move(f));
        }
    }
    for (auto& seg : bulk_burst_segments(mask_port.word_count)) {
        auto ps = p;
        ps.para_brst = static_cast<uint8_t>((seg.beats - 1) & 0x0F);
        ps.para_ldbaxi_loops = static_cast<uint16_t>(seg.num - 1);
        ps.para_ldbaxi_inc = 0x0100;
        ps.para_gr_base_addr = mask_gr + seg.byte_off;
        auto sf = op::emit_load_iq_files(ps);
        for (auto& f : sf) {
            if (f.para_iq_id == iq::IQ_ID_LDBAXI) all.push_back(std::move(f));
        }
    }

    return all;
}

// store：结构同基类 bulk store，但 STB 拆 <=128 行一段（8bit line_cnt，0 挂死）。
std::vector<op::IqInstructionFile> RotateHalfLsuOp::generate_store_iq_files() const {
    std::vector<op::IqInstructionFile> all;
    const uint64_t gr_base = store_gr_base();
    const uint16_t words = desc_.output.word_count;

    constexpr uint16_t kStbChunk = 128;
    for (uint16_t off = 0; off < words; off += kStbChunk) {
        const uint16_t lines = std::min<uint16_t>(kStbChunk, words - off);
        auto pc = build_store_params(desc_.output.bank,
                                     static_cast<uint16_t>(desc_.output.word_offset + off),
                                     lines,
                                     gr_base + static_cast<uint64_t>(off) * 16u);
        auto sf = op::emit_store_iq_files(pc);
        for (auto& f : sf) {
            if (f.para_iq_id == iq::IQ_ID_STB) all.push_back(std::move(f));
        }
    }

    auto p = build_store_params(desc_.output.bank, desc_.output.word_offset,
                                words, gr_base);
    // STBAXI 死锁修复（2026-10-25，周炜智板上实证 vC 方案）：
    //   根因 = bit134「单指令双段」模式：bulk_burst_segments 对 256 word 产出
    //   1 条 loops=15（16 迭代 × 16 beat × 16B = 4KB）的指令，loops 字段 bit3
    //   （= 指令 bit134）置位 → store 引擎 round 0 完成后内部状态残留，round 1
    //   同类指令即 wedge（INT=0x00050500，仅 SMI soft reset 可清）；全交付其余
    //   算子的 store 均为 loops<=7 的单段指令（bit134=0），无一死锁。
    //   修复 = 按 128 word（2KB）拆段，每段 1 条指令：brst 保持 15 不动
    //   （16 beat × 16B = 256B/迭代，inc=0x0100=256B 迭代步进），
    //   loops = seg_words/16-1 = 7（8 迭代 × 256B = 2KB，bit134=0），
    //   gr_base 逐段 +0x800。字节级与 vC 完全对齐：byte2 0x78→0x38 +
    //   追加 gr_base+0x800 同构指令。iq24（STB 侧 UR 段描述）一个字节都不动
    //   ——store 拆分必须与 compute 的 UR 产出分段保持配对（变体 fix4k 动
    //   STB 首轮即挂；变体 vD 只清 bit134 不拆条 = 半量落盘）。
    constexpr uint16_t kStbAxiSegWords = 128;   // 2KB/条：loops<=7（bit134=0）
    for (uint16_t off = 0; off < words; off += kStbAxiSegWords) {
        const uint16_t seg_words =
            std::min(kStbAxiSegWords, static_cast<uint16_t>(words - off));
        // seg_words 恒为 16 的倍数（words 约束）→ loops = seg_words/16-1 <= 7
        auto ps = p;
        ps.para_brst = 0xF;                     // 16 beat 不动（vC 未改 brst 位）
        ps.para_stbaxi_loops = static_cast<uint16_t>(seg_words / 16u - 1u);
        ps.para_stbaxi_inc = 0x0100;
        ps.para_gr_base_addr = gr_base + static_cast<uint64_t>(off) * 16u;
        auto sf = op::emit_store_iq_files(ps);
        for (auto& f : sf) {
            if (f.para_iq_id == iq::IQ_ID_STBAXI) all.push_back(std::move(f));
        }
    }
    return all;
}

// golden：out_word[s] = X_word[s^8] ^ mask(s)，逐 fp16 lane。
// s%16<8  -> X[s+8] ^ 0x8000 = -X2；s%16>=8 -> X[s-8] ^ 0 = X1。
void RotateHalfLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {

    auto it_inp = input_datas.find("input");
    if (it_inp == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& inp = it_inp->second;

    const uint32_t words = desc_.output.word_count;
    golden_out.assign(static_cast<size_t>(words) * 16u, 0);

    for (uint32_t s = 0; s < words; ++s) {
        const uint32_t src = s ^ HALF_WORDS;   // 半区交换 = word 地址 bit3 翻转
        const uint16_t sign = mask_negates(static_cast<uint16_t>(s)) ? 0x8000u : 0x0000u;
        for (uint32_t lane = 0; lane < 8u; ++lane) {
            const size_t src_off = static_cast<size_t>(src) * 16u + lane * 2u;
            const size_t dst_off = static_cast<size_t>(s) * 16u + lane * 2u;
            if (src_off + 1 >= inp.size()) break;
            write_u16_le(golden_out, dst_off,
                         static_cast<uint16_t>(read_u16_le(inp, src_off) ^ sign));
        }
    }
}

// HBM 预置：input 段随机 fp16 [-2,2]（自然布局）；mask 段常量表。
void RotateHalfLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                        std::vector<uint8_t>& hbm_bytes) const {
    std::mt19937 rng(seed + smc_id * 1000);

    uint64_t total = 0;
    for (auto& [name, port] : desc_.inputs) {
        total = std::max(total, input_gr_base(name) +
                                static_cast<uint64_t>(port.word_count) * 16u);
    }
    hbm_bytes.assign(total, 0);

    // input：随机 fp16
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint64_t in_base = input_gr_base("input");
    const uint32_t in_words = desc_.inputs.at("input").word_count;
    for (uint32_t i = 0; i < in_words * 8u; ++i) {
        write_u16_le(hbm_bytes, static_cast<size_t>(in_base) + static_cast<size_t>(i) * 2u,
                     app::float32_to_float16(dist(rng)));
    }

    // mask：低半 0x8000 / 高半 0x0000，每 row 重复
    const uint64_t mask_base = input_gr_base("mask");
    const uint32_t mask_words = desc_.inputs.at("mask").word_count;
    for (uint32_t s = 0; s < mask_words; ++s) {
        const uint16_t m = mask_negates(static_cast<uint16_t>(s)) ? 0x8000u : 0x0000u;
        for (uint32_t lane = 0; lane < 8u; ++lane) {
            write_u16_le(hbm_bytes,
                         static_cast<size_t>(mask_base) + static_cast<size_t>(s) * 16u + lane * 2u,
                         m);
        }
    }
}

// ============================================================================
// 多 tile 组装（Prefill 512 tile / Decode 2 tile）
// ============================================================================
namespace {

void mkdir_p(const std::string& path) {
    (void)system((std::string("mkdir -p \"") + path + "\"").c_str());
}

// 与基类 static 版同格式：每行 16B，byte[15]..byte[0] 高位在前。
void write_hex_lines(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream ofs(path);
    if (!ofs) return;
    const uint32_t lines = static_cast<uint32_t>(data.size()) / 16u;
    for (uint32_t l = 0; l < lines; ++l) {
        for (int b = 15; b >= 0; --b) {
            ofs << std::hex << std::setfill('0') << std::setw(2)
                << static_cast<unsigned>(data[l * 16u + b]);
        }
        ofs << "\n";
    }
}

void write_zero_lines(const std::string& path, uint32_t lines) {
    std::ofstream ofs(path);
    if (!ofs) return;
    const std::string z(32, '0');
    for (uint32_t i = 0; i < lines; ++i) ofs << z << "\n";
}

std::string rh_iq_filename(const std::string& raw_name) {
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

// 与基类 static 版同逻辑：按队列名合并，写 iq_<name>.hex（每条指令一行）。
void write_iq_dir(const std::string& dir,
                  const std::vector<op::IqInstructionFile>& files) {
    struct Entry { std::vector<uint8_t> data; uint32_t width{0}; };
    std::map<std::string, Entry> fm;
    for (auto& f : files) {
        auto& e = fm[rh_iq_filename(f.para_iq_name)];
        e.data.insert(e.data.end(), f.para_data.begin(), f.para_data.end());
        if (e.width == 0) e.width = f.para_width_bits;
    }
    for (auto& [name, e] : fm) {
        std::ofstream ofs(dir + "/iq_" + name + ".hex");
        if (!ofs) continue;
        uint32_t ib = (e.width + 7) / 8;
        if (ib == 0) ib = static_cast<uint32_t>(e.data.size());
        for (uint32_t n = 0; n < e.data.size() / ib; ++n) {
            for (uint32_t b = 0; b < ib; ++b) {
                ofs << std::hex << std::setfill('0') << std::setw(2)
                    << static_cast<unsigned>(e.data[n * ib + b]);
            }
            ofs << "\n";
        }
    }
}

} // namespace

bool RotateHalfLsuOp::assemble_full_case_multitile_rh(uint32_t M, uint32_t base_tile) const {
    if (M == 0) return false;
    const bool slots = addr_slots_mode();
    const uint16_t words = desc_.output.word_count;         // 每 tile 字数（= mask 字数）
    const uint64_t words_b = static_cast<uint64_t>(words) * 16u;
    // GR 基址两种布局：
    //   默认（TB 紧凑）：mask 区接在 input 末尾（M*words_b）；output 原地写回 input 区
    //     （TB 的 HBM 模型只有 65536 行（1MB），窗口 footprint = (M+1)*words 行；
    //     配合 MAX_MULTI_STAGES=512，每批 M<=170）。
    //   槽位约定（RH_ADDR_SLOTS=1，FPGA 专用）：in0=X（槽内偏移 j*words_b）、
    //     in1=mask 常量表（固定槽）、out0=Y（独立槽，不再有原地写回）。
    //     槽内各 SMC 切片由 gr_intlv_addr=SLOT_SMC_STRIDE 在指令里携带，
    //     需配合 runner --hbm-stride 同值（runner 已可自动读 meta）。
    const uint64_t mask_base = slots ? SLOT_IN1_BASE : static_cast<uint64_t>(M) * words_b;
    const uint64_t out_base  = slots ? SLOT_OUT0_BASE : 0;   // 默认模式 0 = 原地写回
    const std::string case_root = cfg_.case_root;
    const std::string smi_root  = case_root + "/smi_iq_inst";

    // 真实 llama2 数据模式：从 RH_X1_BIN/RH_X2_BIN 读 RoPE 追踪流（布局/划分
    // 见头文件注释）。golden 照旧由输入经掩码逻辑推出（与随机模式同路径）。
    const bool real_mode = real_data_mode();
    std::ifstream x1f, x2f;
    uint64_t real_tokens = 0;
    const uint32_t tok_base = real_tok_base();
    const uint32_t tok_per_smc = real_tok_per_smc();
    if (real_mode) {
        if (words != WORDS_PER_TILE) {
            std::cerr << "ERROR: 真实数据模式要求完整 tile（words=256），当前 words="
                      << words << "\n";
            return false;
        }
        if (M == 0 || M > 2u * tok_per_smc) {
            std::cerr << "ERROR: 真实数据模式下 tiles(=" << M
                      << ") 必须在 [1, 2*RH_TOK_PER_SMC=" << tok_per_smc
                      << "] 内（每 token = 2 个本算子 tile）\n";
            return false;
        }
        x1f.open(std::getenv("RH_X1_BIN"), std::ios::binary);
        x2f.open(std::getenv("RH_X2_BIN"), std::ios::binary);
        if (!x1f || !x2f) {
            std::cerr << "ERROR: 无法打开 RH_X1_BIN/RH_X2_BIN\n";
            return false;
        }
        x1f.seekg(0, std::ios::end);
        const uint64_t b1 = static_cast<uint64_t>(x1f.tellg());
        x2f.seekg(0, std::ios::end);
        const uint64_t b2 = static_cast<uint64_t>(x2f.tellg());
        if (b1 != b2 || (b1 % 4096u) != 0 || b1 == 0) {
            std::cerr << "ERROR: X1/X2 bin 尺寸不一致或非 4096B/token 的整数倍："
                      << b1 << " vs " << b2 << "\n";
            return false;
        }
        real_tokens = b1 / 4096u;
        std::cout << "[gen] 真实数据模式：tokens=" << real_tokens
                  << " tok_base=" << tok_base << " tok_per_smc=" << tok_per_smc
                  << "（smc k ← token [" << tok_base << "+k*" << tok_per_smc
                  << ", +" << tok_per_smc << ")）\n";
    }

    // 同一组 compute IQ，UR（bank0/1/2）每 tile 复用
    input_gr_override_.clear();
    store_gr_override_valid_ = false;
    auto compute_iqs = generate_compute_iq_files();

    for (uint32_t j = 0; j < M; ++j) {
        input_gr_override_.clear();
        input_gr_override_["input"] = static_cast<uint64_t>(j) * words_b;
        input_gr_override_["mask"]  = mask_base;
        store_gr_override_valid_ = true;
        store_gr_override_ = out_base + static_cast<uint64_t>(j) * words_b;  // 原地写回

        auto load_iqs  = generate_load_iq_files();
        auto store_iqs = generate_store_iq_files();

        const std::string s_l = smi_root + "/stage_" + std::to_string(3 * j + 0);
        const std::string s_c = smi_root + "/stage_" + std::to_string(3 * j + 1);
        const std::string s_s = smi_root + "/stage_" + std::to_string(3 * j + 2);
        mkdir_p(s_l); mkdir_p(s_c); mkdir_p(s_s);
        write_iq_dir(s_l, load_iqs);
        write_iq_dir(s_c, compute_iqs);
        write_iq_dir(s_s, store_iqs);
    }
    input_gr_override_.clear();
    store_gr_override_valid_ = false;

    // ---- 每 SMC：HBM + golden ----
    // 默认模式：memory_initN.hex = [input M tile（兼 output）| mask 1 tile]（窗口图，自 0 起）。
    // 槽位模式：memory_initN.hex 仅含本 SMC 的 X 切片（M tile），mask 是常量表且
    //   GR 基址在 0x1000_0000 槽，文件图装不下 → 单独发 hbm_init/mask.hex（全 SMC 同图），
    //   runner 依据 meta.hbm_extra_regions 把它 DMA 到 in1_base + smc*stride。
    const uint32_t mask_words = desc_.inputs.at("mask").word_count;
    const size_t hbm_size = slots ? static_cast<size_t>(M) * words_b
                                  : static_cast<size_t>(mask_base) + words_b;
    for (uint8_t smc = 0; smc < desc_.num_smc; ++smc) {
        const std::string smc_dir = case_root + "/smc_" + std::to_string(smc);
        mkdir_p(smc_dir + "/ur_data");
        mkdir_p(smc_dir + "/output_bank");
        for (int b = 0; b < 8; ++b)
            write_zero_lines(smc_dir + "/ur_data/bank" + std::to_string(b) + ".hex", 256);

        // HBM 字节流 + 各 tile 输入切片留存（算 golden 用）
        std::vector<uint8_t> hbm(hbm_size, 0);
        std::vector<uint8_t> all_golden;
        all_golden.reserve(static_cast<size_t>(M) * words_b);

        for (uint32_t j = 0; j < M; ++j) {
            // tile j 输入：随机 fp16（按全局 tile 下标播种，跨批窗口可复现同一数据），
            // 或真实 RoPE 追踪流（RH_X1_BIN/RH_X2_BIN）
            std::vector<uint8_t> tile_in(words_b, 0);
            if (real_mode) {
                // tile j = token(tok_base + smc*tok_per_smc + j/2) 的第 (j%2) 组 16 行；
                // 行 r：低 8 word ← X1[tok] 行 (r0+r)，高 8 word ← X2[tok] 行 (r0+r)。
                const uint64_t tok = static_cast<uint64_t>(tok_base) +
                                     static_cast<uint64_t>(smc) * tok_per_smc + j / 2;
                if (tok < real_tokens) {   // 超流长补 0（与 rotary 流程同策略）
                    const uint64_t r0 = static_cast<uint64_t>(j % 2u) * 16u;
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const auto off = static_cast<std::streamoff>(
                            tok * 4096u + (r0 + r) * 128u);
                        x1f.seekg(off);
                        x1f.read(reinterpret_cast<char*>(
                                     tile_in.data() + static_cast<size_t>(r) * 256u),
                                 128);
                        x2f.seekg(off);
                        x2f.read(reinterpret_cast<char*>(
                                     tile_in.data() + static_cast<size_t>(r) * 256u + 128u),
                                 128);
                    }
                }
            } else {
                const uint32_t gtile = base_tile + j;
                std::mt19937 rng(cfg_.seed_base + smc * 1000 + gtile * 7919);
                std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
                for (uint32_t i = 0; i < words * 8u; ++i) {
                    write_u16_le(tile_in, static_cast<size_t>(i) * 2u,
                                 app::float32_to_float16(dist(rng)));
                }
            }
            std::copy(tile_in.begin(), tile_in.end(),
                      hbm.begin() + static_cast<size_t>(j) * words_b);

            // tile j golden
            std::map<std::string, std::vector<uint8_t>> inp;
            inp["input"] = std::move(tile_in);
            std::vector<uint8_t> g;
            generate_golden_for_smc(smc, inp, g);
            all_golden.insert(all_golden.end(), g.begin(), g.end());
        }

        // mask 表（常量）：默认模式接在 input 尾并入窗口图；槽位模式不属任何
        // 单 SMC 窗口（GR 基址 0x1000_0000），单独发 hbm_init/mask.hex（只写一次）。
        if (slots) {
            if (smc == 0) {
                const std::string mdir = cfg_.hbm_init_dir;
                mkdir_p(mdir);
                std::vector<uint8_t> mbytes(static_cast<size_t>(mask_words) * 16u, 0);
                for (uint32_t s = 0; s < mask_words; ++s) {
                    const uint16_t m = mask_negates(static_cast<uint16_t>(s)) ? 0x8000u : 0x0000u;
                    for (uint32_t lane = 0; lane < 8u; ++lane) {
                        write_u16_le(mbytes, static_cast<size_t>(s) * 16u + lane * 2u, m);
                    }
                }
                write_hex_lines(mdir + "/mask.hex", mbytes);
            }
        } else {
            for (uint32_t s = 0; s < mask_words; ++s) {
                const uint16_t m = mask_negates(static_cast<uint16_t>(s)) ? 0x8000u : 0x0000u;
                for (uint32_t lane = 0; lane < 8u; ++lane) {
                    write_u16_le(hbm, static_cast<size_t>(mask_base) +
                                      static_cast<size_t>(s) * 16u + lane * 2u, m);
                }
            }
        }

        write_hex_lines(cfg_.hbm_init_dir + "/memory_init" +
                        std::to_string(smc + 1) + ".hex", hbm);

        // UR compare 用：最后一拍的 UR bank2 = 最后一个 tile 的输出
        const size_t last_off = static_cast<size_t>(M - 1) * words_b;
        std::vector<uint8_t> last_g(all_golden.begin() + last_off,
                                    all_golden.begin() + last_off + words_b);
        write_hex_lines(smc_dir + "/output_bank/bank" +
                        std::to_string(desc_.output.bank) + "_final.hex", last_g);
        // DDR verify 用：全部 tile 的 golden
        write_hex_lines(smc_dir + "/output_bank/golden_ddr.hex", all_golden);
    }

    // ---- meta_v3.json（多 tile 扩展字段，verify_ddr_v3 / FPGA runner 识别）----
    {
        std::ofstream mf(case_root + "/meta_v3.json");
        mf << "{\n";
        mf << "  \"op\": \"" << get_name() << "\",\n";
        mf << "  \"num_smc\": " << static_cast<int>(desc_.num_smc) << ",\n";
        mf << "  \"out_bank\": " << static_cast<int>(desc_.output.bank) << ",\n";
        mf << "  \"out_words\": " << words << ",\n";
        mf << "  \"store_byte_base\": " << out_base << ",\n";
        mf << "  \"word_bytes\": 16,\n";
        mf << "  \"inputs\": [\n";
        mf << "    {\"name\": \"input\", \"byte_base\": 0, \"words\": "
           << (M * static_cast<uint32_t>(words)) << ", \"word_offset\": 0},\n";
        mf << "    {\"name\": \"mask\", \"byte_base\": " << mask_base
           << ", \"words\": " << words << ", \"word_offset\": 0}\n";
        mf << "  ],\n";
        mf << "  \"multitile\": {\"tiles\": " << M << ", \"tile_words\": " << words
           << ", \"base_tile\": "
           << (real_mode ? static_cast<uint64_t>(tok_base) * 2u
                         : static_cast<uint64_t>(base_tile))
           << "}";
        if (real_mode) {
            // 真实数据溯源：X = 逐行 [X1 | X2]（token 主序 4096B/token）；
            // tile j of smc k ← token(tok_base + k*tok_per_smc + j/2) 的行组 (j%2)。
            mf << ",\n";
            mf << "  \"real_data\": {\n";
            mf << "    \"mode\": true,\n";
            mf << "    \"x1_bin\": \"" << std::getenv("RH_X1_BIN") << "\",\n";
            mf << "    \"x2_bin\": \"" << std::getenv("RH_X2_BIN") << "\",\n";
            mf << "    \"total_tokens\": " << real_tokens << ",\n";
            mf << "    \"tok_base\": " << tok_base << ",\n";
            mf << "    \"tok_per_smc\": " << tok_per_smc << ",\n";
            mf << "    \"note\": \"X row = [X1 row | X2 row] (128 dims); tok = "
               << "tok_base + smc*tok_per_smc + j/2, rows (j%2)*16..+16; "
               << "rotate_half(X) halves == real [-X2, X1] streams "
               << "(offline bit-exact, 1147/1147 tokens).\"\n";
            mf << "  }";
        }
        if (slots) {
            // 槽位约定声明（团队规范 v2）：inN=N*0x1000_0000 / outN=0x7000_0000+N*0x1000_0000。
            // RTL: 物理地址 = gr_base + smc_id*gr_intlv；smc_slice_stride = gr_intlv 值，
            // runner 的 --hbm-stride 必须与之相同（已支持 auto：见 addr_slots）。
            mf << ",\n";
            mf << "  \"addr_slots\": {\n";
            mf << "    \"mode\": true,\n";
            mf << "    \"in0_base\": " << SLOT_IN0_BASE << ",\n";
            mf << "    \"in1_base\": " << SLOT_IN1_BASE << ",\n";
            mf << "    \"out0_base\": " << SLOT_OUT0_BASE << ",\n";
            mf << "    \"smc_slice_stride\": " << SLOT_SMC_STRIDE << ",\n";
            mf << "    \"note\": \"per-instruction phys = base + smc_id*intlv; "
               << "intlv = slice stride = slot/8. RTL TB (23-bit HBM model) "
               << "cannot hold this layout; FPGA only.\"\n";
            mf << "  },\n";
            // mask.hex：常量表，需在 in1_base + smc*stride 处出现（每个 SMC 一份）
            mf << "  \"hbm_extra_regions\": [\n";
            mf << "    {\"file\": \"mask.hex\", \"base\": " << SLOT_IN1_BASE
               << ", \"per_smc_stride\": true}\n";
            mf << "  ]\n";
        }
        mf << "\n}\n";
    }

    std::cout << "[RotateHalfLsuOp] Multitile case: " << case_root
              << "  M=" << M << " base_tile=" << base_tile
              << " stages=" << (3 * M);
    if (slots) {
        std::cout << "  ADDR_SLOTS: in0=0x0 in1=0x10000000 out0=0x70000000"
                  << " intlv=0x02000000  (FPGA 专用；TB 的 1MB/23bit HBM 模型无法验证该布局)\n";
    } else {
        std::cout << "  out_base=" << out_base << "B(in-place)\n";
    }
    return true;
}

} // namespace lsu
} // namespace aiacc

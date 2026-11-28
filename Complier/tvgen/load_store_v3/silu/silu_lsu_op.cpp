#include "silu_lsu_op.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

#include "../../app/fp16_utils.h"
#include "../../iq/iq_id_defs.h"
#include "../../op/exp/exp_decompose.h"
#include "../../op/exp/exp_iq_utils.h"
#include "../../op/silu/silu_op.h"

namespace aiacc {
namespace lsu {

using op::exp_iq::SchedEntry;

namespace {
// bank4 常数表占用 word0..14（word8..9 在 Exp 语义中为 Softmax 保留槽，
// SiLU 覆写为 2.0 / MAGIC；word14 = -1.0f，Phase0 x*(-1) 常数）。
// 与 sigmoid LSU 完全一致。
constexpr uint16_t kBank4ConstWords = 15;
// bank1 Remez 系数 c4..c0。
constexpr uint16_t kBank1CoeffWords = 5;

// fp16 dest_low：word = 4 个 fp32 槽，每槽低 16 bit 是 fp16 值，高 16 bit = 0。
inline uint32_t pack_fp16_destlow(uint16_t h) {
    return static_cast<uint32_t>(h);  // 自动 low-16, high-16 = 0
}

inline void append_destlow_word(std::vector<uint8_t>& bin, uint16_t h0, uint16_t h1,
                                uint16_t h2, uint16_t h3) {
    const uint32_t lanes[4] = {pack_fp16_destlow(h0), pack_fp16_destlow(h1),
                               pack_fp16_destlow(h2), pack_fp16_destlow(h3)};
    for (uint32_t v : lanes) {
        for (uint32_t b = 0; b < 4; ++b) bin.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFF));
    }
}

// Newton-Raphson 初值魔法常数（对齐 silu_op.cpp::kNewtonMagic）
constexpr uint32_t kSiluNewtonMagic = 0x7EF311C7u;
// 默认 Newton 迭代次数（与 silu_op.cpp kSiluDefaultNewtonIters 对齐）
constexpr uint32_t kSiluNewtonIters = 2u;

inline float silu_newton_recip_magic(float d) {
    uint32_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    bits = kSiluNewtonMagic - bits;
    float x0 = 0.f;
    std::memcpy(&x0, &bits, sizeof(x0));
    return x0;
}

inline float silu_newton_recip(float d, uint32_t iters) {
    float x = silu_newton_recip_magic(d);
    for (uint32_t i = 0; i < iters; ++i)
        x = x * (2.0f - d * x);
    return x;
}

// VIN/VOUT 直通（FPGA USE_RTOVR_SPARSE_MASK）：默认开；SILU_VIN_VOUT=0 关回。
// SiLU 逐元素无归约，三相（upcast/exp/post）全部可 vv 化，无需 host 预载。
bool silu_vv_from_env() {
    const char* e = std::getenv("SILU_VIN_VOUT");
    if (e && e[0] == '0' && e[1] == '\0') return false;
    return true;
}

// ---- dense（8×fp16/word）需求形状适配：SILU_DENSE=1 打开 ----
struct SiluDenseInfo {
    bool dense{false};
    uint16_t nd{0};          // dense words/SMC/pass（上限 100：exp bank0 scratch @200/201）
    uint32_t total_elems{0}; // 每 SMC 全张量元素数（默认 nd*8；11008 形状=1376）
    uint32_t pass{0};        // 第几遍（11008：2 遍 × 688 elems/SMC，nd=86）
    bool fixed_addr{false};  // SILU_FIXED_ADDR=1：需求固定地址映射（产 FPGA 描述符）
};
SiluDenseInfo silu_dense_info_from_env() {
    SiluDenseInfo info;
    const char* e = std::getenv("SILU_DENSE");
    info.dense = (e && e[0] == '1' && e[1] == '\0');
    if (!info.dense) return info;
    int nd = 8;
    if (const char* w = std::getenv("LSU_WC")) {
        const int v = std::atoi(w);
        if (v > 0 && v <= 100) nd = v;
    }
    info.nd = static_cast<uint16_t>(nd);
    info.total_elems = static_cast<uint32_t>(nd) * 8u;
    if (const char* t = std::getenv("SILU_TOTAL_ELEMS")) {
        const int v = std::atoi(t);
        if (v > 0) info.total_elems = static_cast<uint32_t>(v);
    }
    if (const char* p = std::getenv("SILU_PASS")) {
        const int v = std::atoi(p);
        if (v >= 0) info.pass = static_cast<uint32_t>(v);
    }
    const char* f = std::getenv("SILU_FIXED_ADDR");
    info.fixed_addr = (f && f[0] == '1' && f[1] == '\0');
    return info;
}

// dense 8×fp16/word（与 softmax streaming 同布局）：
// 128bit = [lane0: e0|e4, lane1: e1|e5, lane2: e2|e6, lane3: e3|e7]
inline void append_dense8_word(std::vector<uint8_t>& bin, const uint16_t h[8]) {
    const uint32_t lanes[4] = {
        static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[4]) << 16),
        static_cast<uint32_t>(h[1]) | (static_cast<uint32_t>(h[5]) << 16),
        static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[6]) << 16),
        static_cast<uint32_t>(h[3]) | (static_cast<uint32_t>(h[7]) << 16),
    };
    for (uint32_t v : lanes) {
        for (uint32_t b = 0; b < 4; ++b)
            bin.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFF));
    }
}
inline void read_dense8_word(const uint8_t* p, uint16_t h[8]) {
    auto rd32 = [&](uint32_t off) {
        uint32_t v = 0;
        for (uint32_t b = 0; b < 4; ++b)
            v |= static_cast<uint32_t>(p[off + b]) << (8 * b);
        return v;
    };
    for (uint32_t l = 0; l < 4; ++l) {
        const uint32_t v = rd32(l * 4u);
        h[l] = static_cast<uint16_t>(v & 0xFFFFu);
        h[l + 4] = static_cast<uint16_t>(v >> 16);
    }
}

// ---- dense 组装用的文件助手（结构复制自 assemble_full_case_multistage /
//      softmax 的 smx_* 私有拷贝，保持基类公共路径不动）----
void silu_mkdir_p(const std::string& path) {
    (void)system((std::string("mkdir -p \"") + path + "\"").c_str());
}

void silu_write_hex_file(const std::string& path, const std::vector<uint8_t>& data,
                         uint32_t line_width_bytes) {
    std::ofstream ofs(path);
    if (!ofs) return;
    const uint32_t lines = static_cast<uint32_t>(data.size()) / line_width_bytes;
    for (uint32_t l = 0; l < lines; ++l) {
        for (int b = static_cast<int>(line_width_bytes) - 1; b >= 0; --b) {
            ofs << std::hex << std::setfill('0') << std::setw(2)
                << static_cast<unsigned>(data[l * line_width_bytes + b]);
        }
        ofs << "\n";
    }
}

void silu_write_zero_bank(const std::string& path, uint32_t lines) {
    std::vector<uint8_t> zeros(lines * 16u, 0);
    silu_write_hex_file(path, zeros, 16);
}

// 与 lsu_op_base.cpp 里同名 static helper 保持一致（基类为文件私有，本目录复制一份）
std::string silu_iq_filename_from_name(uint32_t /*id*/, const std::string& raw_name) {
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

void silu_write_iq_files_to_dir(const std::string& dir,
                                const std::vector<op::IqInstructionFile>& files) {
    struct IqFileEntry {
        std::vector<uint8_t> data;
        uint32_t width_bits{0};
    };
    std::map<std::string, IqFileEntry> file_map;
    for (auto& f : files) {
        std::string fname = silu_iq_filename_from_name(f.para_iq_id, f.para_iq_name);
        auto& entry = file_map[fname];
        entry.data.insert(entry.data.end(), f.para_data.begin(), f.para_data.end());
        if (entry.width_bits == 0) entry.width_bits = f.para_width_bits;
    }
    for (auto& [fname, entry] : file_map) {
        std::string path = dir + "/iq_" + fname + ".hex";
        std::ofstream ofs(path);
        if (!ofs) continue;
        uint32_t inst_bytes = (entry.width_bits + 7) / 8;
        if (inst_bytes == 0) inst_bytes = static_cast<uint32_t>(entry.data.size());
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

LsuComputeDesc SiluLsuOp::default_compute_desc() {
    // dense（需求形状）分支：输入/输出常驻 bank7，8×fp16/word。
    const SiluDenseInfo dense = silu_dense_info_from_env();
    if (dense.dense) {
        LsuComputeDesc d;
        // std::map 按 key 字典序排 HBM 段：coeff -> input -> other -> store。
        d.inputs["coeff"]  = {1, 0, kBank1CoeffWords};    // bank1: Remez c4..c0
        d.inputs["input"]  = {7, 0, dense.nd};            // bank7: x dense（8/word）
        d.inputs["other"]  = {4, 0, kBank4ConstWords};    // bank4: 常数表（同 legacy）
        d.output = {7, 0, dense.nd};                      // bank7: y dense 原位覆写
        d.num_smc = 8;
        d.smc_id_en = 7;
        // 固定地址模式：intlv = 每 SMC 通道字节数（11008: 1376×2B=2752B），
        // SMC i 的 LDB/STB = base + i×intlv，恰好把连续张量切成 8 段。
        // 默认 sim 模式保持 0x10000000（TB 1MB SRAM alias 到 0，历史约定）。
        d.gr_intlv_addr = dense.fixed_addr
                              ? static_cast<uint64_t>(dense.total_elems) * 2ull
                              : 0x10000000ULL;
        d.bulk_mode = true;
        return d;
    }
    // 每 word ≈ (P0 30 + P1 115 + P2 125+15) = 285 拍；word count 上限受 IQ 深度/UR 容量约束
    // wc 默认 8 便于 smoke；可用 LSU_WC 覆盖（上限受 UR 单 bank 256 行限制）。
    uint16_t wc = 8;
    if (const char* e = std::getenv("LSU_WC")) {
        int v = std::atoi(e);
        if (v > 0 && v <= 128) wc = static_cast<uint16_t>(v);
    }
    LsuComputeDesc d;
    // std::map 按 key 字典序排 HBM 段：coeff -> input -> other -> store。
    d.inputs["coeff"]  = {1, 0, kBank1CoeffWords};   // bank1: Remez c4..c0
    d.inputs["input"]  = {2, 0, wc};                  // bank2: x (fp16 dest_low)
    d.inputs["other"]  = {4, 0, kBank4ConstWords};    // bank4: exp 常数表 + silu @8/@9 + @14=-1.0f
    d.output = {7, 0, wc};                            // bank7: y (fp16 dest_low，高16位已刷0)
    d.num_smc = 8;
    d.smc_id_en = 7;                                  // SMC0..7 同微码
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

// ---------------------------------------------------------------------------
// dense 模式（SILU_DENSE=1）：4 组 compute stage（upcast_dense/exp/post/downcast_hi）
// ---------------------------------------------------------------------------
std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>>
SiluLsuOp::generate_dense_compute_stages() const {
    const SiluDenseInfo info = silu_dense_info_from_env();
    const uint32_t nd = info.nd;
    const uint32_t fp32_words = nd * 2u;   // fp32 工作区词数（lo@0..nd-1, hi@nd..2nd-1）

    app::AppOperatorRequest req;
    req.para_operator = "Silu";
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1;
    req.para_dimensions.para_w = static_cast<int32_t>(nd) * 8;  // 逻辑 fp16 元素数

    app::AppTensorDesc input;
    input.para_name = "input_tensor";
    input.para_dtype = app::AppDataType::FLOAT16;
    input.para_shape = {1, 1, 1, static_cast<uint32_t>(nd) * 8u};
    req.para_inputs["input_tensor"] = input;

    app::AppTensorDesc num_smc;
    num_smc.para_data_i32 = {static_cast<int32_t>(desc_.num_smc)};
    req.para_parameters["num_smc"] = num_smc;
    app::AppTensorDesc smc_en;
    smc_en.para_data_i32 = {static_cast<int32_t>(desc_.smc_id_en)};
    req.para_parameters["smc_id_en"] = smc_en;

    const bool vv = silu_vv_from_env();
    if (vv) {
        app::AppTensorDesc vvflag;
        vvflag.para_data_i32 = {1};
        req.para_parameters["vin_vout"] = vvflag;
    }

    // Exp 只消费维度/参数（数值在 golden 侧），输入已是片上 fp32 -x
    app::AppOperatorRequest exp_req = req;
    exp_req.para_operator = "Exp";
    exp_req.para_inputs["input_tensor"].para_dtype = app::AppDataType::FLOAT32;

    auto up = op::SiluOp::compile_dense_upcast(req, nd, nd * 8u,
                                               desc_.smc_id_en, /*hi_base=*/nd);
    auto exp = op::ExpOp::compile_merged(exp_req);  // steps = nd*8/4 = 2*nd
    auto post = op::SiluOp::compile_postprocess(req, fp32_words, nd * 8u,
                                                desc_.smc_id_en, kSiluNewtonIters);
    auto dn = op::SiluOp::compile_dense_downcast_hi(req, nd, nd * 8u,
                                                    desc_.smc_id_en, /*src_base=*/nd);
    if (exp.para_total_steps != fp32_words) {
        std::cerr << "[SiluLsu][FATAL] dense: exp steps=" << exp.para_total_steps
                  << " != 2*nd=" << fp32_words << std::endl;
    }

    std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>> stages;
    stages.push_back({"upcast_dense", up.get_iq_files()});
    stages.push_back({"exp", exp.get_iq_files()});
    stages.push_back({"post", post.get_iq_files()});
    stages.push_back({"downcast_hi", dn.get_iq_files()});
    std::cout << "[SiluLsu] dense compute stages: nd=" << nd
              << " fp32_words=" << fp32_words
              << " (elems/SMC/pass=" << nd * 8u << ")"
              << (vv ? " [vin_vout]" : "") << std::endl;
    return stages;
}

// ---------------------------------------------------------------------------
// compute：拉三次 compile（P0/P1/P2），把三相 sched 按 cycle 平移合并，
// 每个 IQ 通道用统一 body + outer_loops 配置一次性 emit。body = p0.body + p1.body + p2.body，
// steps 与原 phase 保持一致（实际上是 wc-1 的 outer_loops），地址随 outer_inc 递增。
// （合并策略与 sig_lsu_op.cpp 逐行一致；P2 多出的最终乘只动 ur_r0/ur_r2/ur_w0/fpmul/
//   rtovr-3/4/35，全部走既有通道与既有 inc 规则。）
// ---------------------------------------------------------------------------
std::vector<op::IqInstructionFile> SiluLsuOp::generate_compute_iq_files() const {
    // dense：组装走 assemble_silu_dense_case（6 stage），这里仅把 4 组串起供参考，
    // 勿直接用于组 case（各 stage steps 不同：upcast/downcast=nd，exp/post=2nd）。
    if (silu_dense_info_from_env().dense) {
        std::vector<op::IqInstructionFile> all;
        for (auto& g : generate_dense_compute_stages())
            for (auto& f : g.second) all.push_back(std::move(f));
        return all;
    }
    // Phase1 Exp 输入：FP32 -x @bank2，元素个数 = wc * 4（fp32 每 word 4 lane）。
    // SiLU/Exp 内部 fp32 语义：每 word 4 elem，steps = ceil(elem/4)。
    // Phase0 把 fp16 x 转成 fp32，所以 W = wc*4（逻辑元素数）；steps = (W+3)/4 = wc。
    const uint32_t wc = desc_.output.word_count;

    app::AppOperatorRequest req;
    req.para_operator = "Silu";
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1;
    req.para_dimensions.para_w = wc * 4;  // 逻辑元素数（fp16）

    app::AppTensorDesc input;
    input.para_name = "input_tensor";
    input.para_dtype = app::AppDataType::FLOAT16;
    input.para_shape = {1, 1, 1, wc * 4};
    req.para_inputs["input_tensor"] = input;

    // 8 SMC 广播：smc_id_en=7（desc_）+ rtovr_read_extend_loops=7
    app::AppTensorDesc num_smc;
    num_smc.para_data_i32 = {static_cast<int32_t>(desc_.num_smc)};
    req.para_parameters["num_smc"] = num_smc;
    app::AppTensorDesc smc_en;
    smc_en.para_data_i32 = {static_cast<int32_t>(desc_.smc_id_en)};
    req.para_parameters["smc_id_en"] = smc_en;

    // VIN/VOUT 直通：置位后三相全走 vv（Phase0/Phase2 读 silu req；
    // Phase1 经 make_exp_neg_x_request 整拷贝自动继承，exp vv 已验证）
    const bool vv = silu_vv_from_env();
    if (vv) {
        app::AppTensorDesc vvflag;
        vvflag.para_data_i32 = {1};
        req.para_parameters["vin_vout"] = vvflag;
    }

    // SiluOp::compile_two_stage 无条件生成三相（Phase0 复用 SigmoidOp::compile_upcast，
    // 不读 SIGMOID_ONCHIP_UPCAST env，无需像 gen_sigmoid 那样 setenv）。
    auto insts = op::SiluOp::compile_two_stage(req);

    // === 三相 sched 平移合并 ===
    // 每 step 内 P0→P1→P2 串行；body_cycles = P0.body + P1.body + P2.body；
    // outer_loops = steps-1 不变；每 step 三相各自用 step 内独立 word（由 outer_inc 递增）。
    const uint32_t p0_body = insts.phase0_upcast.para_body_cycles;
    const uint32_t p1_body = insts.stage0_exp.para_merged_body_cycles;
    const uint32_t p2_body = insts.stage1_post.para_body_cycles;
    const uint32_t p0_off = 0;
    const uint32_t p1_off = p0_body;
    const uint32_t p2_off = p0_body + p1_body;
    const uint32_t body_total = p0_body + p1_body + p2_body;
    const uint32_t steps = insts.stage0_exp.para_total_steps;

    // 每个 IQ 通道的合并 sched：按 IQ 名字聚合三相。
    // addr_inc 策略与 ExpOp::get_iq_files（op/exp/exp_op.cpp）逐通道对齐：
    // 数据口随 outer step 递增地址，常数/scratch 固定地址（经 no_outer_inc_abs 豁免）。
    std::map<std::string, std::vector<SchedEntry>> merged;

    auto append = [&](const std::string& name, const std::vector<SchedEntry>& s, uint32_t off) {
        auto& dst = merged[name];
        for (const auto& e : s) dst.push_back({e.abs_cycle + off, e.code});
    };

    // Phase0 Upcast
    append("ur_rdata_0", insts.phase0_upcast.sched_ur_r0, p0_off);
    append("ur_rdata_1", insts.phase0_upcast.sched_ur_r1, p0_off);
    append("ur_wdata_0", insts.phase0_upcast.sched_ur_w0, p0_off);
    append("fpmul",      insts.phase0_upcast.sched_fpmul, p0_off);
    append("fptofp",     insts.phase0_upcast.sched_fptofp, p0_off);
    append("rtovr-3",    insts.phase0_upcast.sched_rtovr_3, p0_off);
    append("rtovr-4",    insts.phase0_upcast.sched_rtovr_4, p0_off);
    append("rtovr-7",    insts.phase0_upcast.sched_rtovr_7, p0_off);
    append("rtovr-35",   insts.phase0_upcast.sched_rtovr_35, p0_off);

    // Phase1 Exp（merged P1+P2 overlay；sched 已是合并表）
    append("ur_rdata_0", insts.stage0_exp.sched_ur_r0, p1_off);
    append("ur_rdata_1", insts.stage0_exp.sched_ur_r1, p1_off);
    append("ur_rdata_2", insts.stage0_exp.sched_ur_r2, p1_off);
    append("ur_wdata_0", insts.stage0_exp.sched_ur_w0, p1_off);
    append("ur_wdata_1", insts.stage0_exp.sched_ur_w1, p1_off);
    append("fpmul",      insts.stage0_exp.sched_fpmul, p1_off);
    append("fpadd",      insts.stage0_exp.sched_fpadd, p1_off);
    append("fptoint",    insts.stage0_exp.sched_fptoint, p1_off);
    append("inttofp",    insts.stage0_exp.sched_inttofp, p1_off);
    append("intadd",     insts.stage0_exp.sched_intadd, p1_off);
    append("logic",      insts.stage0_exp.sched_logic, p1_off);
    append("rtovr-0",    insts.stage0_exp.sched_rtovr_0, p1_off);
    append("rtovr-1",    insts.stage0_exp.sched_rtovr_1, p1_off);
    append("rtovr-3",    insts.stage0_exp.sched_rtovr_3, p1_off);
    append("rtovr-4",    insts.stage0_exp.sched_rtovr_4, p1_off);
    append("rtovr-5",    insts.stage0_exp.sched_rtovr_5, p1_off);
    append("rtovr-6",    insts.stage0_exp.sched_rtovr_6, p1_off);
    append("rtovr-9",    insts.stage0_exp.sched_rtovr_9, p1_off);
    append("rtovr-10",   insts.stage0_exp.sched_rtovr_10, p1_off);
    append("rtovr-11",   insts.stage0_exp.sched_rtovr_11, p1_off);
    append("rtovr-12",   insts.stage0_exp.sched_rtovr_12, p1_off);
    append("rtovr-13",   insts.stage0_exp.sched_rtovr_13, p1_off);
    append("rtovr-35",   insts.stage0_exp.sched_rtovr_35, p1_off);
    append("rtovr-36",   insts.stage0_exp.sched_rtovr_36, p1_off);

    // Phase2 postprocess（含 SiLU 最终乘窗：ur_r0/ur_r2/ur_w0/fpmul/rtovr-3/4/35 既有通道）
    append("ur_rdata_0", insts.stage1_post.sched_ur_r0, p2_off);
    append("ur_rdata_1", insts.stage1_post.sched_ur_r1, p2_off);
    append("ur_rdata_2", insts.stage1_post.sched_ur_r2, p2_off);
    append("ur_wdata_0", insts.stage1_post.sched_ur_w0, p2_off);
    append("fpmul",      insts.stage1_post.sched_fpmul, p2_off);
    append("fpadd",      insts.stage1_post.sched_fpadd, p2_off);
    append("fptofp",     insts.stage1_post.sched_fptofp, p2_off);
    append("intadd",     insts.stage1_post.sched_intadd, p2_off);
    append("rtovr-0",    insts.stage1_post.sched_rtovr_0, p2_off);
    append("rtovr-1",    insts.stage1_post.sched_rtovr_1, p2_off);
    append("rtovr-3",    insts.stage1_post.sched_rtovr_3, p2_off);
    append("rtovr-4",    insts.stage1_post.sched_rtovr_4, p2_off);
    append("rtovr-5",    insts.stage1_post.sched_rtovr_5, p2_off);
    append("rtovr-6",    insts.stage1_post.sched_rtovr_6, p2_off);
    append("rtovr-7",    insts.stage1_post.sched_rtovr_7, p2_off);
    append("rtovr-35",   insts.stage1_post.sched_rtovr_35, p2_off);

    // VIN/VOUT 捕获路由：三相各自的 14/15/16 窗口互不重叠（相位偏移天然错开）；
    // Phase2 vv 才出现的 logic/rtovr-11/12 也在此并入。非 vv 时这些 sched 全空。
    append("rtovr-14",   insts.phase0_upcast.sched_rtovr_14, p0_off);
    append("rtovr-15",   insts.phase0_upcast.sched_rtovr_15, p0_off);
    append("rtovr-16",   insts.phase0_upcast.sched_rtovr_16, p0_off);
    append("rtovr-14",   insts.stage0_exp.sched_rtovr_14, p1_off);
    append("rtovr-15",   insts.stage0_exp.sched_rtovr_15, p1_off);
    append("rtovr-16",   insts.stage0_exp.sched_rtovr_16, p1_off);
    append("logic",      insts.stage1_post.sched_logic, p2_off);
    append("rtovr-11",   insts.stage1_post.sched_rtovr_11, p2_off);
    append("rtovr-12",   insts.stage1_post.sched_rtovr_12, p2_off);
    append("rtovr-14",   insts.stage1_post.sched_rtovr_14, p2_off);
    append("rtovr-15",   insts.stage1_post.sched_rtovr_15, p2_off);
    append("rtovr-16",   insts.stage1_post.sched_rtovr_16, p2_off);

    // 使能流 68/69/70：合并 body 全程 0x3F 常开（VIN/VOUT 寄存器每拍自重载，
    // 捕获脉冲之外的拍保持上次值），emitter 压成 1 条 loops。
    if (vv) {
        for (uint32_t t = 0; t < body_total; ++t) {
            merged["68_vin0"].push_back({t, op::exp_iq::kVinVoutEnableCode});
            merged["69_vin1"].push_back({t, op::exp_iq::kVinVoutEnableCode});
            merged["70_vout0"].push_back({t, op::exp_iq::kVinVoutEnableCode});
        }
    }

    // === 通道 addr_inc / inc_from_cycle / no_outer_inc_abs：复刻 exp/sigmoid 用例语义 ===
    // Exp merged sched 的「flush 固定地址读」（scratch bank0@200/201、常数 bank4@6/@10..12）
    // 在 exp 自身坐标系的周期 = para_p1_body_cycles + kFlushRead*；三相合身后绝对周期 =
    // p1_off + p1_exp_local + rel。这些读【禁止】outer step 递增——否则 word1+ 把
    // scratch 读成未写过的后续地址，k/scale 全错（word0 恰好对齐才侥幸正确）。
    const uint32_t p1_exp_local = insts.stage0_exp.para_p1_body_cycles;  // exp 体内 preprocess 段长
    const uint32_t horner_start = p1_off + p1_exp_local;                 // merged 坐标下 Horner 起点
    std::vector<uint32_t> flush_abs;
    for (uint32_t r : {op::exp_iq::kFlushReadKf, op::exp_iq::kFlushReadKMin,
                       op::exp_iq::kFlushReadZero, op::exp_iq::kFlushReadScale,
                       op::exp_iq::kFlushReadKf2, op::exp_iq::kFlushReadKMax,
                       op::exp_iq::kFlushReadPosInf}) {
        flush_abs.push_back(horner_start + r);
    }
    // ur_r1 豁免表：flush 固定读 + Phase2 自己的 bank4 常数读（+1/magic/刷0/2.0），
    // 否则这些 const 读 ≥ inc_from_cycle（Horner 起点）会被随 step 递增读穿常数表。
    std::vector<uint32_t> r1_no_inc = flush_abs;
    for (const auto& e : insts.stage1_post.sched_ur_r1)
        r1_no_inc.push_back(p2_off + e.abs_cycle);
    // ur_r2 豁免表：exp P1 段全部为固定地址（bank4 常数 + bank1@0..4 Horner 系数）；
    // Phase2 的 bank6 读（Newton x_n 与最终乘的 σ）留在表外 → 随 step 递增（数据口）。
    std::vector<uint32_t> r2_no_inc;
    for (const auto& e : insts.stage0_exp.sched_ur_r2)
        r2_no_inc.push_back(p1_off + e.abs_cycle);

    // 映射 IQ 名字 -> (iq_id, code_bits, addr_inc)
    struct IqMeta { uint32_t id; uint32_t code_bits; bool addr_inc; };
    static const std::map<std::string, IqMeta> kIqMeta = {
        {"intadd",     {iq::IQ_ID_INTADD,       18, false}},
        {"fpmul",      {iq::IQ_ID_FPMUL,         8, false}},
        {"fpadd",      {iq::IQ_ID_FPADD,        10, false}},
        {"fptofp",     {iq::IQ_ID_FP_TO_FP,     10, false}},
        {"fptoint",    {iq::IQ_ID_FP_TO_INT,    10, false}},
        {"inttofp",    {iq::IQ_ID_INT_TO_FP,    11, false}},
        {"logic",      {iq::IQ_ID_LOGIC,        11, false}},
        {"ur_rdata_0", {iq::IQ_ID_UR_RDATA_0,   17, true }},
        // r1 = true + inc_from=horner_start：P1 常数(<起点)固定；Horner r 读逐字递增
        {"ur_rdata_1", {iq::IQ_ID_UR_RDATA_1,   17, true }},
        {"ur_rdata_2", {iq::IQ_ID_UR_RDATA_2,   17, true }},
        {"ur_wdata_0", {iq::IQ_ID_UR_WDATA_0,   33, true }},
        {"ur_wdata_1", {iq::IQ_ID_UR_WDATA_1,   33, false}},
        {"68_vin0",    {iq::IQ_ID_VIN0,          7, false}},
        {"69_vin1",    {iq::IQ_ID_VIN1,          7, false}},
        {"70_vout0",   {iq::IQ_ID_VOUT0,         7, false}},
    };
    auto rtovr_meta = [&](const std::string& name) -> IqMeta {
        // "rtovr-N"
        uint32_t n = static_cast<uint32_t>(std::stoul(name.substr(6)));
        return {iq::IQ_ID_RTOVR_BASE + n, 7, false};
    };

    // ---- debug: dump merged UR/rtovr schedules (SILUDBG_MERGED=1) ----
    if (std::getenv("SILUDBG_MERGED")) {
        for (const char* ch : {"ur_wdata_0", "ur_wdata_1", "ur_rdata_0",
                               "ur_rdata_1", "ur_rdata_2", "rtovr-35"}) {
            auto mi = merged.find(ch);
            if (mi == merged.end() || mi->second.empty()) continue;
            printf("[DBG] %s (%zu entries)\n", ch, mi->second.size());
            const bool is_w = (std::string(ch).find("wdata") != std::string::npos);
            const bool is_rtovr = (std::string(ch).find("rtovr") != std::string::npos);
            for (const auto& e : mi->second) {
                if (is_rtovr) {
                    printf("  cyc=%4u src=%u\n", e.abs_cycle,
                           (uint32_t)((e.code >> 1) & 0x3F));
                } else if (is_w) {
                    printf("  cyc=%4u bank=%u addr=%u wbe=0x%04x\n", e.abs_cycle,
                           (uint32_t)((e.code >> 1) & 7),
                           (uint32_t)((e.code >> 4) & 0xFF),
                           (uint32_t)((e.code >> 12) & 0xFFFF));
                } else {
                    printf("  cyc=%4u bank=%u addr=%u\n", e.abs_cycle,
                           (uint32_t)((e.code >> 1) & 7),
                           (uint32_t)((e.code >> 4) & 0xFF));
                }
            }
        }
    }

    std::vector<op::IqInstructionFile> files;
    for (auto& [name, sched] : merged) {
        if (sched.empty()) continue;
        IqMeta meta = (name.rfind("rtovr-", 0) == 0) ? rtovr_meta(name) : kIqMeta.at(name);
        uint32_t inc_from = 0u;
        const std::vector<uint32_t>* no_inc = nullptr;
        if (name == "ur_rdata_0")      { no_inc = &flush_abs; }
        else if (name == "ur_rdata_1") { inc_from = horner_start; no_inc = &r1_no_inc; }
        else if (name == "ur_rdata_2") { no_inc = &r2_no_inc; }
        op::IqInstructionFile f;
        f.para_iq_id = meta.id;
        f.para_iq_name = name;
        f.para_width_bits = 41 + meta.code_bits;
        f.para_data = op::exp_iq::emit_exp_embed_iq(
            sched, meta.code_bits, meta.addr_inc, steps, body_total,
            "SiluLsuMerged", inc_from, no_inc);
        files.push_back(std::move(f));
    }

    std::cout << "[SiluLsu] merged 3-phase compute: body_total=" << body_total
              << " (p0=" << p0_body << " p1=" << p1_body << " p2=" << p2_body
              << ") steps=" << steps << " iq_files=" << files.size()
              << (vv ? " [vin_vout]" : "") << std::endl;

    return files;
}

// ---------------------------------------------------------------------------
// HBM 数据：bank1/bank4 常数 = fp32 位模式（复用 Exp fp32 流水线）；
// bank2 输入 x 与 bank7 输出 y = fp16 dest_low（1 word = 4 lane、每 lane 低
// 16 bit 是 fp16 值）。与 sigmoid 版逐字节相同（bank 布局与常量表一致）。
// ---------------------------------------------------------------------------
void SiluLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                  std::vector<uint8_t>& hbm_bytes) const {
    const SiluDenseInfo dense = silu_dense_info_from_env();
    const uint16_t wc = desc_.inputs.at("input").word_count;

    // bulk 对齐布局：镜像只覆盖输入段（输出区由硬件覆写，不进 memory_init）。
    uint64_t total = 0;
    for (auto& kv : desc_.inputs) {
        total = std::max(total, input_gr_base(kv.first) +
                                    static_cast<uint64_t>(kv.second.word_count) * 16u);
    }
    hbm_bytes.assign(total, 0);

    std::mt19937 rng(seed + smc_id * 1000);
    // 与 sigmoid 同一甜区：x ~ U(-5, 3.3)，e^{-x} 不溢出；前 8 lane 放确定性边界
    std::uniform_real_distribution<float> dist(-5.0f, 3.3f);
    // 前 8 lane 确定性边界样例：0、±1、±4、饱和两侧
    const float fixed[8] = {0.0f, 1.0f, -1.0f, 4.0f, -4.0f, 8.0f, -8.0f, 2.0f};

    // ---- input：dense 模式按「全张量每 SMC total_elems」生成后切本 pass 片，
    // ---- 保证同一逻辑张量跨 pass 一致（RNG 流只依赖 seed+smc，不依赖 pass）。
    std::vector<uint8_t> x_bin;
    if (dense.dense) {
        std::vector<float> full_x(dense.total_elems);
        for (uint32_t i = 0; i < dense.total_elems; ++i)
            full_x[i] = (i < 8) ? fixed[i] : dist(rng);
        const uint32_t slice_begin = dense.pass * static_cast<uint32_t>(wc) * 8u;
        x_bin.reserve(static_cast<size_t>(wc) * 16u);
        for (uint32_t w = 0; w < wc; ++w) {
            uint16_t h[8];
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t idx = slice_begin + w * 8u + k;
                // 尾 pass 越界位补 0（silu(0)=0，golden 同步）
                const float v = (idx < dense.total_elems) ? full_x[idx] : 0.0f;
                h[k] = app::float32_to_float16(v);
            }
            append_dense8_word(x_bin, h);
        }
    } else {
        const uint32_t lanes = static_cast<uint32_t>(wc) * 4u;  // 每 word 4 elem
        std::vector<float> raw_x(lanes);
        for (uint32_t i = 0; i < lanes; ++i) {
            raw_x[i] = (i < 8) ? fixed[i] : dist(rng);
        }

        // ---- bank2: x fp16 dest_low ----
        x_bin.reserve(static_cast<size_t>(wc) * 16u);
        for (uint32_t w = 0; w < wc; ++w) {
            uint16_t h[4];
            for (uint32_t l = 0; l < 4; ++l) {
                const float v = raw_x[w * 4 + l];
                h[l] = app::float32_to_float16(v);
            }
            append_destlow_word(x_bin, h[0], h[1], h[2], h[3]);
        }
    }

    // ---- bank1: Remez 系数 c4..c0 fp32 broadcast ----
    // Phase1 复用 Exp 的 fp32 流水线（bias=127 / shift=23），Phase2 FPMUL/FPADD
    // 也是 fp32 语义 —— 常数必须按 fp32 位模式编码。
    // ⚠ 勿用 fp16 dest_low：fp16 位模式被 fp32 指令读作 ≈0 的次正规数，
    //   e^{-x} 全零 → denom≈0 → Newton 溢出 NaN（sigmoid 610 实测踩坑）。
    std::vector<uint8_t> coeff_bin;
    op::exp_math::append_coeff_words(coeff_bin, /*fp16=*/false);

    // ---- bank4: Exp fp32 常数表（SSOT: fill_preprocess_const_bank4 fp32 分支，
    // word0..13 = log2e, 127, 23, 0.5, 1.0, int1, int0, sqrt2, -, -,
    // -126.0, 127.0, +Inf, RN magic）+ 覆写 @8=2.0 / @9=MAGIC / @14=-1.0 ----
    std::vector<uint8_t> const_bin;
    op::exp_math::fill_preprocess_const_bank4(const_bin, /*fp16=*/false);
    const_bin.resize(static_cast<size_t>(kBank4ConstWords) * 16u);
    const auto f32_bits = [](float f) {
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    };
    auto patch_broadcast32 = [&](uint32_t word, uint32_t bits) {
        const size_t off = static_cast<size_t>(word) * 16u;
        for (uint32_t lane = 0; lane < 4; ++lane)
            std::memcpy(const_bin.data() + off + lane * 4u, &bits, 4);
    };
    // word8: 2.0f（Exp 表中 Softmax 保留槽；Phase2 Newton: x*(2 - d*x)）
    patch_broadcast32(8, f32_bits(2.0f));
    // word9: MAGIC 全 32 bit 0x7EF311C7；pack_intadd_sub_code 对 fp32 位模式
    // 做整数减 x0 = MAGIC - bits(denom)，不能只写低 16 bit。
    patch_broadcast32(9, kSiluNewtonMagic);
    // word14: -1.0f（Phase0 x*(-1)）
    patch_broadcast32(14, f32_bits(-1.0f));

    // ---- 落到 hbm_bytes ----
    auto place = [&](const char* name, const std::vector<uint8_t>& bin,
                     uint32_t expect_bytes) {
        const uint64_t base = input_gr_base(name);
        const uint32_t bytes =
            std::min<uint32_t>(expect_bytes, static_cast<uint32_t>(bin.size()));
        std::memcpy(hbm_bytes.data() + base, bin.data(), bytes);
    };
    place("coeff",  coeff_bin,  kBank1CoeffWords * 16u);
    place("other",  const_bin,  kBank4ConstWords * 16u);
    place("input",  x_bin,      static_cast<uint32_t>(wc) * 16u);

    (void)smc_id;
}

// ---------------------------------------------------------------------------
// Golden：对每个 lane 算 y = x * sigmoid(x)，写 fp16 dest_low
// ---------------------------------------------------------------------------
void SiluLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    auto it = input_datas.find("input");
    if (it == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& x_bin = it->second;

    // ---- dense：bank7 终态 = [0,nd) 完整 dense 输出 + [nd,2nd) S2 残留 ----
    // 元素映射：fp32 词 j<nd = elems 8j..8j+3（lo 组），词 nd+j = elems 8j+4..8j+7。
    // S2(steps=2nd) 对两组都发 dest_low 写（wbe=0x3333 只动各 lane 低16）：
    //   [0,nd)  低16=fp16(y_lo)；高16随后被 S3 downcast-hi（wbe=0xCCCC）覆写
    //           → 终态为完整 dense word。
    //   [nd,2nd) 低16=fp16(y_hi) 残留；高16=0（加载只写 [0,nd)，UR 上电清零，
    //           无任何阶段写该区高半）。调用方再把 [2nd,256) 补零。
    const SiluDenseInfo dense = silu_dense_info_from_env();
    if (dense.dense) {
        const uint32_t nd = dense.nd;
        if (x_bin.size() < static_cast<size_t>(nd) * 16u) {
            golden_out.clear();
            return;
        }
        const uint32_t elems = nd * 8u;
        std::vector<uint16_t> y(elems);
        for (uint32_t w = 0; w < nd; ++w) {
            uint16_t h[8];
            read_dense8_word(x_bin.data() + static_cast<size_t>(w) * 16u, h);
            for (uint32_t k = 0; k < 8; ++k) {
                // 与 legacy golden 完全同源：fp16 位 → fp32 → host_exp + Newton 镜像
                const float x = app::float16_to_float32(h[k]);
                const float e = op::exp_math::host_exp_f32(-x);
                float sigma;
                if (std::isinf(e) && e > 0.f) {
                    sigma = 0.f;
                } else {
                    sigma = silu_newton_recip(1.0f + e, kSiluNewtonIters);
                }
                y[w * 8u + k] = app::float32_to_float16(x * sigma);
            }
        }
        golden_out.clear();
        golden_out.reserve(static_cast<size_t>(nd) * 2u * 16u);
        for (uint32_t w = 0; w < nd; ++w) {
            append_dense8_word(golden_out, &y[w * 8u]);
        }
        for (uint32_t w = 0; w < nd; ++w) {
            // 残留词：lane k 低16 = fp16(y[8w+4+k])，高16 = 0
            uint16_t junk[8] = {y[w * 8u + 4u], y[w * 8u + 5u],
                                y[w * 8u + 6u], y[w * 8u + 7u], 0, 0, 0, 0};
            append_dense8_word(golden_out, junk);
        }
        return;
    }

    const uint32_t lanes = static_cast<uint32_t>(x_bin.size()) / 4u;
    golden_out.resize(static_cast<size_t>(lanes) * 4u);
    for (uint32_t i = 0; i < lanes; ++i) {
        // 解 dest_low：lane 低 16 bit 是 fp16 bits
        uint32_t lane_bits = 0;
        std::memcpy(&lane_bits, x_bin.data() + i * 4, 4);
        const uint16_t h = static_cast<uint16_t>(lane_bits & 0xFFFFu);
        const float x = app::float16_to_float32(h);
        // 复用 Exp 的 SSOT host_exp_f32（含 k≤-126→0 / k≥127→+Inf）；σ = 1/(1+e^{-x})
        const float e = op::exp_math::host_exp_f32(-x);
        float sigma;
        if (std::isinf(e) && e > 0.f) {
            sigma = 0.f;  // x << 0 → sigmoid→0
        } else {
            // 与 RTL 行为对齐：片上 Newton 迭代 kSiluNewtonIters 次
            sigma = silu_newton_recip(1.0f + e, kSiluNewtonIters);
        }
        // ★ SiLU：FP32 域单乘（与 RTL Phase2 最终乘的乘序一致），再降 fp16
        const float y32 = x * sigma;
        const uint16_t y_h = app::float32_to_float16(y32);
        const uint32_t lane_out = pack_fp16_destlow(y_h);
        std::memcpy(golden_out.data() + i * 4, &lane_out, 4);
    }
}

// ---------------------------------------------------------------------------
// dense 需求形状组装：stage_0 load / stage_1 upcast_dense / stage_2 exp /
// stage_3 post / stage_4 downcast_hi / stage_5 store
// （结构复制自 assemble_softmax_case 的 per-SMC/meta 段，保持基类公共路径不动。）
// ---------------------------------------------------------------------------
bool SiluLsuOp::assemble_silu_dense_case() const {
    const SiluDenseInfo info = silu_dense_info_from_env();
    if (!info.dense) {
        std::cerr << "[SiluLsu] assemble_silu_dense_case requires SILU_DENSE=1\n";
        return false;
    }
    const std::string case_root = cfg_.case_root;
    silu_mkdir_p(case_root);
    silu_mkdir_p(cfg_.hbm_init_dir);

    // ---- 固定地址映射（需求文档：in0@0x0 / in1@0x10000000 / in2@0x20000000 /
    //      out0@0x70000000；intlv=每 SMC 通道字节数，由 desc 的 gr_intlv_addr
    //      烘焙进 LDB/STB 参数；pass 偏移只加在 in0/out0 上，系数/常数表
    //      各 pass 共享）。TB 1MB alias 下这些地址全折叠到 0（in0 与 in1 撞车），
    //      故 fixed 模式仅产 FPGA 描述符：override 只在生成 load/store IQ 期间
    //      生效；hbm/golden 仍按打包映射落盘（内容与基址无关，逐字节一致）；
    //      meta 显式记录 fixed 基址供 FPGA 流程消费。 ----
    const uint64_t pass_off =
        static_cast<uint64_t>(info.pass) * info.nd * 16u;
    if (info.fixed_addr) {
        input_gr_override_["coeff"] = 0x10000000ULL;
        input_gr_override_["input"] = 0x0ULL + pass_off;
        input_gr_override_["other"] = 0x20000000ULL;
        store_gr_override_valid_ = true;
        store_gr_override_ = 0x70000000ULL + pass_off;
    }

    // ---- stage 序列：0=Load / 1..4 compute / 5=Store ----
    std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>> stages;
    stages.push_back({"load", generate_load_iq_files()});
    for (auto& g : generate_dense_compute_stages()) stages.push_back(std::move(g));
    stages.push_back({"store", generate_store_iq_files()});

    // 捕获 meta 用基址（fixed=需求地址；否则=打包地址），随后清 override。
    const uint64_t meta_coeff_base = input_gr_base("coeff");
    const uint64_t meta_input_base = input_gr_base("input");
    const uint64_t meta_other_base = input_gr_base("other");
    const uint64_t meta_store_base = store_gr_base();
    input_gr_override_.clear();
    store_gr_override_valid_ = false;

    const std::string smi_root = case_root + "/smi_iq_inst";
    for (uint32_t s = 0; s < stages.size(); ++s) {
        const std::string dir = smi_root + "/stage_" + std::to_string(s);
        silu_mkdir_p(dir);
        silu_write_iq_files_to_dir(dir, stages[s].second);
        std::cout << "[SiluLsu] stage_" << s << " (" << stages[s].first
                  << "): " << stages[s].second.size() << " iq files" << std::endl;
    }

    // ---- per-SMC：ur 零初始化 + hbm 数据 + golden（bank7 终态含 S2 残留）----
    for (uint8_t smc = 0; smc < desc_.num_smc; ++smc) {
        const std::string smc_dir = case_root + "/smc_" + std::to_string(smc);
        silu_mkdir_p(smc_dir + "/ur_data");
        silu_mkdir_p(smc_dir + "/output_bank");
        for (int b = 0; b < 8; ++b)
            silu_write_zero_bank(smc_dir + "/ur_data/bank" + std::to_string(b) + ".hex",
                                 256);

        std::vector<uint8_t> hbm_data;
        generate_hbm_data(smc, cfg_.seed_base, hbm_data);
        silu_write_hex_file(cfg_.hbm_init_dir + "/memory_init" +
                                std::to_string(smc + 1) + ".hex",
                            hbm_data, 16);

        std::map<std::string, std::vector<uint8_t>> input_datas;
        for (auto& [name, port] : desc_.inputs) {
            const uint64_t base = input_gr_base(name);
            const uint32_t data_bytes = port.word_count * 16u;
            input_datas[name] = std::vector<uint8_t>(
                hbm_data.begin() + base, hbm_data.begin() + base + data_bytes);
        }

        std::vector<uint8_t> golden;
        generate_golden_for_smc(smc, input_datas, golden);
        const uint32_t ur_bank_depth = 256;
        if (golden.size() / 16 < ur_bank_depth) golden.resize(ur_bank_depth * 16u, 0);
        silu_write_hex_file(smc_dir + "/output_bank/bank" +
                                std::to_string(desc_.output.bank) + "_final.hex",
                            golden, 16);
    }

    // ---- meta_v3.json（verify_ddr_v3.py 消费；fixed 模式记录需求基址）----
    {
        std::ofstream mf(case_root + "/meta_v3.json");
        if (mf) {
            mf << "{\n";
            mf << "  \"op\": \"" << get_name() << "\",\n";
            mf << "  \"num_smc\": " << static_cast<int>(desc_.num_smc) << ",\n";
            mf << "  \"out_bank\": " << static_cast<int>(desc_.output.bank) << ",\n";
            mf << "  \"out_words\": " << desc_.output.word_count << ",\n";
            mf << "  \"store_byte_base\": " << meta_store_base << ",\n";
            mf << "  \"word_bytes\": 16,\n";
            mf << "  \"dense\": true,\n";
            mf << "  \"dense_elems_per_word\": 8,\n";
            mf << "  \"pass\": " << info.pass << ",\n";
            mf << "  \"total_elems_per_smc\": " << info.total_elems << ",\n";
            mf << "  \"gr_intlv_addr\": " << desc_.gr_intlv_addr << ",\n";
            mf << "  \"fixed_addr\": " << (info.fixed_addr ? "true" : "false") << ",\n";
            mf << "  \"inputs\": [\n";
            mf << "    {\"name\": \"coeff\", \"byte_base\": " << meta_coeff_base
               << ", \"words\": " << desc_.inputs.at("coeff").word_count
               << ", \"word_offset\": 0},\n";
            mf << "    {\"name\": \"input\", \"byte_base\": " << meta_input_base
               << ", \"words\": " << desc_.inputs.at("input").word_count
               << ", \"word_offset\": 0},\n";
            mf << "    {\"name\": \"other\", \"byte_base\": " << meta_other_base
               << ", \"words\": " << desc_.inputs.at("other").word_count
               << ", \"word_offset\": 0}\n";
            mf << "  ]\n";
            mf << "}\n";
        }
    }

    std::cout << "[SiluLsu] Dense case assembled: " << case_root << " ("
              << static_cast<int>(desc_.num_smc) << " SMCs, stages=" << stages.size()
              << ", nd=" << info.nd << ", pass=" << info.pass
              << ", total_elems/smc=" << info.total_elems
              << (info.fixed_addr ? ", FIXED_ADDR" : "") << ")" << std::endl;
    return true;
}

} // namespace lsu
} // namespace aiacc

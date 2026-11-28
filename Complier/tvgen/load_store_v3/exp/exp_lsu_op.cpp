#include "exp_lsu_op.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>

#include "../../app/fp16_utils.h"
#include "../../op/exp/exp_decompose.h"

namespace aiacc {
namespace lsu {

namespace {
// bank4 常数表占用 word0..13（word8..9 为 Softmax 预留零槽）。
constexpr uint16_t kBank4ConstWords = 14;
// bank1 Remez 系数占用 word0..4。
constexpr uint16_t kBank1CoeffWords = 5;

// EXP_FP16=1：原生 fp16 8-lane 微码（para_dtype=1 分支）——仅诊断用途。
// 2026-10-28 实测 LSU 上下文 vv/非 vv 均 8/8 FAIL（P1 完成 r@bank0，P2 未写
// bank3，fp16 kernel 分支在 LSU 封装下未走通），需求 fp16 形状请走 EXP_DENSE=1
// （fp16 dense 包装已验证 fp32 流水线）。默认 0 不改变既有 fp32 路径。
bool exp_fp16_from_env() {
    if (const char* e = std::getenv("EXP_FP16")) {
        return !(e[0] == '0' && e[1] == '\0');
    }
    return false;
}

// ---- dense（EXP_DENSE=1）env 信息 ----
struct ExpDenseInfo {
    bool dense{false};
    uint16_t nd{8};            // dense words/pass（≤100：2nd≤200 scratch@200/201）
    uint32_t total_elems{0};   // 每 SMC 全张量元素数（跨 pass 一致）
    uint32_t pass{0};
};

ExpDenseInfo exp_dense_info_from_env() {
    ExpDenseInfo info;
    const char* e = std::getenv("EXP_DENSE");
    info.dense = (e && e[0] == '1' && e[1] == '\0');
    if (!info.dense) return info;
    int nd = 8;
    if (const char* w = std::getenv("LSU_WC")) {
        const int v = std::atoi(w);
        if (v > 0 && v <= 100) nd = v;
    }
    info.nd = static_cast<uint16_t>(nd);
    info.total_elems = static_cast<uint32_t>(nd) * 8u;
    if (const char* t = std::getenv("EXP_TOTAL_ELEMS")) {
        const int v = std::atoi(t);
        if (v > 0) info.total_elems = static_cast<uint32_t>(v);
    }
    if (const char* p = std::getenv("EXP_PASS")) {
        const int v = std::atoi(p);
        if (v >= 0) info.pass = static_cast<uint32_t>(v);
    }
    return info;
}

// dense 8×fp16/word（与 softmax streaming/silu dense 同布局）：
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
//      silu 的 silu_* 私有拷贝，保持基类公共路径不动）----
void exp_mkdir_p(const std::string& path) {
    (void)system((std::string("mkdir -p \"") + path + "\"").c_str());
}

void exp_write_hex_file(const std::string& path, const std::vector<uint8_t>& data,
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

void exp_write_zero_bank(const std::string& path, uint32_t lines) {
    std::vector<uint8_t> zeros(lines * 16u, 0);
    exp_write_hex_file(path, zeros, 16);
}

std::string exp_iq_filename_from_name(uint32_t /*id*/, const std::string& raw_name) {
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

void exp_write_iq_files_to_dir(const std::string& dir,
                               const std::vector<op::IqInstructionFile>& files) {
    struct IqFileEntry {
        std::vector<uint8_t> data;
        uint32_t width_bits{0};
    };
    std::map<std::string, IqFileEntry> file_map;
    for (auto& f : files) {
        std::string fname = exp_iq_filename_from_name(f.para_iq_id, f.para_iq_name);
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

LsuComputeDesc ExpLsuOp::default_compute_desc() {
    // dense（需求形状）分支：输入/输出常驻 bank7，8×fp16/word。
    const ExpDenseInfo dense = exp_dense_info_from_env();
    if (dense.dense) {
        LsuComputeDesc d;
        // std::map 按 key 字典序排 HBM 段：coeff -> input -> other -> store。
        d.inputs["coeff"] = {1, 0, kBank1CoeffWords};   // bank1: Remez c4..c0
        d.inputs["input"] = {7, 0, dense.nd};           // bank7: x dense（8/word）
        d.inputs["other"] = {4, 0, kBank4ConstWords};   // bank4: 常数表（同 legacy）
        d.output = {7, 0, dense.nd};                    // bank7: y dense 原位覆写
        d.num_smc = 8;
        d.smc_id_en = 7;                                // SMC0..7 同微码
        d.gr_intlv_addr = 0x10000000ULL;                // sim 约定（runner 窗口自洽）
        d.bulk_mode = true;
        return d;
    }
    // 每 word ≈115 拍（P1 56 + P2 59）；默认可用 LSU_WC 覆盖，上限 200。
    // 真正瓶颈在 bank0：r 逐词写 bank0@0..wc-1，而 k/scale 固定暂存 bank0@200/201
    // （exp_preprocess_op.h para_k_scratch_addr/para_scale_scratch_addr），wc>200 时
    // 第 200/201 词的 r 与暂存撞车（2026-10-27 LSU_WC=251 实测恰好这两词错）。
    // （bank1 侧只有 coeff@0..4 + 单词 flush scale 暂存@5，不占容量。）
    uint16_t wc = 8;
    if (const char* e = std::getenv("LSU_WC")) {
        int v = std::atoi(e);
        if (v > 0 && v <= 200) wc = static_cast<uint16_t>(v);
    }
    LsuComputeDesc d;
    // std::map 按 key 字典序排 HBM 段：coeff -> input -> other -> store。
    d.inputs["coeff"] = {1, 0, kBank1CoeffWords};   // bank1: Remez c4..c0
    d.inputs["input"] = {2, 0, wc};                 // bank2: x
    d.inputs["other"] = {4, 0, kBank4ConstWords};   // bank4: 常数表
    d.output = {3, 0, wc};                          // bank3: y
    d.num_smc = 8;
    d.smc_id_en = 7;                                // SMC0..7 同微码
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> ExpLsuOp::generate_compute_iq_files() const {
    app::AppOperatorRequest req;
    req.para_operator = "Exp";
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1;
    const bool fp16 = exp_fp16_from_env();
    req.para_dimensions.para_w =
        desc_.output.word_count * (fp16 ? 8u : 4u);  // fp32: 4 / 原生fp16: 8 elem/word

    app::AppTensorDesc input;
    input.para_name = "input_tensor";
    input.para_dtype = fp16 ? app::AppDataType::FLOAT16 : app::AppDataType::FLOAT32;
    input.para_shape = {req.para_dimensions.para_n, req.para_dimensions.para_c,
                        req.para_dimensions.para_h, req.para_dimensions.para_w};
    req.para_inputs["input_tensor"] = input;

    // 8 SMC：smc_id_en=7、rtovr_read_extend_loops=7（apply_smc_params 的默认派生）。
    app::AppTensorDesc num_smc;
    num_smc.para_data_i32 = {static_cast<int32_t>(desc_.num_smc)};
    req.para_parameters["num_smc"] = num_smc;

    // VIN/VOUT 直通（FPGA USE_RTOVR_SPARSE_MASK 唯一合法通路；全交叉仿真同码兼容）。
    // 默认开启；EXP_VIN_VOUT=0 临时关回直连路由做调试对照（仿 MUL_VIN_VOUT）。
    bool use_vv = true;
    if (const char* e = std::getenv("EXP_VIN_VOUT")) {
        use_vv = !(e[0] == '0' && e[1] == '\0');
    }
    app::AppTensorDesc vin_vout;
    vin_vout.para_data_i32 = {use_vv ? 1 : 0};
    req.para_parameters["vin_vout"] = vin_vout;

    auto insts = op::ExpOp::compile_merged(req);
    return insts.get_iq_files();
}

// ---------------------------------------------------------------------------
// dense 模式（EXP_DENSE=1）：3 组 compute stage（upcast_dense / exp / downcast）
// ---------------------------------------------------------------------------
std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>>
ExpLsuOp::generate_dense_compute_stages() const {
    const ExpDenseInfo info = exp_dense_info_from_env();
    const uint32_t nd = info.nd;
    const uint32_t fp32_words = nd * 2u;   // fp32 工作区词数（lo@0..nd-1, hi@nd..2nd-1）

    app::AppOperatorRequest req;
    req.para_operator = "Exp";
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

    const bool vv = []() {
        if (const char* e = std::getenv("EXP_VIN_VOUT")) {
            return !(e[0] == '0' && e[1] == '\0');
        }
        return true;
    }();
    if (vv) {
        app::AppTensorDesc vvflag;
        vvflag.para_data_i32 = {1};
        req.para_parameters["vin_vout"] = vvflag;
    }

    // Exp 只消费维度/参数（数值在 golden 侧），输入已是片上 fp32 x
    app::AppOperatorRequest exp_req = req;
    exp_req.para_inputs["input_tensor"].para_dtype = app::AppDataType::FLOAT32;

    auto up = op::ExpOp::compile_dense_upcast(req, nd, nd * 8u,
                                              desc_.smc_id_en, /*hi_base=*/nd);
    auto exp = op::ExpOp::compile_merged(exp_req);  // steps = nd*8/4 = 2*nd
    auto dn = op::ExpOp::compile_dense_downcast(req, nd, nd * 8u,
                                                desc_.smc_id_en, /*src_base=*/0);
    if (exp.para_total_steps != fp32_words) {
        std::cerr << "[ExpLsu][FATAL] dense: exp steps=" << exp.para_total_steps
                  << " != 2*nd=" << fp32_words << std::endl;
    }

    std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>> stages;
    stages.push_back({"upcast_dense", up.get_iq_files()});
    stages.push_back({"exp", exp.get_iq_files()});
    stages.push_back({"downcast", dn.get_iq_files()});
    std::cout << "[ExpLsu] dense compute stages: nd=" << nd
              << " fp32_words=" << fp32_words
              << " (elems/SMC/pass=" << nd * 8u << ")"
              << (vv ? " [vin_vout]" : "") << std::endl;
    return stages;
}

void ExpLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                 std::vector<uint8_t>& hbm_bytes) const {
    const uint16_t wc = desc_.inputs.at("input").word_count;
    const bool fp16 = exp_fp16_from_env();
    const ExpDenseInfo dense = exp_dense_info_from_env();
    const uint32_t lanes_per_word = (fp16 || dense.dense) ? 8u : 4u;

    // bulk 对齐布局：镜像只覆盖输入段（输出区由硬件覆写，不进 memory_init）。
    uint64_t total = 0;
    for (auto& kv : desc_.inputs) {
        total = std::max(total, input_gr_base(kv.first) +
                                    static_cast<uint64_t>(kv.second.word_count) * 16u);
    }
    hbm_bytes.assign(total, 0);

    std::mt19937 rng(seed + smc_id * 1000);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    // 前 8 lane 放确定性边界样例：正常值 + 双侧 k-flush；其余随机 ~[-100,100]。
    const float fixed[8] = {0.0f, 1.0f, -1.0f, 0.5f, 88.0f, -88.0f, 90.0f, -90.0f};

    std::vector<float> raw_x(static_cast<size_t>(wc) * lanes_per_word);
    std::vector<uint8_t> x_bin;
    if (dense.dense) {
        // ---- input：dense 模式按「全张量每 SMC total_elems」生成后切本 pass 片，
        // ---- 保证同一逻辑张量跨 pass 一致（RNG 流只依赖 seed+smc，不依赖 pass）。
        std::vector<float> full_x(dense.total_elems);
        for (uint32_t i = 0; i < dense.total_elems; ++i)
            full_x[i] = (i < 8) ? fixed[i] : dist(rng);
        const uint32_t slice_begin = dense.pass * static_cast<uint32_t>(wc) * 8u;
        x_bin.reserve(static_cast<size_t>(wc) * 16u);
        for (uint32_t w = 0; w < wc; ++w) {
            uint16_t h[8];
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t idx = slice_begin + w * 8u + k;
                // 尾 pass 越界位补 0（exp(0)=1，golden 同步）
                const float v = (idx < dense.total_elems) ? full_x[idx] : 0.0f;
                h[k] = app::float32_to_float16(v);
            }
            append_dense8_word(x_bin, h);
        }
        // coeff/other 常数走 fp32 填充路径（x 取值无关，只要形状对）。
        for (size_t i = 0; i < raw_x.size(); ++i)
            raw_x[i] = (i < 8) ? fixed[i] : dist(rng);
    } else {
        for (size_t i = 0; i < raw_x.size(); ++i) {
            raw_x[i] = (i < 8) ? fixed[i] : dist(rng);
        }
        // legacy fp32：x_bin 由 fill_merged_exp_host_data 生成（fp32 平坦 4B/elem）。
        if (fp16) {
            x_bin.reserve(static_cast<size_t>(wc) * 16u);
            for (size_t i = 0; i < raw_x.size(); ++i) {
                const uint16_t h = app::float32_to_float16(raw_x[i]);
                x_bin.push_back(static_cast<uint8_t>(h & 0xFF));
                x_bin.push_back(static_cast<uint8_t>(h >> 8));
            }
        }
    }

    std::vector<uint8_t> coeff_bin, const_bin, helper_x;
    op::exp_math::fill_merged_exp_host_data(raw_x, /*fp16=*/false,
                                            coeff_bin, const_bin, helper_x);
    if (!dense.dense && !fp16) x_bin = std::move(helper_x);

    auto place = [&](const char* name, const std::vector<uint8_t>& bin,
                     uint32_t expect_bytes) {
        const uint64_t base = input_gr_base(name);
        const uint32_t bytes = std::min<uint32_t>(expect_bytes,
                                                  static_cast<uint32_t>(bin.size()));
        std::memcpy(hbm_bytes.data() + base, bin.data(), bytes);
    };
    place("coeff", coeff_bin, kBank1CoeffWords * 16u);
    place("other", const_bin, kBank4ConstWords * 16u);
    place("input", x_bin, static_cast<uint32_t>(wc) * 16u);
}

void ExpLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    auto it = input_datas.find("input");
    if (it == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& x_bin = it->second;
    const ExpDenseInfo dense = exp_dense_info_from_env();

    if (dense.dense) {
        // dense：bank7 终态 = [0,nd) 完整 dense 输出，[nd,256) 零（UR 初始化，
        // downcast 只写 [0,nd)）。元素映射：fp32 词 j<nd = elems 8j..8j+3（lo），
        // 词 nd+j = elems 8j+4..8j+7（hi）—— 与 upcast/downcast 布局一致。
        // 数值：fp16→fp32 精确提升，Exp fp32 流水线 SSOT = host_exp_f32，
        // fp32→fp16 = FPTOFP 舍入（与 silu dense golden 同款，已 8/8 验证）。
        const uint32_t nd = desc_.output.word_count;
        golden_out.reserve(static_cast<size_t>(nd) * 16u);
        for (uint32_t w = 0; w < nd; ++w) {
            uint16_t x_h[8], y_h[8];
            read_dense8_word(x_bin.data() + w * 16u, x_h);
            for (uint32_t k = 0; k < 8; ++k) {
                const float x = app::float16_to_float32(x_h[k]);
                const float y = op::exp_math::host_exp_f32(x);
                y_h[k] = app::float32_to_float16(y);
            }
            append_dense8_word(golden_out, y_h);
        }
        return;
    }

    const bool fp16 = exp_fp16_from_env();
    const uint32_t lane_bytes = fp16 ? 2u : 4u;
    const uint32_t lanes = static_cast<uint32_t>(x_bin.size()) / lane_bytes;
    golden_out.resize(static_cast<size_t>(lanes) * lane_bytes);
    for (uint32_t i = 0; i < lanes; ++i) {
        if (!fp16) {
            float x, y;
            std::memcpy(&x, x_bin.data() + i * 4, 4);
            y = op::exp_math::host_exp_f32(x);  // SSOT：RTL 应为 bit-exact
            std::memcpy(golden_out.data() + i * 4, &y, 4);
        } else {
            // fp16：bank2 装的是半精度位型；golden 走 fp16 管线 SSOT（内部先半舍入再分解）。
            uint16_t x16;
            std::memcpy(&x16, x_bin.data() + i * 2, 2);
            const float x = app::float16_to_float32(x16);
            const uint16_t y16 = op::exp_math::host_exp_f16_bits(x);
            std::memcpy(golden_out.data() + i * 2, &y16, 2);
        }
    }
}

bool ExpLsuOp::assemble_exp_dense_case() const {
    const ExpDenseInfo info = exp_dense_info_from_env();
    if (!info.dense) {
        std::cerr << "[ExpLsu] assemble_exp_dense_case requires EXP_DENSE=1\n";
        return false;
    }
    const std::string case_root = cfg_.case_root;
    exp_mkdir_p(case_root);
    exp_mkdir_p(cfg_.hbm_init_dir);

    // ---- stage 序列：0=Load / 1..3 compute / 4=Store（sim 约定打包映射）----
    std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>> stages;
    stages.push_back({"load", generate_load_iq_files()});
    for (auto& g : generate_dense_compute_stages()) stages.push_back(std::move(g));
    stages.push_back({"store", generate_store_iq_files()});

    const std::string smi_root = case_root + "/smi_iq_inst";
    for (uint32_t s = 0; s < stages.size(); ++s) {
        const std::string dir = smi_root + "/stage_" + std::to_string(s);
        exp_mkdir_p(dir);
        exp_write_iq_files_to_dir(dir, stages[s].second);
        std::cout << "[ExpLsu] stage_" << s << " (" << stages[s].first
                  << "): " << stages[s].second.size() << " iq files" << std::endl;
    }

    // ---- per-SMC：ur 零初始化 + hbm 数据 + golden ----
    for (uint8_t smc = 0; smc < desc_.num_smc; ++smc) {
        const std::string smc_dir = case_root + "/smc_" + std::to_string(smc);
        exp_mkdir_p(smc_dir + "/ur_data");
        exp_mkdir_p(smc_dir + "/output_bank");
        for (int b = 0; b < 8; ++b)
            exp_write_zero_bank(smc_dir + "/ur_data/bank" + std::to_string(b) + ".hex",
                                256);

        std::vector<uint8_t> hbm_data;
        generate_hbm_data(smc, cfg_.seed_base, hbm_data);
        exp_write_hex_file(cfg_.hbm_init_dir + "/memory_init" +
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
        exp_write_hex_file(smc_dir + "/output_bank/bank" +
                               std::to_string(desc_.output.bank) + "_final.hex",
                           golden, 16);
    }

    // ---- meta_v3.json（runner 消费；sim 约定基址）----
    {
        std::ofstream mf(case_root + "/meta_v3.json");
        if (mf) {
            mf << "{\n";
            mf << "  \"op\": \"" << get_name() << "\",\n";
            mf << "  \"num_smc\": " << static_cast<int>(desc_.num_smc) << ",\n";
            mf << "  \"out_bank\": " << static_cast<int>(desc_.output.bank) << ",\n";
            mf << "  \"out_words\": " << desc_.output.word_count << ",\n";
            mf << "  \"store_byte_base\": " << store_gr_base() << ",\n";
            mf << "  \"word_bytes\": 16,\n";
            mf << "  \"dense\": true,\n";
            mf << "  \"dense_elems_per_word\": 8,\n";
            mf << "  \"pass\": " << info.pass << ",\n";
            mf << "  \"total_elems_per_smc\": " << info.total_elems << ",\n";
            mf << "  \"inputs\": [\n";
            size_t i = 0;
            const size_t ni = desc_.inputs.size();
            for (auto& [name, port] : desc_.inputs) {
                mf << "    {\"name\": \"" << name << "\", \"byte_base\": "
                   << input_gr_base(name) << ", \"words\": " << port.word_count
                   << ", \"word_offset\": " << port.word_offset << "}"
                   << (++i < ni ? "," : "") << "\n";
            }
            mf << "  ]\n";
            mf << "}\n";
        }
    }

    std::cout << "[ExpLsu] Dense case assembled: " << case_root << " ("
              << static_cast<int>(desc_.num_smc) << " SMCs, stages=" << stages.size()
              << ", nd=" << info.nd << ", pass=" << info.pass
              << ", total_elems/smc=" << info.total_elems << ")" << std::endl;
    return true;
}

} // namespace lsu
} // namespace aiacc

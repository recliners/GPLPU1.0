#include "sig_lsu_op.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>

#include "../../app/fp16_utils.h"
#include "../../iq/iq_id_defs.h"
#include "../../op/exp/exp_decompose.h"
#include "../../op/exp/exp_iq_utils.h"
#include "../../op/sigmoid/sigmoid_op.h"

namespace aiacc {
namespace lsu {

using op::exp_iq::SchedEntry;

namespace {
// bank4 常数表占用 word0..14（word8..9 在 Exp 语义中为 Softmax 保留槽，
// Sigmoid 版覆写为 2.0 / MAGIC；word14 = -1.0f，Phase0 x*(-1) 常数，
// 原 bank7 negone 段挪入此处，腾出 bank7 给 Phase2 刷0 + FP16 输出）。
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

// Newton-Raphson 初值魔法常数（对齐 sigmoid_op.cpp::kNewtonMagic）
constexpr uint32_t kSigNewtonMagic = 0x7EF311C7u;
// 默认 Newton 迭代次数（与 sigmoid_op.cpp kSigmoidDefaultNewtonIters 对齐）
constexpr uint32_t kSigNewtonIters = 2u;

inline float sig_newton_recip_magic(float d) {
    uint32_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    bits = kSigNewtonMagic - bits;
    float x0 = 0.f;
    std::memcpy(&x0, &bits, sizeof(x0));
    return x0;
}

inline float sig_newton_recip(float d, uint32_t iters) {
    float x = sig_newton_recip_magic(d);
    for (uint32_t i = 0; i < iters; ++i)
        x = x * (2.0f - d * x);
    return x;
}
}  // namespace

LsuComputeDesc SigLsuOp::default_compute_desc() {
    // 每 word ≈ (P0 30 + P1 115 + P2 125) = 270 拍；word count 上限受 IQ 深度/UR 容量约束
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
    d.inputs["other"]  = {4, 0, kBank4ConstWords};    // bank4: exp 常数表 + sigmoid @8/@9 + @14=-1.0f
    d.output = {7, 0, wc};                            // bank7: y (fp16 dest_low，高16位已刷0)
    d.num_smc = 8;
    d.smc_id_en = 7;                                  // SMC0..7 同微码
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

// ---------------------------------------------------------------------------
// compute：拉三次 compile（P0/P1/P2），把三相 sched 按 cycle 平移合并，
// 每个 IQ 通道用统一 body + outer_loops 配置一次性 emit。body = p0.body + p1.body + p2.body，
// steps 与原 phase 保持一致（实际上是 wc-1 的 outer_loops），地址随 outer_inc 递增。
// ---------------------------------------------------------------------------
std::vector<op::IqInstructionFile> SigLsuOp::generate_compute_iq_files() const {
    // Phase1 Exp 输入：FP32 -x @bank2，元素个数 = wc * 4（fp32 每 word 4 lane）。
    // Sigmoid/Exp 内部 fp32 语义：每 word 4 elem，steps = ceil(elem/4)。
    // 但 sigmoid Phase0 把 fp16 x 转成 fp32，所以 sigmoid 的 W = wc*4 （逻辑元素数）；
    // steps 在 sigmoid/Exp 内部 = (W+3)/4 = wc。
    const uint32_t wc = desc_.output.word_count;

    app::AppOperatorRequest req;
    req.para_operator = "Sigmoid";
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

    // 打开片上 FPtoFP upcast（Phase0），否则 SigmoidOp 默认 host 预写 fp32 -x，Phase0 被短路。
    // compile_two_stage 在内部读 SIGMOID_ONCHIP_UPCAST env，这里无需注入参数。
    // （当前 sigmoid_op.cpp 只通过 getenv 读 env，故在调用 compile_two_stage 前确保环境
    //   已经 setenv("SIGMOID_ONCHIP_UPCAST","1")；见 gen_sigmoid_lsu_case.cpp。）
    auto insts = op::SigmoidOp::compile_two_stage(req);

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

    // Phase2 postprocess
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

    // === 通道 addr_inc / inc_from_cycle / no_outer_inc_abs：复刻 exp 独立用例语义 ===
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
    // Phase2 的 bank6 x_n 读留在表中之外 → 随 step 递增（这正是它唯一需要 inc 的项）。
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
    };
    auto rtovr_meta = [&](const std::string& name) -> IqMeta {
        // "rtovr-N"
        uint32_t n = static_cast<uint32_t>(std::stoul(name.substr(6)));
        return {iq::IQ_ID_RTOVR_BASE + n, 7, false};
    };

    // ---- debug: dump merged UR/rtovr schedules (SIGDBG_MERGED=1) ----
    if (std::getenv("SIGDBG_MERGED")) {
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
            "SigmoidLsuMerged", inc_from, no_inc);
        files.push_back(std::move(f));
    }

    std::cout << "[SigLsu] merged 3-phase compute: body_total=" << body_total
              << " (p0=" << p0_body << " p1=" << p1_body << " p2=" << p2_body
              << ") steps=" << steps << " iq_files=" << files.size() << std::endl;

    return files;
}

// ---------------------------------------------------------------------------
// HBM 数据：bank1/bank4 常数 = fp32 位模式（复用 Exp fp32 流水线）；
// bank2 输入 x 与 bank7 输出 y = fp16 dest_low（1 word = 4 lane、每 lane 低
// 16 bit 是 fp16 值）。
// ---------------------------------------------------------------------------
void SigLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                 std::vector<uint8_t>& hbm_bytes) const {
    const uint16_t wc = desc_.inputs.at("input").word_count;

    // bulk 对齐布局：镜像只覆盖输入段（输出区由硬件覆写，不进 memory_init）。
    uint64_t total = 0;
    for (auto& kv : desc_.inputs) {
        total = std::max(total, input_gr_base(kv.first) +
                                    static_cast<uint64_t>(kv.second.word_count) * 16u);
    }
    hbm_bytes.assign(total, 0);

    std::mt19937 rng(seed + smc_id * 1000);
    // 按文档：x ~ U(-5, 3.3)（跑 sigmoid 的甜区），加几个确定边界
    std::uniform_real_distribution<float> dist(-5.0f, 3.3f);

    const uint32_t lanes = static_cast<uint32_t>(wc) * 4u;  // 每 word 4 elem
    std::vector<float> raw_x(lanes);
    // 前 8 lane 放确定性边界样例：0、±1、±4、饱和两侧
    const float fixed[8] = {0.0f, 1.0f, -1.0f, 4.0f, -4.0f, 8.0f, -8.0f, 2.0f};
    for (uint32_t i = 0; i < lanes; ++i) {
        raw_x[i] = (i < 8) ? fixed[i] : dist(rng);
    }

    // ---- bank2: x fp16 dest_low ----
    std::vector<uint8_t> x_bin;
    x_bin.reserve(static_cast<size_t>(wc) * 16u);
    for (uint32_t w = 0; w < wc; ++w) {
        uint16_t h[4];
        for (uint32_t l = 0; l < 4; ++l) {
            const float v = raw_x[w * 4 + l];
            h[l] = app::float32_to_float16(v);
        }
        append_destlow_word(x_bin, h[0], h[1], h[2], h[3]);
    }

    // ---- bank1: Remez 系数 c4..c0 fp32 broadcast ----
    // Phase1 复用 Exp 的 fp32 流水线（bias=127 / shift=23），Phase2 FPMUL/FPADD
    // 也是 fp32 语义 —— 常数必须按 fp32 位模式编码。
    // ⚠ 勿用 fp16 dest_low：fp16 位模式被 fp32 指令读作 ≈0 的次正规数，
    //   e^{-x} 全零 → denom≈0 → Newton 溢出 NaN（610 实测踩坑）。
    std::vector<uint8_t> coeff_bin;
    op::exp_math::append_coeff_words(coeff_bin, /*fp16=*/false);

    // ---- bank4: Exp fp32 常数表（SSOT: fill_preprocess_const_bank4 fp32 分支，
    // word0..13 = log2e, 127, 23, 0.5, 1.0, int1, int0, sqrt2, -, -,
    // -126.0, 127.0, +Inf, RN magic）+ sigmoid 覆写 @8=2.0 / @9=MAGIC / @14=-1.0 ----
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
    // word8: 2.0f（Exp 表中 Softmax 保留槽；sigmoid Phase2 Newton: x*(2 - d*x)）
    patch_broadcast32(8, f32_bits(2.0f));
    // word9: MAGIC 全 32 bit 0x7EF311C7；pack_intadd_sub_code 对 fp32 位模式
    // 做整数减 x0 = MAGIC - bits(denom)，不能只写低 16 bit。
    patch_broadcast32(9, kSigNewtonMagic);
    // word14: -1.0f（Phase0 x*(-1)；原 bank7@0 挪入 bank4，bank7 留给刷0+FP16 输出）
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
// Golden：对每个 lane 算 y = sigmoid(x)，写 fp16 dest_low
// ---------------------------------------------------------------------------
void SigLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    auto it = input_datas.find("input");
    if (it == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& x_bin = it->second;
    const uint32_t lanes = static_cast<uint32_t>(x_bin.size()) / 4u;
    golden_out.resize(static_cast<size_t>(lanes) * 4u);
    for (uint32_t i = 0; i < lanes; ++i) {
        // 解 dest_low：lane 低 16 bit 是 fp16 bits
        uint32_t lane_bits = 0;
        std::memcpy(&lane_bits, x_bin.data() + i * 4, 4);
        const uint16_t h = static_cast<uint16_t>(lane_bits & 0xFFFFu);
        const float x = app::float16_to_float32(h);
        // 复用 Exp 的 SSOT host_exp_f32（含 k≤-126→0 / k≥127→+Inf）；sigmoid = 1/(1+e^{-x})
        const float e = op::exp_math::host_exp_f32(-x);
        float y32;
        if (std::isinf(e) && e > 0.f) {
            y32 = 0.f;  // x << 0 → sigmoid→0
        } else {
            // 与 RTL 行为对齐：片上 Newton 迭代 kSigNewtonIters 次
            y32 = sig_newton_recip(1.0f + e, kSigNewtonIters);
        }
        const uint16_t y_h = app::float32_to_float16(y32);
        const uint32_t lane_out = pack_fp16_destlow(y_h);
        std::memcpy(golden_out.data() + i * 4, &lane_out, 4);
    }
}

} // namespace lsu
} // namespace aiacc

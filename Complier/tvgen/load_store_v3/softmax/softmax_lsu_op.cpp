#include "softmax_lsu_op.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

#include "../../app/fp16_utils.h"
#include "../../iq/iq_id_defs.h"
#include "../../iq/modules/fpadd_iq.h"
#include "../../iq/modules/fptofp_iq.h"
#include "../../iq/modules/logical_iq.h"
#include "../../op/exp/exp_decompose.h"
#include "../../op/exp/exp_iq_utils.h"
#include "../../op/softmax/softmax_golden.h"

namespace aiacc {
namespace lsu {

using op::exp_iq::SchedEntry;

namespace {

// ---- bank 布局契约（必须与 op/softmax 微码常量一致；op 侧为匿名命名空间私有） ----
constexpr uint8_t kBankCoeff = 1;    // exp Remez 系数 c4..c0；@[5..] exp scale scratch
constexpr uint8_t kBankRawX = 2;     // x fp16 destlow → upcast 后 fp32 x → maxsub 后 x'
constexpr uint8_t kBankExpOut = 3;   // e^x' → Phase2 后 y fp32
constexpr uint8_t kBankConst = 4;    // 常量表（20 words）
constexpr uint8_t kBankSum = 5;      // m / S 广播
constexpr uint8_t kBankScratch = 6;  // col-acc@0 / sum-acc@0 / Newton x_n@0、标量@20+
constexpr uint8_t kBankOut = 7;      // y fp16 dest_low 输出

constexpr uint16_t kBank4ConstWords = 20;   // 0..13 exp + @14 保留 + @15..18 掩码 + @19 -Inf
constexpr uint16_t kBank1CoeffWords = 5;

constexpr uint32_t kConstMaskBase = 15;  // == softmax_op.cpp kBankConstMaskBase（同步挪位）
constexpr uint32_t kConstNegInfAddr = 19;
constexpr uint32_t kConstIntZeroAddr = 6;  // int_zero 位模式 == +0.0f

// vv（host 预载 bank5）word 布局：== softmax_op.cpp kBankSumSumWord/kBankSumMaxWord
constexpr uint32_t kBank5SumWord = 0;  // S 四 lane 广播
constexpr uint32_t kBank5MaxWord = 1;  // m 四 lane 广播

// VIN/VOUT 直通（FPGA USE_RTOVR_SPARSE_MASK 唯一合法通路；全交叉仿真同码兼容）。
// 默认开启；SOFTMAX_VIN_VOUT=0 临时关回直连路由做调试对照（仿 EXP_VIN_VOUT）。
// streaming（W>128）的 ADDTREE 归约在稀疏掩码下无合法通路 → vv 仅作用于 legacy，
// 除非开 SM_SOFTMAX_RGROUP（行组模式，见下）。
bool softmax_vv_from_env() {
    if (const char* e = std::getenv("SOFTMAX_VIN_VOUT")) {
        return !(e[0] == '0' && e[1] == '\0');
    }
    return true;
}

// 行组模式（SM_SOFTMAX_RGROUP=1，streaming+vv 专用）：每 SMC 每 run 处理 4 行，
// dense word 的 4 个 fp32 lane 各承载一行（lane k = row k），全管线逐元素，
// 横向归约/广播彻底消失（v7 稀疏掩码下无任何 lane 跨界通路，ADDTREE8 死路）。
// I/O 布局随之改变：输入 bin 按"位置 p：4 行各 2 连续 elems"交织（golden 同序回包）。
bool softmax_rgroup_from_env() {
    if (const char* e = std::getenv("SM_SOFTMAX_RGROUP")) {
        return e[0] == '1' && e[1] == '\0';
    }
    return false;
}

// ---- 时序常量（与 sigmoid Phase0/终写同一套：UR settle=3，FPtoFP span=13，写@10）----
constexpr uint32_t kFpUrSettle = 3;    // == exp_iq::kUrReadToComputeIssue
constexpr uint32_t kFpOpSpan = 13;     // == exp_iq::kStageCycles
constexpr uint32_t kFpOpWrite = 10;    // == sigmoid kSigFptofpWrite
constexpr uint32_t kFpDrLat = 3;       // == exp_iq::kFpmulDrLatencyRtl（FPtoFP DR 同）
constexpr uint8_t kRtovrInDrFpToFpD = 6;  // == sigmoid_op.cpp 同名常量
constexpr uint32_t kSmxDefaultNewtonIters = 3u;

// fp16 dest_low：word = 4 fp32 槽，每槽低 16 bit 是 fp16 值，高 16 bit = 0。
inline uint32_t pack_fp16_destlow(uint16_t h) { return static_cast<uint32_t>(h); }

inline void append_destlow_word(std::vector<uint8_t>& bin, uint16_t h0, uint16_t h1,
                                uint16_t h2, uint16_t h3) {
    const uint32_t lanes[4] = {pack_fp16_destlow(h0), pack_fp16_destlow(h1),
                               pack_fp16_destlow(h2), pack_fp16_destlow(h3)};
    for (uint32_t v : lanes) {
        for (uint32_t b = 0; b < 4; ++b)
            bin.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFF));
    }
}

inline void append_sched(std::vector<SchedEntry>& s, uint32_t cyc, uint64_t code) {
    s.push_back({cyc, code});
}

inline void hold_rtovr(std::vector<SchedEntry>& s, uint32_t c0, uint32_t c1, uint8_t src) {
    const uint64_t code = op::exp_iq::rtovr_code(src);
    for (uint32_t t = c0; t < c1; ++t) append_sched(s, t, code);
}

// 简易通道容器（只覆盖 upcast/init/downcast/rgroup 归约用到的通道）
struct MiniSched {
    std::vector<SchedEntry> ur_r0;
    std::vector<SchedEntry> ur_r1;
    std::vector<SchedEntry> ur_w0;
    std::vector<SchedEntry> fptofp;
    std::vector<SchedEntry> fpadd;
    std::vector<SchedEntry> rtovr_5;
    std::vector<SchedEntry> rtovr_6;
    std::vector<SchedEntry> rtovr_7;
    std::vector<SchedEntry> rtovr_13;
    std::vector<SchedEntry> rtovr_35;
    // vv 扩展通道（downcast 清零用 LOGIC；捕获路由 14/15/16 + 使能流 68/69/70）
    std::vector<SchedEntry> logic;
    std::vector<SchedEntry> rtovr_11;
    std::vector<SchedEntry> rtovr_12;
    std::vector<SchedEntry> rtovr_14;
    std::vector<SchedEntry> rtovr_15;
    std::vector<SchedEntry> rtovr_16;
    std::vector<SchedEntry> vin0;
    std::vector<SchedEntry> vin1;
    std::vector<SchedEntry> vout0;
    bool use_vv{false};
    uint32_t body_cycles{0};
};

// vv 使能流：body 全程 0x3F（vld + smc_id_en=31 阈值），emitter 自动压 loops。
inline void fill_mini_vv_enable_streams(MiniSched& m) {
    for (uint32_t t = 0; t < m.body_cycles; ++t) {
        append_sched(m.vin0, t, op::exp_iq::kVinVoutEnableCode);
        append_sched(m.vin1, t, op::exp_iq::kVinVoutEnableCode);
        append_sched(m.vout0, t, op::exp_iq::kVinVoutEnableCode);
    }
}

inline void mini_to_iq_files(const MiniSched& m, uint32_t total_steps,
                             const char* tag,
                             std::vector<op::IqInstructionFile>& out) {
    auto add_iq = [&](const std::vector<SchedEntry>& sched, uint32_t iq_id,
                      const std::string& name, uint32_t code_bits, bool addr_inc) {
        if (sched.empty()) return;
        op::IqInstructionFile f;
        f.para_iq_id = iq_id;
        f.para_iq_name = name;
        f.para_width_bits = 41 + code_bits;
        f.para_data = op::exp_iq::emit_exp_embed_iq(sched, code_bits, addr_inc,
                                                    total_steps, m.body_cycles, tag);
        out.push_back(std::move(f));
    };
    add_iq(m.ur_r0, iq::IQ_ID_UR_RDATA_0, iq::IQ_NAME_UR_RDATA_0, 17, true);
    add_iq(m.ur_r1, iq::IQ_ID_UR_RDATA_1, iq::IQ_NAME_UR_RDATA_1, 17, false);
    add_iq(m.ur_w0, iq::IQ_ID_UR_WDATA_0, iq::IQ_NAME_UR_WDATA_0, 33, true);
    add_iq(m.fptofp, iq::IQ_ID_FP_TO_FP, iq::IQ_NAME_FP_TO_FP, 10, false);
    add_iq(m.fpadd, iq::IQ_ID_FPADD, iq::IQ_NAME_FPADD, 10, false);
    add_iq(m.rtovr_5, iq::IQ_ID_RTOVR_BASE + 5, "rtovr-5", 7, false);
    add_iq(m.rtovr_6, iq::IQ_ID_RTOVR_BASE + 6, "rtovr-6", 7, false);
    add_iq(m.rtovr_7, iq::IQ_ID_RTOVR_BASE + 7, "rtovr-7", 7, false);
    add_iq(m.rtovr_13, iq::IQ_ID_RTOVR_BASE + 13, "rtovr-13", 7, false);
    add_iq(m.rtovr_35, iq::IQ_ID_RTOVR_BASE + 35, "rtovr-35", 7, false);
    if (m.use_vv) {
        add_iq(m.logic, iq::IQ_ID_LOGIC, iq::IQ_NAME_LOGIC, 11, false);
        add_iq(m.rtovr_11, iq::IQ_ID_RTOVR_BASE + 11, "rtovr-11", 7, false);
        add_iq(m.rtovr_12, iq::IQ_ID_RTOVR_BASE + 12, "rtovr-12", 7, false);
        add_iq(m.rtovr_14, iq::IQ_ID_RTOVR_BASE + 14, "rtovr-14", 7, false);
        add_iq(m.rtovr_15, iq::IQ_ID_RTOVR_BASE + 15, "rtovr-15", 7, false);
        add_iq(m.rtovr_16, iq::IQ_ID_RTOVR_BASE + 16, "rtovr-16", 7, false);
        add_iq(m.vin0, iq::IQ_ID_VIN0, "68_vin0", 7, false);
        add_iq(m.vin1, iq::IQ_ID_VIN1, "69_vin1", 7, false);
        add_iq(m.vout0, iq::IQ_ID_VOUT0, "70_vout0", 7, false);
    }
}

// ---- streaming（dense 8×fp16/word）专用：flat-unroll（EMBED inc 只能 +1/step，
// ---- dense word 每拍 2 写地址 +2 表达不了）→ 地址全部烘焙进 body，steps=1。
// flat 尾 run 不打 embed_end：smi_iq_iic 的外层循环检查会读到本通道此前 embed=2
// 程序残留的 levN_loop（embed=0 指令已把 cnt 清零）→ 误判"外层未结束"而把整段
// body 经 EXE_ARRAY_INST 重放（ur_w0 双写 bank7 的根因）。flat 无外层循环，
// 终止由末尾 jump 指令承担。
inline void flat_to_iq_files(const MiniSched& m, const char* tag,
                             std::vector<op::IqInstructionFile>& out) {
    auto add_iq = [&](const std::vector<SchedEntry>& sched, uint32_t iq_id,
                      const std::string& name, uint32_t code_bits) {
        if (sched.empty()) return;
        op::IqInstructionFile f;
        f.para_iq_id = iq_id;
        f.para_iq_name = name;
        f.para_width_bits = 41 + code_bits;
        f.para_data = op::exp_iq::emit_exp_embed_iq(sched, code_bits, false, 1u,
                                                    m.body_cycles, tag, 0u,
                                                    nullptr, true);
        out.push_back(std::move(f));
    };
    add_iq(m.ur_r0, iq::IQ_ID_UR_RDATA_0, iq::IQ_NAME_UR_RDATA_0, 17);
    add_iq(m.ur_r1, iq::IQ_ID_UR_RDATA_1, iq::IQ_NAME_UR_RDATA_1, 17);
    add_iq(m.ur_w0, iq::IQ_ID_UR_WDATA_0, iq::IQ_NAME_UR_WDATA_0, 33);
    add_iq(m.fptofp, iq::IQ_ID_FP_TO_FP, iq::IQ_NAME_FP_TO_FP, 10);
    add_iq(m.fpadd, iq::IQ_ID_FPADD, iq::IQ_NAME_FPADD, 10);
    add_iq(m.rtovr_5, iq::IQ_ID_RTOVR_BASE + 5, "rtovr-5", 7);
    add_iq(m.rtovr_6, iq::IQ_ID_RTOVR_BASE + 6, "rtovr-6", 7);
    add_iq(m.rtovr_7, iq::IQ_ID_RTOVR_BASE + 7, "rtovr-7", 7);
    add_iq(m.rtovr_13, iq::IQ_ID_RTOVR_BASE + 13, "rtovr-13", 7);
    add_iq(m.rtovr_35, iq::IQ_ID_RTOVR_BASE + 35, "rtovr-35", 7);
    if (m.use_vv) {
        add_iq(m.logic, iq::IQ_ID_LOGIC, iq::IQ_NAME_LOGIC, 11);
        add_iq(m.rtovr_11, iq::IQ_ID_RTOVR_BASE + 11, "rtovr-11", 7);
        add_iq(m.rtovr_12, iq::IQ_ID_RTOVR_BASE + 12, "rtovr-12", 7);
        add_iq(m.rtovr_14, iq::IQ_ID_RTOVR_BASE + 14, "rtovr-14", 7);
        add_iq(m.rtovr_15, iq::IQ_ID_RTOVR_BASE + 15, "rtovr-15", 7);
        add_iq(m.rtovr_16, iq::IQ_ID_RTOVR_BASE + 16, "rtovr-16", 7);
        add_iq(m.vin0, iq::IQ_ID_VIN0, "68_vin0", 7);
        add_iq(m.vin1, iq::IQ_ID_VIN1, "69_vin1", 7);
        add_iq(m.vout0, iq::IQ_ID_VOUT0, "70_vout0", 7);
    }
}

// ---- streaming upcast：段内 16 dense words（bank7@seg_base..+15，8×fp16）→
// bank2@0..31（32 fp32 words）。每 dense word 两次 FPtoFP（src_low/src_high，
// 各自独立 read bank7 同地址）+ 2 写；块间距 15 拍 = legacy 单转换已验证节奏。
inline MiniSched build_upcast_dense_sched(uint8_t smc_id_en, uint32_t seg_dense_base) {
    MiniSched m;
    iq::FpToFpCru up[2];
    for (auto& u : up) {
        u.para_inst_valid = true;
        u.para_src_is_32b = false;   // FP16
        u.para_dst_is_32b = true;    // → FP32
        u.para_dst_high = false;
    }
    up[0].para_src_high = false;     // src_low  → elems 0..3
    up[1].para_src_high = true;      // src_high → elems 4..7
    uint64_t code[2];
    for (int h = 0; h < 2; ++h)
        code[h] = (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(up[h])) |
                   (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    constexpr uint32_t kBlk = kFpOpSpan + 2u;   // 15：单 FPtoFP 块拍距（legacy body）
    for (uint32_t w = 0; w < 16; ++w) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t k = w * 2u + half;    // 目标 bank2 word
            const uint32_t t = kBlk * k;
            append_sched(m.ur_r0, t, op::exp_iq::ur_read_code(kBankOut, seg_dense_base + w,
                                                              smc_id_en));
            hold_rtovr(m.rtovr_7, t, t + kFpOpSpan, op::exp_iq::kRtovrInUrRdata0);
            append_sched(m.fptofp, t + kFpUrSettle, code[half]);
            hold_rtovr(m.rtovr_35, t + kFpUrSettle + kFpDrLat, t + kFpOpSpan,
                       kRtovrInDrFpToFpD);
            append_sched(m.ur_w0, t + kFpOpWrite,
                         op::exp_iq::ur_write_code(kBankRawX, k, smc_id_en));
        }
    }
    m.body_cycles = kBlk * 32u;   // 480
    return m;
}

// ---- streaming downcast：bank3@0..31（fp32）→ bank7@seg_base 段 16 dense words。
// 每 dense word：FPtoFP#1 dest_low（输出寄存低半，不写）→ FPtoFP#2 dest_high
// （与 output_data_r 低半拼 dense 8×fp16）→ 整字写 wbe=0xFFFF。#1/#2 间隔 15 拍，
// 保证 output_data_r 已含 #1 结果且不被覆盖（fptofp_array.v Stage2 reg 语义）。
inline MiniSched build_downcast_dense_sched(uint8_t smc_id_en, uint8_t src_bank,
                                            uint32_t seg_dense_base) {
    MiniSched m;
    iq::FpToFpCru cvt[2];
    for (auto& c : cvt) {
        c.para_inst_valid = true;
        c.para_src_is_32b = true;    // FP32
        c.para_dst_is_32b = false;   // → FP16
        c.para_src_high = false;
    }
    cvt[0].para_dst_high = false;    // dest_low → 输出寄存低半
    cvt[1].para_dst_high = true;     // dest_high → 拼低半成 dense
    uint64_t code[2];
    for (int h = 0; h < 2; ++h)
        code[h] = (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(cvt[h])) |
                   (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    constexpr uint32_t kSpan = 15u;    // #1 issue 后 output_data_r 更新间隔
    constexpr uint32_t kWord = 27u;    // 每 dense word 周期（见下时间线）
    for (uint32_t w = 0; w < 16; ++w) {
        const uint32_t t = kWord * w;
        // #1 dest_low：读 fp32 word 2w
        append_sched(m.ur_r0, t, op::exp_iq::ur_read_code(src_bank, 2u * w, smc_id_en));
        hold_rtovr(m.rtovr_7, t, t + kFpOpSpan, op::exp_iq::kRtovrInUrRdata0);
        append_sched(m.fptofp, t + kFpUrSettle, code[0]);
        // #2 dest_high：读 fp32 word 2w+1（issue 前 3 拍读到；output_data_r 已在
        // t+kFpOpSpan 前含 #1 低半）
        append_sched(m.ur_r0, t + kSpan, op::exp_iq::ur_read_code(src_bank, 2u * w + 1u,
                                                                  smc_id_en));
        hold_rtovr(m.rtovr_7, t + kSpan, t + kSpan + kFpOpSpan,
                   op::exp_iq::kRtovrInUrRdata0);
        append_sched(m.fptofp, t + kSpan + kFpUrSettle, code[1]);
        // issue#2 = t+18 → dr = t+21；写@issue+7 = t+25（覆盖 hold [t+21, t+26)）
        hold_rtovr(m.rtovr_35, t + kSpan + kFpUrSettle + kFpDrLat,
                   t + kSpan + kFpOpWrite + 1u, kRtovrInDrFpToFpD);
        append_sched(m.ur_w0, t + kSpan + kFpOpWrite,
                     op::exp_iq::ur_write_code(kBankOut, seg_dense_base + w, smc_id_en));
    }
    m.body_cycles = kWord * 16u;   // 432
    return m;
}

// ===========================================================================
// rgroup（SM_SOFTMAX_RGROUP=1）vv 专用 builder：lane k = row k，全逐元素。
// vv 时序模板（maxsub 已验证）：读@S → VIN 捕获@S+1 → 发射@S+4 → DR@S+7
//（LOGIC 延迟2 → DR@S+6）→ VOUT0 捕获@S+8 → 写@S+11（LOGIC → 捕获@S+7 写@S+10）。
// ===========================================================================

inline uint64_t rg_fpadd_code(uint8_t smc_id_en, bool update_status, bool is_sub) {
    iq::FpAddCru a{};
    a.para_inst_valid = true;
    a.para_src_precision_32b = true;
    a.para_dst_precision_32b = true;
    a.para_update_status = update_status;
    a.para_is_sub = is_sub;
    return (static_cast<uint64_t>(iq::FpAddIq::pack_cru_fpadd(a)) |
            (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));
}

inline uint64_t rg_logic_code(uint8_t smc_id_en, iq::LogicalOp op) {
    iq::LogicalCru l{};
    l.para_inst_valid = true;
    l.para_precision_32b = true;
    l.para_opcode = op;
    l.para_smc_id_en = smc_id_en;
    return iq::LogicalIq::pack_cru_logical(l);
}

// ---- rgroup upcast vv：bank7 dense 段（16 words，4行×32位置）→ bank2@0..31 fp32。
// 每 dense word 两次 FPtoFP（src_low/src_high 各一次，独立读同地址）；vv 经 VIN0。
inline MiniSched build_rg_upcast_vv(uint8_t smc_id_en, uint32_t seg_dense_base) {
    MiniSched m;
    m.use_vv = true;
    iq::FpToFpCru up[2];
    for (auto& u : up) {
        u.para_inst_valid = true;
        u.para_src_is_32b = false;   // FP16
        u.para_dst_is_32b = true;    // → FP32
        u.para_dst_high = false;
    }
    up[0].para_src_high = false;     // src_low  → 位置 2j（4 行）
    up[1].para_src_high = true;      // src_high → 位置 2j+1
    uint64_t code[2];
    for (int h = 0; h < 2; ++h)
        code[h] = (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(up[h])) |
                   (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    constexpr uint32_t kBlk = 15u;
    for (uint32_t w = 0; w < 16; ++w) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t k = w * 2u + half;
            const uint32_t t = kBlk * k;
            append_sched(m.ur_r0, t, op::exp_iq::ur_read_code(kBankOut, seg_dense_base + w,
                                                              smc_id_en));
            append_sched(m.rtovr_14, t + 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));
            hold_rtovr(m.rtovr_7, t, t + 5, op::exp_iq::kRtovrInDrVin0D);
            append_sched(m.fptofp, t + 4, code[half]);
            append_sched(m.rtovr_16, t + 9, op::exp_iq::rtovr_code(kRtovrInDrFpToFpD));
            hold_rtovr(m.rtovr_35, t + 9, t + 12, op::exp_iq::kRtovrInDrVout0D);
            append_sched(m.ur_w0, t + 12,
                         op::exp_iq::ur_write_code(kBankRawX, k, smc_id_en));
        }
    }
    m.body_cycles = kBlk * 32u;   // 480
    fill_mini_vv_enable_streams(m);
    return m;
}

// ---- rgroup downcast vv：bank3@0..31 fp32 → bank7 dense 段（dest_low+dest_high
// 拼字，时序同非 vv 版：#1 dest_low 只进 output_data_r，#2 dest_high 拼低半整写）。
inline MiniSched build_rg_downcast_vv(uint8_t smc_id_en, uint8_t src_bank,
                                      uint32_t seg_dense_base) {
    MiniSched m;
    m.use_vv = true;
    iq::FpToFpCru cvt[2];
    for (auto& c : cvt) {
        c.para_inst_valid = true;
        c.para_src_is_32b = true;    // FP32
        c.para_dst_is_32b = false;   // → FP16
        c.para_src_high = false;
    }
    cvt[0].para_dst_high = false;    // dest_low → 输出寄存低半
    cvt[1].para_dst_high = true;     // dest_high → 拼低半成 dense
    uint64_t code[2];
    for (int h = 0; h < 2; ++h)
        code[h] = (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(cvt[h])) |
                   (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    constexpr uint32_t kWord = 30u;   // vv 写@t+27，放宽到 30 隔开下一 word
    for (uint32_t w = 0; w < 16; ++w) {
        const uint32_t t = kWord * w;
        // #1 dest_low：读 fp32 word 2w（不写，驻留 output_data_r 低半）
        append_sched(m.ur_r0, t, op::exp_iq::ur_read_code(src_bank, 2u * w, smc_id_en));
        append_sched(m.rtovr_14, t + 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));
        hold_rtovr(m.rtovr_7, t, t + 5, op::exp_iq::kRtovrInDrVin0D);
        append_sched(m.fptofp, t + 4, code[0]);
        // #2 dest_high：读 fp32 word 2w+1
        append_sched(m.ur_r0, t + 15, op::exp_iq::ur_read_code(src_bank, 2u * w + 1u,
                                                               smc_id_en));
        append_sched(m.rtovr_14, t + 16, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));
        hold_rtovr(m.rtovr_7, t + 15, t + 20, op::exp_iq::kRtovrInDrVin0D);
        append_sched(m.fptofp, t + 19, code[1]);
        append_sched(m.rtovr_16, t + 24, op::exp_iq::rtovr_code(kRtovrInDrFpToFpD));
        hold_rtovr(m.rtovr_35, t + 24, t + 27, op::exp_iq::kRtovrInDrVout0D);
        append_sched(m.ur_w0, t + 27,
                     op::exp_iq::ur_write_code(kBankOut, seg_dense_base + w, smc_id_en));
    }
    m.body_cycles = kWord * 16u;   // 480
    fill_mini_vv_enable_streams(m);
    return m;
}

// ---- rgroup max 归约 vv：bank2@0..31 逐 word SELECT_GREAT 折叠进 bank6@0 acc
//（lane k = row k 的当前最大；VIN0=word、VIN1=acc；FPADD check 出状态给 LOGIC_ST）。
// LOGIC@t+7 也要消费 VIN_D → 5/6 口保持到 t+8；acc 写@t+13 → 下一读@t+17（间隔 4 拍）。
inline MiniSched build_rg_maxreduce_vv(uint8_t smc_id_en) {
    MiniSched m;
    m.use_vv = true;
    const uint64_t fpadd_check = rg_fpadd_code(smc_id_en, /*update_status=*/true,
                                               /*is_sub=*/true);
    const uint64_t logic_sel_great =
        rg_logic_code(smc_id_en, iq::LogicalOp::SELECT_GREAT);

    constexpr uint32_t kBlk = 17u;
    for (uint32_t wi = 0; wi < 32; ++wi) {
        const uint32_t t = kBlk * wi;
        append_sched(m.ur_r0, t, op::exp_iq::ur_read_code(kBankRawX, wi, smc_id_en));
        append_sched(m.ur_r1, t, op::exp_iq::ur_read_code(kBankScratch, 0, smc_id_en));
        append_sched(m.rtovr_14, t + 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));
        append_sched(m.rtovr_15, t + 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0 + 1));
        hold_rtovr(m.rtovr_5, t, t + 8, op::exp_iq::kRtovrInDrVin1D);   // acc → S0（LOGIC@t+7 仍消费）
        hold_rtovr(m.rtovr_6, t, t + 8, op::exp_iq::kRtovrInDrVin0D);   // word → S1
        append_sched(m.fpadd, t + 4, fpadd_check);                      // ST@t+7
        // LOGIC SELECT_GREAT@t+7：S0=acc、S1=word、ST=FPADD_ST；DR@t+9
        hold_rtovr(m.rtovr_11, t + 7, t + 13, op::exp_iq::kRtovrInDrVin1D);
        hold_rtovr(m.rtovr_12, t + 7, t + 13, op::exp_iq::kRtovrInDrVin0D);
        hold_rtovr(m.rtovr_13, t + 7, t + 13, op::exp_iq::kRtovrInDrFpAddSt);
        append_sched(m.logic, t + 7, logic_sel_great);
        append_sched(m.rtovr_16, t + 10, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInDrLogicD));
        hold_rtovr(m.rtovr_35, t + 10, t + 13, op::exp_iq::kRtovrInDrVout0D);
        append_sched(m.ur_w0, t + 13, op::exp_iq::ur_write_code(kBankScratch, 0, smc_id_en));
    }
    m.body_cycles = kBlk * 32u;   // 544
    fill_mini_vv_enable_streams(m);
    return m;
}

// ---- rgroup sum 归约 vv：bank3@0..31 逐 word FPADD 折叠进 bank6@0 acc
//（替代 ADDTREE8 死路；纯逐元素，VIN0=e、VIN1=acc，序=word 升序 = 位置升序）。
inline MiniSched build_rg_sumreduce_vv(uint8_t smc_id_en) {
    MiniSched m;
    m.use_vv = true;
    const uint64_t fpadd_add = rg_fpadd_code(smc_id_en, /*update_status=*/false,
                                             /*is_sub=*/false);

    constexpr uint32_t kBlk = 15u;
    for (uint32_t wi = 0; wi < 32; ++wi) {
        const uint32_t t = kBlk * wi;
        append_sched(m.ur_r0, t, op::exp_iq::ur_read_code(kBankExpOut, wi, smc_id_en));
        append_sched(m.ur_r1, t, op::exp_iq::ur_read_code(kBankScratch, 0, smc_id_en));
        append_sched(m.rtovr_14, t + 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));
        append_sched(m.rtovr_15, t + 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0 + 1));
        hold_rtovr(m.rtovr_5, t, t + 5, op::exp_iq::kRtovrInDrVin1D);   // acc → S0
        hold_rtovr(m.rtovr_6, t, t + 5, op::exp_iq::kRtovrInDrVin0D);   // e → S1
        append_sched(m.fpadd, t + 4, fpadd_add);                        // DR@t+7
        append_sched(m.rtovr_16, t + 8, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInDrFpAddD));
        hold_rtovr(m.rtovr_35, t + 8, t + 11, op::exp_iq::kRtovrInDrVout0D);
        append_sched(m.ur_w0, t + 11, op::exp_iq::ur_write_code(kBankScratch, 0, smc_id_en));
    }
    m.body_cycles = kBlk * 32u;   // 480
    fill_mini_vv_enable_streams(m);
    return m;
}

// ---- rgroup init/copy vv：LOGIC COPY 直通（bank4 const / bank6 acc → 目标）。
// v7 稀疏掩码下 wdata 只接 VOUT0_D，UR rdata 直连写是非法路由，必须过一遍计算单元。
inline MiniSched build_rg_copy_vv(uint8_t smc_id_en, uint8_t src_bank, uint32_t src_addr,
                                  uint8_t dst_bank, uint32_t dst_addr, uint32_t body = 12u) {
    MiniSched m;
    m.use_vv = true;
    const uint64_t logic_copy = rg_logic_code(smc_id_en, iq::LogicalOp::COPY);
    append_sched(m.ur_r0, 0, op::exp_iq::ur_read_code(src_bank, src_addr, smc_id_en));
    append_sched(m.rtovr_14, 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));
    hold_rtovr(m.rtovr_11, 0, 5, op::exp_iq::kRtovrInDrVin0D);
    hold_rtovr(m.rtovr_12, 0, 5, op::exp_iq::kRtovrInDrVin0D);
    append_sched(m.logic, 4, logic_copy);                            // DR@6
    append_sched(m.rtovr_16, 7, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInDrLogicD));
    hold_rtovr(m.rtovr_35, 7, 10, op::exp_iq::kRtovrInDrVout0D);
    append_sched(m.ur_w0, 10, op::exp_iq::ur_write_code(dst_bank, dst_addr, smc_id_en));
    m.body_cycles = body;
    fill_mini_vv_enable_streams(m);
    return m;
}

// ---- stage_1: upcast fp16(bank2 dest_low) → fp32(bank2 in-place) ----
inline MiniSched build_upcast_sched(uint8_t smc_id_en) {
    MiniSched m;
    iq::FpToFpCru up{};
    up.para_inst_valid = true;
    up.para_src_is_32b = false;   // FP16
    up.para_dst_is_32b = true;    // → FP32
    up.para_src_high = false;     // src_low（dest_low 打包）
    up.para_dst_high = false;
    const uint64_t up_code =
        (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(up)) |
         (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    append_sched(m.ur_r0, 0, op::exp_iq::ur_read_code(kBankRawX, 0, smc_id_en));
    hold_rtovr(m.rtovr_7, 0, kFpOpSpan, op::exp_iq::kRtovrInUrRdata0);
    append_sched(m.fptofp, kFpUrSettle, up_code);
    hold_rtovr(m.rtovr_35, kFpUrSettle + kFpDrLat, kFpOpSpan, kRtovrInDrFpToFpD);
    append_sched(m.ur_w0, kFpOpWrite,
                 op::exp_iq::ur_write_code(kBankRawX, 0, smc_id_en));
    m.body_cycles = kFpOpSpan + 2;
    return m;
}

// ---- stage_2/6: 读 bank4@const_addr（全 lane 同值）整字写 bank6@0 ----
// stage_2: @19=-Inf（max acc）；stage_6: @6=+0.0（sum acc 清零）。
inline MiniSched build_init_acc_sched(uint32_t const_addr, uint8_t smc_id_en) {
    MiniSched m;
    append_sched(m.ur_r1, 0, op::exp_iq::ur_read_code(kBankConst, const_addr, smc_id_en));
    hold_rtovr(m.rtovr_35, 0, 4, op::exp_iq::kRtovrInUrRdata0 + 1);
    append_sched(m.ur_w0, 3, op::exp_iq::ur_write_code(kBankScratch, 0, smc_id_en));
    m.body_cycles = 8;
    return m;
}

// ---- stage_9: 逐 word 清零 bank7@w → FPtoFP fp32→fp16 dest_low（wbe=0x3333） ----
// fptofp_array.v dest_low 语义：D 线高16位 = output_data_r 寄存器残留，
// 故终写只开每 lane 低 2 字节；高16位靠本相前置整字清 0 备好。
inline MiniSched build_downcast_sched(uint8_t smc_id_en) {
    static constexpr uint16_t kWbeLow16 = 0x3333u;
    MiniSched m;
    iq::FpToFpCru cvt{};
    cvt.para_inst_valid = true;
    cvt.para_src_is_32b = true;
    cvt.para_dst_is_32b = false;   // → FP16
    cvt.para_src_high = false;
    cvt.para_dst_high = false;     // dest_low
    const uint64_t down_code =
        (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(cvt)) |
         (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    // 0) 整字清 0（bank4@6 = +0.0f；r1 固定地址）
    append_sched(m.ur_r1, 0, op::exp_iq::ur_read_code(kBankConst, kConstIntZeroAddr, smc_id_en));
    hold_rtovr(m.rtovr_35, 0, 4, op::exp_iq::kRtovrInUrRdata0 + 1);
    append_sched(m.ur_w0, 3, op::exp_iq::ur_write_code(kBankOut, 0, smc_id_en));
    // 1) FPtoFP dcast（bank3 y fp32 → bank7 fp16 dest_low，低 2 字节/lane）
    const uint32_t S = 8;
    append_sched(m.ur_r0, S, op::exp_iq::ur_read_code(kBankExpOut, 0, smc_id_en));
    hold_rtovr(m.rtovr_7, S, S + kFpOpSpan, op::exp_iq::kRtovrInUrRdata0);
    append_sched(m.fptofp, S + kFpUrSettle, down_code);
    hold_rtovr(m.rtovr_35, S + kFpUrSettle + kFpDrLat, S + kFpOpSpan, kRtovrInDrFpToFpD);
    append_sched(m.ur_w0, S + kFpOpWrite,
                 op::exp_iq::ur_write_code(kBankOut, 0, smc_id_en, kWbeLow16));
    m.body_cycles = S + kFpOpSpan + 2;   // 23
    return m;
}

// ---- upcast vv：x→VIN0 → FPtoFP → VOUT0 → bank2 in-place ----
// 时序（exp 实测模型）：UR 读@0、VIN 捕获@1（=读+1）、FPtoFP@4（=捕获+3）、
// DR 粘滞捕获@9（=发射+5，覆盖 FPTOFP 延迟上界）、写@12（=捕获+3）。
inline MiniSched build_upcast_sched_vv(uint8_t smc_id_en) {
    MiniSched m;
    m.use_vv = true;
    iq::FpToFpCru up{};
    up.para_inst_valid = true;
    up.para_src_is_32b = false;   // FP16
    up.para_dst_is_32b = true;    // → FP32
    up.para_src_high = false;     // src_low（dest_low 打包）
    up.para_dst_high = false;
    const uint64_t up_code =
        (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(up)) |
         (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    append_sched(m.ur_r0, 0, op::exp_iq::ur_read_code(kBankRawX, 0, smc_id_en));
    append_sched(m.rtovr_14, 1, op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));  // VIN0 ← x
    hold_rtovr(m.rtovr_7, 0, 5, op::exp_iq::kRtovrInDrVin0D);
    append_sched(m.fptofp, 4, up_code);
    append_sched(m.rtovr_16, 9, op::exp_iq::rtovr_code(kRtovrInDrFpToFpD));  // VOUT0 ← fp32 x
    hold_rtovr(m.rtovr_35, 9, 12, op::exp_iq::kRtovrInDrVout0D);
    append_sched(m.ur_w0, 12, op::exp_iq::ur_write_code(kBankRawX, 0, smc_id_en));
    m.body_cycles = 15;
    fill_mini_vv_enable_streams(m);
    return m;
}

// ---- downcast vv：0) bank4@6(+0.0)→VIN0 → LOGIC OR(x,x) → VOUT0 → bank7 整字清；
// ---- 1) FPtoFP fp32→fp16 dest_low（wbe=0x3333，高16位靠 part0 清 0 备好）。
// LOGIC 清零替代原 UR 直拷（稀疏掩码下 UR_RDATA 到不了 UVR wdata）；
// part0 写@11，part1 S=13：发射@S+4、DR 捕获@S+9、写@S+12，body=28。
inline MiniSched build_downcast_sched_vv(uint8_t smc_id_en) {
    static constexpr uint16_t kWbeLow16 = 0x3333u;
    MiniSched m;
    m.use_vv = true;
    iq::FpToFpCru cvt{};
    cvt.para_inst_valid = true;
    cvt.para_src_is_32b = true;
    cvt.para_dst_is_32b = false;   // → FP16
    cvt.para_src_high = false;
    cvt.para_dst_high = false;     // dest_low
    const uint64_t down_code =
        (static_cast<uint64_t>(iq::FpToFpIq::pack_cru_fptofp(cvt)) |
         (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 5));

    iq::LogicalCru lor{};
    lor.para_inst_valid = true;
    lor.para_precision_32b = true;
    lor.para_opcode = iq::LogicalOp::OR;   // OR(x,x)=x 直通
    lor.para_smc_id_en = smc_id_en;
    const uint64_t or_code = iq::LogicalIq::pack_cru_logical(lor);

    // 0) 整字清 0（VIN0 捕获@1、LOGIC@4、DR@6、VOUT0 捕获@8、写@11）
    append_sched(m.ur_r1, 0, op::exp_iq::ur_read_code(kBankConst, kConstIntZeroAddr, smc_id_en));
    append_sched(m.rtovr_14, 1,
                 op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0 + 1));  // VIN0 ← +0.0
    hold_rtovr(m.rtovr_11, 0, 5, op::exp_iq::kRtovrInDrVin0D);   // LOGIC_S0
    hold_rtovr(m.rtovr_12, 0, 5, op::exp_iq::kRtovrInDrVin0D);   // LOGIC_S1
    append_sched(m.logic, 4, or_code);
    append_sched(m.rtovr_16, 8,
                 op::exp_iq::rtovr_code(op::exp_iq::kRtovrInDrLogicD));  // VOUT0 ← 0
    hold_rtovr(m.rtovr_35, 8, 11, op::exp_iq::kRtovrInDrVout0D);
    append_sched(m.ur_w0, 11, op::exp_iq::ur_write_code(kBankOut, 0, smc_id_en));
    // 1) FPtoFP dcast（bank3 y fp32 → bank7 fp16 dest_low，低 2 字节/lane）
    const uint32_t S = 13;
    append_sched(m.ur_r0, S, op::exp_iq::ur_read_code(kBankExpOut, 0, smc_id_en));
    append_sched(m.rtovr_14, S + 1,
                 op::exp_iq::rtovr_code(op::exp_iq::kRtovrInUrRdata0));  // VIN0 ← y
    hold_rtovr(m.rtovr_7, S, S + 5, op::exp_iq::kRtovrInDrVin0D);
    append_sched(m.fptofp, S + 4, down_code);
    append_sched(m.rtovr_16, S + 9, op::exp_iq::rtovr_code(kRtovrInDrFpToFpD));
    hold_rtovr(m.rtovr_35, S + 9, S + 12, op::exp_iq::kRtovrInDrVout0D);
    append_sched(m.ur_w0, S + 12,
                 op::exp_iq::ur_write_code(kBankOut, 0, smc_id_en, kWbeLow16));
    m.body_cycles = S + 15;   // 28
    fill_mini_vv_enable_streams(m);
    return m;
}

uint32_t lsu_w_elems_from_env() {
    uint32_t w = 16;   // 默认 W=16 elems（4 words）起步
    if (const char* e = std::getenv("LSU_W")) {
        const int v = std::atoi(e);
        if (v > 0) w = static_cast<uint32_t>(v);
    }
    if (w % 4u != 0u) w = ((w + 3u) / 4u) * 4u;
    if (w < 4u) w = 4u;
    // 无 128 上限：w>128 走 streaming dense 分支（见 smx_stream_info_from_env）
    return w;
}

// 布局档位：
//   legacy    w<=128：fp16 dest_low 整行（words=w/4，单段一次过）
//   streaming w>128 ：dense 8×fp16/word 常驻 bank7，按 128-elem 子段（16 dense words）流式三遍
//   rgroup（SM_SOFTMAX_RGROUP=1，streaming+vv）：lane k = row k，seg 覆盖 4 行 × 32 位置
struct SmxStreamInfo {
    bool streaming{false};
    bool rgroup{false};        // 行组模式：4 行/lane，横向归约/广播彻底消失
    uint32_t w_elems{0};       // 请求行宽（已 ceil 4）
    uint32_t padded_words{0};  // desc/load/store/golden 的 UR/HBM words（streaming 含 pad 段）
    uint32_t segs{1};          // 子段数（streaming = padded_words/16）
};
SmxStreamInfo smx_stream_info_from_env() {
    SmxStreamInfo info;
    info.w_elems = lsu_w_elems_from_env();
    if (info.w_elems <= 128u) {
        info.padded_words = info.w_elems / 4u;
        return info;
    }
    info.streaming = true;
    info.rgroup = softmax_rgroup_from_env();
    if (info.rgroup) {
        // 行组：seg = 16 dense words = 4 行 × 32 位置（每 word 每行 2 连续位置）
        info.segs = (info.w_elems + 31u) / 32u;
    } else {
        info.segs = (info.w_elems + 127u) / 128u;
    }
    info.padded_words = info.segs * 16u;   // segs×16 dense words
    return info;
}

// fp16 dense（8×fp16/word，streaming 布局）：128bit = [lane0: e0|e4, lane1: e1|e5,
// lane2: e2|e6, lane3: e3|e7]。低16=前半 4 elems，高16=后半 4 elems；upcast 的
// src_low/src_high 两拍把 8 elems 还原成 2 个连续 fp32 word。
inline void append_dense_word(std::vector<uint8_t>& bin, const uint16_t h[8]) {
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

inline void read_dense_word(const uint8_t* p, uint16_t h[8]) {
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

}  // namespace

LsuComputeDesc SoftmaxLsuOp::default_compute_desc() {
    const SmxStreamInfo info = smx_stream_info_from_env();
    const uint16_t words = static_cast<uint16_t>(info.padded_words);
    LsuComputeDesc d;
    // std::map 按 key 字典序排 HBM 段：coeff -> input -> other -> store。
    d.inputs["coeff"] = {kBankCoeff, 0, kBank1CoeffWords};   // exp 系数 c4..c0
    if (info.streaming) {
        // x dense 常驻 bank7@0..(words-1)；op 微码不碰 bank7 → y 原位覆写段区，
        // store 从同一 bank7 搬出（load/store 同 words 同 bank）。
        d.inputs["input"] = {kBankOut, 0, words};            // x fp16 dense（8/word）
        d.inputs["other"] = {kBankConst, 0, kBank4ConstWords};
        d.output = {kBankOut, 0, words};                     // y fp16 dense
    } else {
        d.inputs["input"] = {kBankRawX, 0, words};           // x fp16 dest_low
        d.inputs["other"] = {kBankConst, 0, kBank4ConstWords};   // 常量表 20 words
        if (softmax_vv_from_env()) {
            // vv：host 预载 bank5（@0=S 广播、@1=m 广播），片上免 max/sum 归约
            // （ADDTREE8 在 FPGA 稀疏掩码下只接 ADDTREE5←fp16 链，fp32 横向归约不可达）。
            // key "sum" 字典序在 coeff/input/other 之后 → 既有段偏移不动。
            d.inputs["sum"] = {kBankSum, 0, 2};
        }
        d.output = {kBankOut, 0, words};                     // y fp16 dest_low
    }
    d.num_smc = 8;
    d.smc_id_en = 7;                                         // SMC0..7 同微码
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

// ---------------------------------------------------------------------------
// 9 个 compute stage 的 IQ 文件组
// ---------------------------------------------------------------------------
std::vector<SoftmaxLsuOp::StageGroup> SoftmaxLsuOp::generate_compute_stage_groups() const {
    const uint32_t words = desc_.output.word_count;
    const uint32_t w_elems = words * 4u;

    // 预览请求：微码与数值无关，仅 compute_stable_fp32 预览日志用真值。
    app::AppOperatorRequest req;
    req.para_operator = "Softmax";
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1;
    req.para_dimensions.para_w = static_cast<int32_t>(w_elems);

    app::AppTensorDesc input;
    input.para_name = "input_tensor";
    input.para_dtype = app::AppDataType::FLOAT32;   // host 预览按 fp32 链路；片上输入实态是 fp16
    input.para_shape = {1u, 1u, 1u, w_elems};
    const float fixed[8] = {0.0f, 1.0f, -1.0f, 4.0f, -4.0f, 8.0f, -8.0f, 2.0f};
    for (uint32_t i = 0; i < w_elems; ++i)
        input.para_data_f32.push_back((i < 8) ? fixed[i] : 0.25f * static_cast<float>(i % 7) - 1.0f);
    req.para_inputs["input_tensor"] = input;

    app::AppTensorDesc num_smc;
    num_smc.para_data_i32 = {static_cast<int32_t>(desc_.num_smc)};
    req.para_parameters["num_smc"] = num_smc;
    app::AppTensorDesc smc_en;
    smc_en.para_data_i32 = {static_cast<int32_t>(desc_.smc_id_en)};
    req.para_parameters["smc_id_en"] = smc_en;
    // newton_iters 缺省 = 3 == kSoftmaxDefaultNewtonIters（golden 同步用 3）

    // vv：置位后同一 req 拷贝流入 make_exp_xprime_request → exp/maxsub/norm 同步 vv；
    // stage 序列去掉 init_max/max_reduce/init_sum/sum_reduce（m/S 由 host 预载 bank5）。
    const bool vv = softmax_vv_from_env();
    if (vv) {
        app::AppTensorDesc vin_vout;
        vin_vout.para_data_i32 = {1};
        req.para_parameters["vin_vout"] = vin_vout;
    }

    auto insts = op::SoftmaxOp::compile_two_stage(req);

    std::vector<StageGroup> groups;
    {
        StageGroup g{"upcast", {}};
        auto m = vv ? build_upcast_sched_vv(desc_.smc_id_en)
                    : build_upcast_sched(desc_.smc_id_en);
        mini_to_iq_files(m, words, "SmxLsuUpcast", g.files);
        groups.push_back(std::move(g));
    }
    if (!vv) {
        StageGroup g{"init_max_acc", {}};
        auto m = build_init_acc_sched(kConstNegInfAddr, desc_.smc_id_en);
        mini_to_iq_files(m, 1u, "SmxLsuInitMax", g.files);
        groups.push_back(std::move(g));
        groups.push_back({"max_reduce", insts.phase0_max_reduce.get_iq_files()});
    }
    groups.push_back({"maxsub", insts.phase0_maxsub.get_iq_files()});
    groups.push_back({"exp", insts.stage0_exp.get_iq_files()});
    if (!vv) {
        StageGroup g{"init_sum_acc", {}};
        auto m = build_init_acc_sched(kConstIntZeroAddr, desc_.smc_id_en);
        mini_to_iq_files(m, 1u, "SmxLsuInitSum", g.files);
        groups.push_back(std::move(g));
        groups.push_back({"sum_reduce", insts.stage_sum_reduce.get_iq_files()});
    }
    groups.push_back({"norm", insts.stage1_norm.get_iq_files()});
    {
        StageGroup g{"downcast", {}};
        auto m = vv ? build_downcast_sched_vv(desc_.smc_id_en)
                    : build_downcast_sched(desc_.smc_id_en);
        mini_to_iq_files(m, words, "SmxLsuDowncast", g.files);
        groups.push_back(std::move(g));
    }

    std::cout << "[SoftmaxLsu] " << groups.size() << " compute stages ready: words=" << words
              << " (W=" << w_elems << " elems/SMC)"
              << (vv ? " [vin_vout: host m/S preload, 免片上归约]" : "") << std::endl;
    return groups;
}

// ---------------------------------------------------------------------------
// streaming（w>128）：三遍流水 × 128-elem 子段（见 README / bank 表）
//   Pass1 max : init_max → 9×[upcast_dense + max_reduce(skip_phase_b)] → 末段带 PhaseB → m@bank5
//   Pass2 sum : init_sum → 9×[upcast_dense + maxsub + exp + sum_reduce(skip_broadcast)
//               + downcast_x'→bank7] → sum_broadcast → S@bank5
//   Pass3 norm: 9×[upcast_x'(bank7) + exp + norm + downcast_y→bank7]
// 每段 128 elems = 16 dense words（bank7 段区）→ bank2/bank3@0..31（fp32 工作区）。
// ---------------------------------------------------------------------------
std::vector<SoftmaxLsuOp::StageGroup>
SoftmaxLsuOp::generate_compute_stage_groups_streaming() const {
    const uint8_t smc = desc_.smc_id_en;
    const uint32_t words = desc_.output.word_count;   // padded dense words（16 的倍数）
    const uint32_t segs = words / 16u;
    constexpr uint32_t kSegElems = 128u;

    // ---- 段 req：compile_* 只消费 shape/steps/smc_en（bank/addr 硬编码 @0..31），
    // ---- 数值仅占位（golden 在 generate_golden_for_smc 自算，不经 compile 预览）。
    app::AppOperatorRequest req;
    req.para_operator = "Softmax";
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1;
    req.para_dimensions.para_w = static_cast<int32_t>(kSegElems);
    app::AppTensorDesc input;
    input.para_name = "input_tensor";
    input.para_dtype = app::AppDataType::FLOAT32;
    input.para_shape = {1u, 1u, 1u, kSegElems};
    for (uint32_t i = 0; i < kSegElems; ++i)
        input.para_data_f32.push_back(0.25f * static_cast<float>(i % 7) - 1.0f);
    req.para_inputs["input_tensor"] = input;
    app::AppTensorDesc num_smc;
    num_smc.para_data_i32 = {static_cast<int32_t>(desc_.num_smc)};
    req.para_parameters["num_smc"] = num_smc;
    app::AppTensorDesc smc_en;
    smc_en.para_data_i32 = {static_cast<int32_t>(desc_.smc_id_en)};
    req.para_parameters["smc_id_en"] = smc_en;
    app::AppOperatorRequest exp_req = req;
    exp_req.para_operator = "Exp";   // 输入已是 fp32 x' 段（bank2@0..31）

    // ---- rgroup（SM_SOFTMAX_RGROUP=1）早退分支：lane k = row k，全逐元素，
    // ---- 横向归约/广播彻底消失（v7 稀疏掩码下 ADDTREE8/SHIFTUP 无合法通路）。
    // ----   Pass1: init_max(-Inf) → segs×[upcast+maxreduce] → copy m→bank5@1
    // ----   Pass2: init_sum(0)   → segs×[upcast+maxsub+exp+sumreduce]
    // ----          → copy S→bank5@0
    // ----   Pass3: segs×[upcast+maxsub+exp+norm+downcast_y]
    // ---- 注意：x' 全程不进 bank7 dense（fp32→fp16 量化会毁掉 e 精度，旧 streaming
    // ---- 靠 m=0 使 x'=x 恰好 fp16 无损才成立）；bank7 常驻原始 x fp16，
    // ---- pass3 从 x 重算 x' = x - m（maxsub 逐 lane 读 bank5@1 的 per-row m）。
    // ---- op 级（maxsub/exp/norm）复用 streaming 段编译，vv=1 全部经 VIN/VOUT。
    if (softmax_rgroup_from_env()) {
        app::AppTensorDesc vin_vout;
        vin_vout.para_data_i32 = {1};
        req.para_parameters["vin_vout"] = vin_vout;
        app::AppOperatorRequest rg_exp_req = req;
        rg_exp_req.para_operator = "Exp";
        const auto rg_maxsub = op::SoftmaxOp::compile_maxsub(req, 32u, kSegElems, smc);
        const auto rg_exp = op::ExpOp::compile_merged(rg_exp_req);
        const auto rg_norm = op::SoftmaxOp::compile_normalize(req, 32u, kSegElems, smc,
                                                              kSmxDefaultNewtonIters);

        std::vector<StageGroup> groups;
        const auto push_flat = [&](const char* tag, const MiniSched& m) {
            StageGroup g{tag, {}};
            flat_to_iq_files(m, tag, g.files);
            groups.push_back(std::move(g));
        };

        // Pass1：init_max + segs×[upcast + maxreduce]
        push_flat("init_max", build_rg_copy_vv(smc, kBankConst, kConstNegInfAddr,
                                               kBankScratch, 0));
        for (uint32_t s = 0; s < segs; ++s) {
            push_flat(("upcast_p1_s" + std::to_string(s)).c_str(),
                      build_rg_upcast_vv(smc, s * 16u));
            push_flat(("max_rd_s" + std::to_string(s)).c_str(), build_rg_maxreduce_vv(smc));
        }
        // m → bank5@1（per-lane 字直拷；maxsub vv 从 bank5@1 读 m）
        push_flat("copy_m", build_rg_copy_vv(smc, kBankScratch, 0, kBankSum, kBank5MaxWord));

        // Pass2：init_sum + segs×[upcast+maxsub+exp+sumreduce]
        //（x' 留 bank2 fp32 工作区，不落 bank7；e 在 bank3 就地累加进 S）
        push_flat("init_sum", build_rg_copy_vv(smc, kBankConst, kConstIntZeroAddr,
                                               kBankScratch, 0));
        for (uint32_t s = 0; s < segs; ++s) {
            push_flat(("upcast_p2_s" + std::to_string(s)).c_str(),
                      build_rg_upcast_vv(smc, s * 16u));
            groups.push_back({"maxsub_s" + std::to_string(s), rg_maxsub.get_iq_files()});
            groups.push_back({"exp_p2_s" + std::to_string(s), rg_exp.get_iq_files()});
            push_flat(("sum_rd_s" + std::to_string(s)).c_str(), build_rg_sumreduce_vv(smc));
        }
        // S → bank5@0（norm vv 从 bank5@0 读 S）
        push_flat("copy_s", build_rg_copy_vv(smc, kBankScratch, 0, kBankSum, kBank5SumWord));

        // Pass3：segs×[upcast+maxsub+exp+norm+downcast_y]（x 从 bank7 重算 x'）
        for (uint32_t s = 0; s < segs; ++s) {
            const uint32_t base = s * 16u;
            push_flat(("upcast_p3_s" + std::to_string(s)).c_str(),
                      build_rg_upcast_vv(smc, base));
            groups.push_back({"maxsub_s" + std::to_string(s) + "_p3",
                              rg_maxsub.get_iq_files()});
            groups.push_back({"exp_p3_s" + std::to_string(s), rg_exp.get_iq_files()});
            groups.push_back({"norm_s" + std::to_string(s), rg_norm.get_iq_files()});
            push_flat(("downcast_y_s" + std::to_string(s)).c_str(),
                      build_rg_downcast_vv(smc, kBankExpOut, base));
        }

        std::cout << "[SoftmaxLsu] rgroup compute stages ready: segs=" << segs
                  << " (4 rows/SMC/run, lane k = row k, " << words << " dense words)"
                  << ", stages=" << groups.size() << " [vv serial reduce]" << std::endl;
        return groups;
    }

    using op::SoftmaxMaxReducePhaseBMode;
    // max_reduce：前 segs-1 段纯 PhaseA 列累积（skip_phase_b），末段累积+PhaseB→m
    const auto max_acc =
        op::SoftmaxOp::compile_max_reduce(req, 32u, kSegElems, smc,
                                          SoftmaxMaxReducePhaseBMode::EXTRACT_BROADCAST,
                                          /*skip_phase_b=*/true);
    const auto max_last =
        op::SoftmaxOp::compile_max_reduce(req, 32u, kSegElems, smc,
                                          SoftmaxMaxReducePhaseBMode::EXTRACT_BROADCAST,
                                          /*skip_phase_b=*/false);
    const auto maxsub = op::SoftmaxOp::compile_maxsub(req, 32u, kSegElems, smc);
    const auto exp = op::ExpOp::compile_merged(exp_req);
    const auto sum_acc =
        op::SoftmaxOp::compile_sum_reduce(req, 32u, kSegElems, smc,
                                          /*skip_broadcast=*/true);
    const auto sum_bcast = op::SoftmaxOp::compile_sum_broadcast(smc);
    const auto norm =
        op::SoftmaxOp::compile_normalize(req, 32u, kSegElems, smc,
                                         kSmxDefaultNewtonIters);

    auto copy_files = [](const std::vector<op::IqInstructionFile>& src) {
        std::vector<op::IqInstructionFile> out;
        out.reserve(src.size());
        for (auto& f : src) out.push_back(f);
        return out;
    };

    std::vector<StageGroup> groups;
    const auto push_flat = [&](const char* tag, const MiniSched& m) {
        StageGroup g{tag, {}};
        flat_to_iq_files(m, tag, g.files);
        groups.push_back(std::move(g));
    };

    // ---- Pass 1：init_max + 9×(upcast + max_reduce) ----
    {
        StageGroup g{"init_max", {}};
        auto m = build_init_acc_sched(kConstNegInfAddr, smc);
        mini_to_iq_files(m, 1u, "SmxLsuInitMax", g.files);
        groups.push_back(std::move(g));
    }
    for (uint32_t s = 0; s < segs; ++s) {
        const uint32_t base = s * 16u;
        auto up = build_upcast_dense_sched(smc, base);
        push_flat(("upcast_p1_s" + std::to_string(s)).c_str(), up);
        StageGroup g{"max_rd_s" + std::to_string(s), {}};
        g.files = (s + 1u < segs) ? copy_files(max_acc.get_iq_files())
                                  : copy_files(max_last.get_iq_files());
        groups.push_back(std::move(g));
    }

    // ---- Pass 2：init_sum + 9×[upcast+maxsub+exp+sum_acc+downcast_x'] + broadcast ----
    {
        StageGroup g{"init_sum", {}};
        auto m = build_init_acc_sched(kConstIntZeroAddr, smc);
        mini_to_iq_files(m, 1u, "SmxLsuInitSum", g.files);
        groups.push_back(std::move(g));
    }
    for (uint32_t s = 0; s < segs; ++s) {
        const uint32_t base = s * 16u;
        auto up = build_upcast_dense_sched(smc, base);
        push_flat(("upcast_p2_s" + std::to_string(s)).c_str(), up);
        groups.push_back({"maxsub_s" + std::to_string(s), copy_files(maxsub.get_iq_files())});
        groups.push_back({"exp_p2_s" + std::to_string(s), copy_files(exp.get_iq_files())});
        groups.push_back({"sum_acc_s" + std::to_string(s), copy_files(sum_acc.get_iq_files())});
        auto dc = build_downcast_dense_sched(smc, kBankRawX, base);   // x' fp32 → bank7 dense
        push_flat(("downcast_x_s" + std::to_string(s)).c_str(), dc);
    }
    groups.push_back({"sum_broadcast", copy_files(sum_bcast.get_iq_files())});

    // ---- Pass 3：9×[upcast(bank7 x')+exp+norm+downcast_y] ----
    for (uint32_t s = 0; s < segs; ++s) {
        const uint32_t base = s * 16u;
        auto up = build_upcast_dense_sched(smc, base);
        push_flat(("upcast_p3_s" + std::to_string(s)).c_str(), up);
        groups.push_back({"exp_p3_s" + std::to_string(s), copy_files(exp.get_iq_files())});
        groups.push_back({"norm_s" + std::to_string(s), copy_files(norm.get_iq_files())});
        auto dc = build_downcast_dense_sched(smc, kBankExpOut, base);  // y fp32 → bank7 dense
        push_flat(("downcast_y_s" + std::to_string(s)).c_str(), dc);
    }

    std::cout << "[SoftmaxLsu] streaming compute stages ready: segs=" << segs
              << " (x" << kSegElems << " elems, " << words << " dense words)"
              << ", stages=" << groups.size() << std::endl;
    return groups;
}

std::vector<op::IqInstructionFile> SoftmaxLsuOp::generate_compute_iq_files() const {
    // 满足纯虚：本算子组装走 assemble_softmax_case（多 compute stage），
    // 这里仅把 9 组串起来返回，供旧接口持有者参考，勿用于组 case。
    std::vector<op::IqInstructionFile> all;
    for (auto& g : generate_compute_stage_groups()) {
        for (auto& f : g.files) all.push_back(std::move(f));
    }
    return all;
}

// ---------------------------------------------------------------------------
// HBM：bank2 x fp16 dest_low；bank1 系数 / bank4 常量 = fp32 位模式
// ---------------------------------------------------------------------------
void SoftmaxLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                     std::vector<uint8_t>& hbm_bytes) const {
    const SmxStreamInfo info = smx_stream_info_from_env();
    const uint16_t words = desc_.inputs.at("input").word_count;
    // 每 word 元素数：legacy dest_low=4 / streaming dense=8
    const uint32_t per_word = info.streaming ? 8u : 4u;
    const uint32_t lanes = static_cast<uint32_t>(words) * per_word;

    // bulk 对齐布局：镜像只覆盖输入段（输出区由硬件覆写，不进 memory_init）。
    uint64_t total = 0;
    for (auto& kv : desc_.inputs) {
        total = std::max(total, input_gr_base(kv.first) +
                                    static_cast<uint64_t>(kv.second.word_count) * 16u);
    }
    hbm_bytes.assign(total, 0);

    std::mt19937 rng(seed + smc_id * 1000);
    // softmax 精度域对齐 op 文档（x ∈ [-8,8]），加确定性边界样例
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    const float fixed[8] = {0.0f, 1.0f, -1.0f, 4.0f, -4.0f, 8.0f, -8.0f, 2.0f};
    std::vector<float> raw_x(lanes);
    for (uint32_t i = 0; i < lanes; ++i) {
        raw_x[i] = (i < 8) ? fixed[i] : dist(rng);
    }

    // ---- input bank（bank2 dest_low / bank7 dense）: x fp16 ----
    std::vector<uint8_t> x_bin;
    x_bin.reserve(static_cast<size_t>(words) * 16u);
    if (info.rgroup) {
        // 行组交织：word w=16s+j 的 h[0..3]=row0..3@p=32s+2j，h[4..7]=row0..3@p+1。
        // 4 行独立 rng（seed + smc*1000 + row*17）+ 每行头部 fixed[8] 边界样例；
        // p≥W 的尾位填 fp16(-1000)=0xE3D0（同 streaming pad 约定）。
        constexpr uint16_t kPadFp16 = 0xE3D0u;
        std::vector<std::vector<float>> row_x(4, std::vector<float>(info.w_elems));
        for (uint32_t r = 0; r < 4; ++r) {
            std::mt19937 rng_r(seed + smc_id * 1000u + r * 17u);
            for (uint32_t p = 0; p < info.w_elems; ++p)
                row_x[r][p] = (p < 8u) ? fixed[p] : dist(rng_r);
        }
        std::vector<uint16_t> hv(8);
        for (uint32_t w = 0; w < words; ++w) {
            const uint32_t s = w / 16u, j = w % 16u;
            const uint32_t p = 32u * s + 2u * j;
            for (uint32_t r = 0; r < 4; ++r) {
                hv[r]     = (p     < info.w_elems) ? app::float32_to_float16(row_x[r][p])
                                                   : kPadFp16;
                hv[r + 4] = (p + 1u < info.w_elems) ? app::float32_to_float16(row_x[r][p + 1u])
                                                    : kPadFp16;
            }
            append_dense_word(x_bin, hv.data());
        }
    } else if (info.streaming) {
        // dense 8×fp16/word；真实区（w_elems）后尾段余位填 fp16(-1000)=0xE3D0：
        // 对齐 softmax_golden.h kSoftmaxPadValue 约定（勿用 -Inf：Exp k-flush 只到
        // k≤-126，x'=-Inf 会 NaN 污染 S）。-1000 经 k-flush → e=0、golden y=0。
        constexpr uint16_t kPadFp16 = 0xE3D0u;
        std::vector<uint16_t> hv(8);
        for (uint32_t w = 0; w < words; ++w) {
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t idx = w * 8u + k;
                hv[k] = (idx < info.w_elems) ? app::float32_to_float16(raw_x[idx])
                                             : kPadFp16;
            }
            append_dense_word(x_bin, hv.data());
        }
    } else {
        for (uint32_t w = 0; w < words; ++w) {
            uint16_t h[4];
            for (uint32_t l = 0; l < 4; ++l)
                h[l] = app::float32_to_float16(raw_x[w * 4 + l]);
            append_destlow_word(x_bin, h[0], h[1], h[2], h[3]);
        }
    }

    // ---- bank1: exp Remez 系数 c4..c0 fp32 广播 ----
    std::vector<uint8_t> coeff_bin;
    op::exp_math::append_coeff_words(coeff_bin, /*fp16=*/false);

    // ---- bank4: exp fp32 常量表（0..13）+ @8=2.0/@9=MAGIC + @15..18 掩码 + @19=-Inf ----
    std::vector<uint8_t> const_bin;
    op::exp_math::fill_preprocess_const_bank4(const_bin, /*fp16=*/false);
    const_bin.resize(static_cast<size_t>(kBank4ConstWords) * 16u, 0);
    const auto f32_bits = [](float f) {
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    };
    auto patch_word = [&](uint32_t word, uint32_t bits_lane[4]) {
        const size_t off = static_cast<size_t>(word) * 16u;
        for (uint32_t lane = 0; lane < 4; ++lane)
            std::memcpy(const_bin.data() + off + lane * 4u, &bits_lane[lane], 4);
    };
    auto patch_broadcast32 = [&](uint32_t word, uint32_t bits) {
        uint32_t lanes[4] = {bits, bits, bits, bits};
        patch_word(word, lanes);
    };
    // Exp 表内 Softmax 保留槽：@8 = 2.0f（Newton x*(2-d*x)）；@9 = MAGIC
    patch_broadcast32(8, f32_bits(2.0f));
    patch_broadcast32(9, 0x7EF311C7u);
    // @15..18：PhaseB 抽 lane 掩码（FPMUL × [1,0,0,0] 等；与 kConstMaskBase 对齐）
    {
        const uint32_t one = f32_bits(1.0f);
        const uint32_t zero = f32_bits(0.0f);
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t lanes[4] = {zero, zero, zero, zero};
            lanes[k] = one;
            patch_word(kConstMaskBase + k, lanes);
        }
    }
    // @19：-Inf（max acc 锦标赛初值）
    patch_broadcast32(kConstNegInfAddr, 0xFF800000u);

    // ---- vv：bank5 预载（@0=S 广播、@1=m 广播，2 words）----
    // 与 golden 严格同源：fp16 roundtrip 后的 x 走 decompose_stable_fp32（ADDTREE 镜像
    // 求和序），取 max_v/sum_exp → 片上 maxsub/Newton 消费的值与 golden 逐位一致。
    std::vector<uint8_t> sum_bin;
    if (softmax_vv_from_env() && !info.streaming) {
        const uint32_t lanes4 = static_cast<uint32_t>(words) * 4u;
        std::vector<float> x_h(lanes4);
        for (uint32_t i = 0; i < lanes4; ++i)
            x_h[i] = op::softmax_golden::fp16_roundtrip_f32(raw_x[i]);
        const auto sv = op::softmax_golden::decompose_stable_fp32(x_h);
        sum_bin.reserve(32);
        for (uint32_t w = 0; w < 2; ++w) {
            const float v = (w == kBank5SumWord) ? sv.sum_exp : sv.max_v;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            for (uint32_t lane = 0; lane < 4; ++lane) {
                for (uint32_t b = 0; b < 4; ++b)
                    sum_bin.push_back(static_cast<uint8_t>((bits >> (8 * b)) & 0xFF));
            }
        }
    }

    // ---- 落到 hbm_bytes ----
    auto place = [&](const char* name, const std::vector<uint8_t>& bin,
                     uint32_t expect_bytes) {
        const uint64_t base = input_gr_base(name);
        const uint32_t bytes =
            std::min<uint32_t>(expect_bytes, static_cast<uint32_t>(bin.size()));
        std::memcpy(hbm_bytes.data() + base, bin.data(), bytes);
    };
    place("coeff", coeff_bin, kBank1CoeffWords * 16u);
    place("other", const_bin, kBank4ConstWords * 16u);
    place("input", x_bin, static_cast<uint32_t>(words) * 16u);
    if (!sum_bin.empty()) place("sum", sum_bin, 2u * 16u);

    (void)smc_id;
}

// ---------------------------------------------------------------------------
// Golden：host 逐 lane stable softmax（fp16 语义进出 + Newton×3 镜像）→ bank7
// ---------------------------------------------------------------------------
void SoftmaxLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    auto it = input_datas.find("input");
    if (it == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& x_bin = it->second;
    const SmxStreamInfo info = smx_stream_info_from_env();
    if (info.rgroup) {
        // 行组交织：解交织 → 4 行各自 host stable softmax → 重交织回 dense。
        // 与片上链严格同源：真 max（maxreduce 逐 word SELECT_GREAT）、x-m 逐元素、
        // halfint_exp_f32、S=位置升序串行和（sumreduce wi 升序，非 tree 序）、
        // newton_recip(S,3)、y=e*inv、末尾 fp16 RN。
        const uint32_t words = static_cast<uint32_t>(x_bin.size()) / 16u;
        const uint32_t w = info.w_elems;
        std::vector<std::vector<float>> rows(4, std::vector<float>(w, 0.f));
        std::vector<uint16_t> h(8);
        for (uint32_t wd = 0; wd < words; ++wd) {
            const uint32_t s = wd / 16u, j = wd % 16u;
            const uint32_t p = 32u * s + 2u * j;
            read_dense_word(x_bin.data() + static_cast<size_t>(wd) * 16u, h.data());
            for (uint32_t r = 0; r < 4; ++r) {
                if (p < w) rows[r][p] = app::float16_to_float32(h[r]);
                if (p + 1u < w) rows[r][p + 1u] = app::float16_to_float32(h[r + 4]);
            }
        }
        std::vector<std::vector<uint16_t>> yh(4, std::vector<uint16_t>(w, 0));
        for (uint32_t r = 0; r < 4; ++r) {
            const auto& xr = rows[r];
            float m = -std::numeric_limits<float>::infinity();
            for (uint32_t p = 0; p < w; ++p)
                m = std::max(m, op::softmax_golden::as_f32(xr[p]));
            std::vector<float> e(w);
            float sum = 0.f;
            for (uint32_t p = 0; p < w; ++p) {
                const float xp = op::softmax_golden::as_f32(xr[p] - m);
                e[p] = op::softmax_golden::halfint_exp_f32(xp);
            }
            for (uint32_t p = 0; p < w; ++p)
                sum = op::softmax_golden::fp32_add_f32(sum, e[p]);
            const float inv = (sum == 0.f)
                                  ? 0.f
                                  : op::softmax_golden::newton_recip(sum, kSmxDefaultNewtonIters);
            for (uint32_t p = 0; p < w; ++p)
                yh[r][p] = app::float32_to_float16(e[p] * inv);
        }
        golden_out.clear();
        golden_out.reserve(static_cast<size_t>(words) * 16u);
        std::vector<uint16_t> hv(8);
        for (uint32_t wd = 0; wd < words; ++wd) {
            const uint32_t s = wd / 16u, j = wd % 16u;
            const uint32_t p = 32u * s + 2u * j;
            for (uint32_t r = 0; r < 4; ++r) {
                hv[r]     = (p < w) ? yh[r][p] : 0;
                hv[r + 4] = (p + 1u < w) ? yh[r][p + 1u] : 0;
            }
            append_dense_word(golden_out, hv.data());
        }
        return;
    }
    if (info.streaming) {
        // dense：逐 word 解 8 fp16 → 整行 fp32 → host softmax → dense 回包
        const uint32_t words = static_cast<uint32_t>(x_bin.size()) / 16u;
        const uint32_t elems = words * 8u;
        std::vector<float> x(elems);
        std::vector<uint16_t> h(8);
        for (uint32_t w = 0; w < words; ++w) {
            read_dense_word(x_bin.data() + static_cast<size_t>(w) * 16u, h.data());
            for (uint32_t k = 0; k < 8; ++k)
                x[w * 8u + k] = app::float16_to_float32(h[k]);
        }
        // streaming 的 RTL max 链产出 m=0（设计常态，bank5@0 从未被写 m）；
        // golden 必须同语义（force_zero_max=true），否则 fp32 链系统性差 ~1 ulp，
        // 宽行个别 fp16 在 RN 边界翻转（W=1147 实测 smc_1/smc_7 各 1-2 处）。
        const auto y = op::softmax_golden::softmax_host_fp16_out(
            x, kSmxDefaultNewtonIters, /*force_zero_max=*/true);
        golden_out.clear();
        golden_out.reserve(static_cast<size_t>(words) * 16u);
        for (uint32_t w = 0; w < words; ++w) {
            std::vector<uint16_t> hv(8);
            for (uint32_t k = 0; k < 8; ++k)
                hv[k] = app::float32_to_float16(y[w * 8u + k]);
            append_dense_word(golden_out, hv.data());
        }
        return;
    }
    const uint32_t lanes = static_cast<uint32_t>(x_bin.size()) / 4u;
    std::vector<float> x(lanes);
    for (uint32_t i = 0; i < lanes; ++i) {
        uint32_t lane_bits = 0;
        std::memcpy(&lane_bits, x_bin.data() + i * 4, 4);
        x[i] = app::float16_to_float32(static_cast<uint16_t>(lane_bits & 0xFFFFu));
    }
    const auto y = op::softmax_golden::softmax_host_fp16_out(x, kSmxDefaultNewtonIters);

    golden_out.resize(static_cast<size_t>(lanes) * 4u);
    for (uint32_t i = 0; i < lanes; ++i) {
        const uint16_t y_h = app::float32_to_float16(y[i]);
        const uint32_t lane_out = pack_fp16_destlow(y_h);
        std::memcpy(golden_out.data() + i * 4, &lane_out, 4);
    }
}

// ---------------------------------------------------------------------------
// 组装：stage_0 load / stage_1..9 compute / stage_10 store
// （结构复制自 assemble_full_case_multistage 的 per-SMC/meta 段，为一个类内部的私有拷贝，
//   保持基类公共路径不动。）
// ---------------------------------------------------------------------------
namespace {

void smx_mkdir_p(const std::string& path) {
    (void)system((std::string("mkdir -p \"") + path + "\"").c_str());
}

void smx_write_hex_file(const std::string& path, const std::vector<uint8_t>& data,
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

void smx_write_zero_bank(const std::string& path, uint32_t lines) {
    std::vector<uint8_t> zeros(lines * 16u, 0);
    smx_write_hex_file(path, zeros, 16);
}

// 与 lsu_op_base.cpp 里同名 static helper 保持一致（基类为文件私有，本目录复制一份）
std::string smx_iq_filename_from_name(uint32_t /*id*/, const std::string& raw_name) {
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

void smx_write_iq_files_to_dir(const std::string& dir,
                               const std::vector<op::IqInstructionFile>& files) {
    struct IqFileEntry {
        std::vector<uint8_t> data;
        uint32_t width_bits{0};
    };
    std::map<std::string, IqFileEntry> file_map;
    for (auto& f : files) {
        std::string fname = smx_iq_filename_from_name(f.para_iq_id, f.para_iq_name);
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

bool SoftmaxLsuOp::assemble_softmax_case() const {
    const std::string case_root = cfg_.case_root;
    smx_mkdir_p(case_root);

    // ---- stage 序列：0=Load / compute / Store。
    // w<=128：11 个（1 load + 9 compute + 1 store）；
    // w>128（streaming）：104 个 = 1 load + 9×(upcast+max_reduce) 等三遍流水 + 1 store。
    const SmxStreamInfo info = smx_stream_info_from_env();
    if (info.streaming && softmax_vv_from_env()) {
        std::cout << "[SoftmaxLsu][WARN] streaming(W>128) 暂不支持 VIN/VOUT"
                     "（ADDTREE 归约在稀疏掩码下无合法通路），本 case 回退非 vv 直连"
                  << std::endl;
    }
    std::vector<StageGroup> stages;
    stages.push_back({"load", generate_load_iq_files()});
    auto groups = info.streaming ? generate_compute_stage_groups_streaming()
                                 : generate_compute_stage_groups();
    for (auto& g : groups) stages.push_back(std::move(g));
    stages.push_back({"store", generate_store_iq_files()});

    const std::string smi_root = case_root + "/smi_iq_inst";
    for (uint32_t s = 0; s < stages.size(); ++s) {
        const std::string dir = smi_root + "/stage_" + std::to_string(s);
        smx_mkdir_p(dir);
        smx_write_iq_files_to_dir(dir, stages[s].files);
        std::cout << "[SoftmaxLsu] stage_" << s << " (" << stages[s].tag
                  << "): " << stages[s].files.size() << " iq files" << std::endl;
    }

    // ---- per-SMC：ur 零初始化 + hbm 数据 + golden ----
    for (uint8_t smc = 0; smc < desc_.num_smc; ++smc) {
        const std::string smc_dir = case_root + "/smc_" + std::to_string(smc);
        smx_mkdir_p(smc_dir + "/ur_data");
        smx_mkdir_p(smc_dir + "/output_bank");
        for (int b = 0; b < 8; ++b)
            smx_write_zero_bank(smc_dir + "/ur_data/bank" + std::to_string(b) + ".hex", 256);

        std::vector<uint8_t> hbm_data;
        generate_hbm_data(smc, cfg_.seed_base, hbm_data);
        smx_write_hex_file(cfg_.hbm_init_dir + "/memory_init" + std::to_string(smc + 1) + ".hex",
                           hbm_data, 16);

        std::map<std::string, std::vector<uint8_t>> input_datas;
        for (auto& [name, port] : desc_.inputs) {
            const uint64_t base = input_gr_base(name);
            const uint32_t data_bytes = port.word_count * 16;
            input_datas[name] = std::vector<uint8_t>(
                hbm_data.begin() + base, hbm_data.begin() + base + data_bytes);
        }

        std::vector<uint8_t> golden;
        generate_golden_for_smc(smc, input_datas, golden);
        const uint32_t ur_bank_depth = 256;
        if (golden.size() / 16 < ur_bank_depth) golden.resize(ur_bank_depth * 16, 0);
        smx_write_hex_file(smc_dir + "/output_bank/bank" +
                               std::to_string(desc_.output.bank) + "_final.hex",
                           golden, 16);
    }

    // ---- meta_v3.json（verify_ddr_v3.py 消费）----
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
            if (info.rgroup) {
                // rgroup 交织布局说明（verify 忽略额外键；FPGA 侧消费）：
                // 输出 dense word w=16s+j 的 h[0..3]=row0..3@p=32s+2j，h[4..7]=@p+1，
                // lane k = 组内第 k 行；每 SMC 每 run 处理 4 行。
                mf << "  \"layout\": \"rgroup4\",\n";
                mf << "  \"w_elems\": " << info.w_elems << ",\n";
                mf << "  \"rows_per_smc_run\": 4,\n";
            }
            mf << "  \"inputs\": [\n";
            size_t i = 0;
            const size_t ni = desc_.inputs.size();
            for (auto& [name, port] : desc_.inputs) {
                mf << "    {\"name\": \"" << name << "\", \"byte_base\": " << input_gr_base(name)
                   << ", \"words\": " << port.word_count
                   << ", \"word_offset\": " << port.word_offset << "}"
                   << (++i < ni ? "," : "") << "\n";
            }
            mf << "  ]\n";
            mf << "}\n";
        }
    }

    std::cout << "[SoftmaxLsu] Case assembled: " << case_root << " ("
              << static_cast<int>(desc_.num_smc) << " SMCs, stages=" << stages.size()
              << ")" << std::endl;
    return true;
}

} // namespace lsu
} // namespace aiacc

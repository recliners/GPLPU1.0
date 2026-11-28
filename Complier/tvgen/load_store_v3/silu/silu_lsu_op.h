#ifndef SILU_LSU_OP_V3_H
#define SILU_LSU_OP_V3_H

#include "../lsu_op_base.h"
#include "../../op/silu/silu_op.h"

namespace aiacc {
namespace lsu {

// SiLU 的 L-C-S 用例：DDR -> UR(load) -> 三相 compute (P0 upcast, P1 exp, P2 postprocess+末乘) -> DDR(store)。
// silu(x) = x * sigmoid(x) = x / (1 + e^{-x})。
//
// 数据布局（fp16 dest_low，与 sigmoid LSU 完全一致）：
//   bank1@0..4  Remez 系数 c4..c0（Phase1 Exp 用；fp32 广播）
//   bank2@0..   输入 x（fp16 dest_low：word = [0|x3][0|x2][0|x1][0|x0]）
//   bank4@0..14 Exp 常数表；@8/@9 覆写为 2.0/MAGIC（Newton）；@14 = -1.0f（Phase0 取负）
//   bank7@0..   输出 y（fp16 dest_low；Phase2 Newton window1 零开销刷0 后
//                         FPtoFP dest_low 写入，高16位恒为 0x0000）
//   bank0 = Exp r 暂存；bank3 = e^{-x} → D=1+e^{-x} 覆写；bank5 = x_fp32 全程存活
//   （自 Phase0 写入后不再被写，供 Phase2 最终乘）；bank6 = Newton xn → σ → silu_fp32。
//   bank0/3/5/6 为运行时 scratch，HBM 侧 0 初始化即可。
//
// 三相 schedule 在 silu_op::SiluOp::compile_two_stage 内部编排：
//   Phase0 upcast : 复用 SigmoidOp::compile_upcast —— FPtoFP fp16->fp32 → bank5=x_fp32；
//                   FPMUL×(-1 @bank4:14) -> -x fp32 @bank2
//   Phase1 Exp    : halfint 归约 + Remez Horner + √2    -> e^{-x} @bank3
//   Phase2 post   : +1→D@bank3(覆写e^{-x}) → magic x0 → Newton×2(含 bank7 刷0) →
//                   ★FPMUL x(bank5)×σ(bank6)→bank6 → FPtoFP -> y fp16 @bank7
//
// 本类 generate_compute_iq_files 内部对三相 IQ 做 cycle 平移合并（每个 step 内 P0→P1→P2
// 严格串行；body_cycles = p0.body + p1.body + p2.body，outer_loops = steps-1 重复）。
class SiluLsuOp : public LsuOpBase {
public:
    SiluLsuOp() = default;
    ~SiluLsuOp() override = default;

    std::string get_name() const override { return "silu"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // 基类实现按 ±1e±20 量级随机填全部输入段，对 fp16/系数/常数段是错的；
    // 这里覆写：x 按 fp16 dest_low 打包、coeff/other 用 exp 的 fill 镜像，
    // 并覆写 bank4@8/@9 = 2.0/MAGIC、@14 = -1.0 fp16。（与 sigmoid 版逐字节相同）
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    // ---- SILU_DENSE=1：需求形状（1×1×11008 fp16 连续）适配 ----
    // dense 布局（8×fp16/word，与 softmax streaming 一致）：输入/输出常驻 bank7，
    // 6 个 stage：load / upcast(lo+hi) / exp / post / downcast-hi / store。
    //   stage_1 upcast      : bank7@w → (src_low) bank5@w、(src_high) bank5@(nd+w)；
    //                         ×(-1) → bank2@w / bank2@(nd+w)（-x 供 Exp）
    //   stage_2 exp         : 既有 ExpOp::compile_merged，steps=2*nd（fp32 工作区）
    //   stage_3 post        : 既有 compile_postprocess，steps=2*nd；
    //                         其内建 dest_low 写（wbe=0x3333）恰好给出 dense 低半
    //   stage_4 downcast-hi : bank6@(nd+w) → dest_high → bank7@w（wbe=0xCCCC）
    // 容量：exp bank0 scratch 固定 @200/201 → steps=2*nd ≤ 200 → nd ≤ 100
    //       （800 elems/SMC/pass）。11008 = 8 SMC × 1376 = 2 遍 × nd=86（688/SMC）。
    // env：LSU_WC=nd（≤100，默认 8）；SILU_TOTAL_ELEMS=每 SMC 总元素（默认 nd*8）；
    //       SILU_PASS=第几遍（默认 0）；SILU_FIXED_ADDR=1 用需求固定地址
    //       （in0@0x0/in1@0x10000000/in2@0x20000000/out0@0x70000000，
    //        intlv=每 SMC 通道字节数；TB 1MB alias 下该模式仅产描述符不跑 sim）。
    bool assemble_silu_dense_case() const;
private:
    // dense 模式的 4 组 compute stage IQ（upcast/exp/post/downcast_hi）
    std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>>
    generate_dense_compute_stages() const;
};

} // namespace lsu
} // namespace aiacc

#endif // SILU_LSU_OP_V3_H

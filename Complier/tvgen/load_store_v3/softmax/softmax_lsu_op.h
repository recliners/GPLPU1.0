#ifndef SOFTMAX_LSU_OP_V3_H
#define SOFTMAX_LSU_OP_V3_H

#include "../lsu_op_base.h"
#include "../../op/softmax/softmax_op.h"

namespace aiacc {
namespace lsu {

// Softmax 的 LSU 用例：DDR -> UR(load) -> 多 stage compute -> DDR(store)。
// 与 sigmoid 的"三相合成一个触发"不同：softmax 各相间有行级归约屏障
// （max 全行出来才能 maxsub；sum 全行出来才能 Newton），故按 phase↔stage 1:1
// 拆分，每 stage 独立触发（TB 自动遍历 smi_iq_inst/stage_<n>，任意数量，
// lnorm multitile 240 stage 已实证）。
//
// 每 SMC 一整行（W 个元素 = words×4，fp16 dest_low 进出）：
//   stage_0  LDBAXI  : bank1=coeff(5w) bank2=x(fp16 destlow,words) bank4=const(20w)
//   stage_1  upcast  : FPtoFP fp16→fp32，bank2 in-place
//   stage_2  init acc: bank4@19(-Inf) → bank6@0（max 锦标赛初值，4 lane 全 -Inf）
//   stage_3  max_reduce（PhaseA 列锦标赛 + PhaseB EXTRACT_BROADCAST → m@bank5）
//   stage_4  maxsub  : x' = x - m → bank2
//   stage_5  exp     : merged P1|P2 → e^x' @bank3（复用 ExpOp::compile_merged）
//   stage_6  init acc: bank4@6(+0.0) → bank6@0（sum 累加器清零；覆盖上阶段的列 max）
//   stage_7  sum_reduce：多 word acc 走 bank6 wbe=lane0 纪律 → S@bank5
//   stage_8  norm    : magic x0 + Newton×3 + e×inv → y fp32 @bank3
//   stage_9  downcast: 逐 word 先 bank4@6(0)→bank7 整字清，再 FPtoFP fp32→fp16
//                      dest_low 写 bank7（wbe=0x3333；dest_low 高16位 = output_data_r
//                      残留——fptofp_array.v 语义，与 sigmoid 终写同一套路）
//   stage_10 STBAXI  : bank7 → DDR
//
// VIN/VOUT 直通（SOFTMAX_VIN_VOUT 默认开，仅 legacy W<=128；streaming 回退非 vv）：
//   ADDTREE8 在 FPGA 稀疏掩码下只接 ADDTREE5←fp16 链 → 片上 fp32 max/sum 归约不可达，
//   vv 版由 host 预载 bank5（@0=S 广播、@1=m 广播，HBM 新输入段 "sum"），
//   stage 序列 7 个：load / upcast / maxsub / exp / norm / downcast / store，
//   免 init_max/max_reduce/init_sum/sum_reduce；golden 不变（预载值与 decompose 同源）。
//
// bank4 常量表（20 words，fp32 位模式）：
//   @0..13 exp SSOT（log2e/127/23/0.5/1.0/int1/int0/sqrt2/保留2槽/kMin/kMax/+Inf/RN）
//   @8=2.0f @9=MAGIC(0x7EF311C7)（Exp 表内 Softmax Norm 保留槽）
//   @15..18 lane 掩码 [1,0,0,0]..[0,0,0,1]（kBankConstMaskBase；从 @10-13 挪开，
//           与 exp k-flush 读 @10/-126 @11/127 @12/+Inf 不冲突）
//   @19 -Inf（max acc 初始化；sum acc 复用 @6 int_zero == +0.0f）
class SoftmaxLsuOp : public LsuOpBase {
public:
    SoftmaxLsuOp() = default;
    ~SoftmaxLsuOp() override = default;

    std::string get_name() const override { return "softmax"; }

    // 基类契约：单 compute 阶段IQ（本算子不走该路径；
    // 返回 9 个 compute stage 的拼接，仅为满足纯虚，勿用于组 case）
    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // x 按 fp16 dest_low 打包；coeff/other 用 exp fp32 SSOT + 掩码/-Inf 补钉。
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    // 真正的组装入口：stage_0..stage_10（load + 9 compute + store）。
    bool assemble_softmax_case() const;

private:
    struct StageGroup {
        std::string tag;
        std::vector<op::IqInstructionFile> files;
    };
    // 9 个 compute stage（upcast/init/max_reduce/maxsub/exp/init/sum/norm/downcast）
    std::vector<StageGroup> generate_compute_stage_groups() const;
    // streaming（w>128）三遍流水 compute stage 序列（load/store 由 assemble 外拼）
    std::vector<StageGroup> generate_compute_stage_groups_streaming() const;
};

} // namespace lsu
} // namespace aiacc

#endif // SOFTMAX_LSU_OP_V3_H

#ifndef SIG_LSU_OP_V3_H
#define SIG_LSU_OP_V3_H

#include "../lsu_op_base.h"
#include "../../op/sigmoid/sigmoid_op.h"

namespace aiacc {
namespace lsu {

// Sigmoid 的 L-C-S 用例：DDR -> UR(load) -> 三相 compute (P0 upcast, P1 exp, P2 postprocess) -> DDR(store)。
// 数据布局（fp16 dest_low）：
//   bank1@0..4  Remez 系数 c4..c0（Phase1 Exp 用；每 word 8 lane fp16 广播）
//   bank2@0..   输入 x（fp16 dest_low：word = [0|x7][0|x6]..[0|x0]）
//   bank4@0..14 Exp 常数表（log2e/bias/shift/half/one/int_one/int_zero/sqrt2/保留x2/
//                          k_min/k_max/+Inf/RN_magic/-1.0）；@8/@9 槽 sigmoid 覆写为 2.0/MAGIC；
//                          @14 = -1.0 fp16（Phase0 ×(-1) 常数，原 bank7 段挪入）
//   bank7@0..   输出 y（fp16 dest_low，同格式；Phase2 Newton window1 零开销刷0 后
//                         FPtoFP dest_low 写入，高16位恒为 0x0000）
//   bank0、bank5、bank6 为运行时 scratch（r/scale/k、denom、newton），HBW 侧 0 初始化即可。
//
// 三相 schedule 在 sigmoid_op::SigmoidOp::compile_two_stage 内部编排：
//   Phase0 upcast : FPtoFP fp16->fp32 + FPMUL×(-1 @bank4:14)  -> -x fp32 @bank2
//   Phase1 Exp    : halfint 归约 + Remez Horner + √2    -> e^{-x} @bank3
//   Phase2 post   : +1 → intadd-magic x0 → Newton×2(含 bank7 刷0) → FPtoFP -> y fp16 @bank7
//
// 本类 generate_compute_iq_files 内部对三相 IQ 做 cycle 平移合并（每个 step 内 P0→P1→P2
// 严格串行；body_cycles = p0.body + p1.body + p2.body，outer_loops = steps-1 重复）。
class SigLsuOp : public LsuOpBase {
public:
    SigLsuOp() = default;
    ~SigLsuOp() override = default;

    std::string get_name() const override { return "sigmoid"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // 基类实现按 ±1e±20 量级随机填全部输入段，对 fp16/系数/常数段是错的；
    // 这里覆写：x 按 fp16 dest_low 打包、coeff/other 用 exp 的 fill_merged 镜像，
    // 并覆写 bank4@8/@9 = 2.0/MAGIC、@14 = -1.0 fp16。
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();
};

} // namespace lsu
} // namespace aiacc

#endif // SIG_LSU_OP_V3_H

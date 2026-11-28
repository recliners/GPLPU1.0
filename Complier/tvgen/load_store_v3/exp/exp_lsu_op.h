#ifndef EXP_LSU_OP_V3_H
#define EXP_LSU_OP_V3_H

#include "../lsu_op_base.h"
#include "../../op/exp/exp_op.h"

namespace aiacc {
namespace lsu {

// Exp 的 L-C-S 用例：DDR -> UR(load) -> Merged P1|P2 微码(compute) -> DDR(store)。
// 数据布局严格对齐 op/exp/README_FULL.md §3：
//   bank1@0..4  Remez 系数 c4..c0（每 word 4 lane 广播）
//   bank2@0..   输入 x（每 word 4 lane fp32）
//   bank3@0..   输出 y
//   bank4@0..13 常数表（log2e/bias/shift/half/one/int_one/int_zero/sqrt2/softmax保留x2/
//                       k_min/k_max/+Inf/RN_magic）
//   bank0/bank1@5+ 为 P1 运行时 scratch（r/scale/k），UR 侧保持 0 初始化即可。
class ExpLsuOp : public LsuOpBase {
public:
    ExpLsuOp() = default;
    ~ExpLsuOp() override = default;

    std::string get_name() const override { return "exp"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // 基类默认实现按 ±1e±20 量级随机填全部输入段，对 exp 的系数/常数段是错的，
    // 这里覆写：x 随机（含定点边界样例），coeff/other 段填精确常数镜像。
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    // dense（EXP_DENSE=1，需求形状 1×1×11008 fp16）：输入/输出 bank7 dense
    // 8×fp16/word，upcast→fp32 Exp→downcast 5-stage；总元素跨 pass 切片。
    std::vector<std::pair<std::string, std::vector<op::IqInstructionFile>>>
    generate_dense_compute_stages() const;
    bool assemble_exp_dense_case() const;
};

} // namespace lsu
} // namespace aiacc

#endif // EXP_LSU_OP_V3_H

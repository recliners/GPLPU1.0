#ifndef PADD_LSU_OP_H
#define PADD_LSU_OP_H

/**
 * @file padd_lsu_op.h
 * @brief 纯 Add 算子（out = in0 + in1，无 alpha）的 LSU 用例生成。
 *
 * 与 op/add（FusedScaleAdd）完全独立，自成一派：
 *   - 计算通路：in0→RDATA2→VIN0 ┐
 *                              ├→ FPADD → FPADD_D → VOUT0 → UVR_WDATA0 → UR-W0
 *               in1→RDATA1→VIN1 ┘
 *     VIN0/VIN1 各用一次不倒换，直接复用 add bank4 phase-2 已验证的固定时序。
 *   - tile = 256 words（UR 地址 8bit，单 bank 上限）。
 *   - in1 支持按 word 区间取模（C 维广播）：tile j 读 in1 区第 (j*tile_words % in1_cycle_words) 段。
 *
 * 本文件只声明；全部实现（含计算核 IQ 发射）在 padd_lsu_op.cpp，
 * 因为 run_rtl_test_v3.sh 每个算子只编译 gen_*_lsu_case.cpp + 一个 *_lsu_op.cpp。
 */

#include "../lsu_op_base.h"

namespace aiacc {
namespace lsu {

// 一次 padd 仿真 run 的描述：HBM 布局 + tile 循环 + 全局数据指针。
struct PaddCaseSpec {
    // HBM 地址（仿真用紧凑地址；--spec-addr 时换成规格书地址）
    uint64_t in0_base{0x0};
    uint64_t in1_base{0x40000};
    uint64_t out_base{0x80000};

    uint16_t tile_words{256};        // 单 tile word 数（= UR 单 bank 深度上限）
    uint32_t tiles_per_smc{64};      // 每 SMC 的 tile 数（stage 数 = 3*tiles）

    // in1 广播：>0 时 tile j 的 in1 HBM 段 = (j*tile_words) % in1_cycle_words；
    // 0 表示 elementwise（in1 与 in0 等长同分布）。
    uint32_t in1_cycle_words{0};

    // in1 在 HBM 中的填充长度（word）。广播且周期 < tile 时，把周期模式复制
    // 填满整个读取窗口（如任务3：周期 32 words，窗口 256 words → 复制 8 份），
    // 使 tile 内顺序读的 HBM[w] == in1_pattern[w % cycle] 与 golden 取模一致。
    // 0 = 缺省：广播时 = in1_cycle_words（不复制），elementwise 时 = 本 run words。
    uint32_t in1_hbm_words{0};

    // in0/out 在整个任务中每 SMC 的总 word 数（多 run 拆分时 > 本 run 的 tiles*tile_words）
    uint32_t words_per_smc_total{16384};
    // 本 run 的 word 偏移（任务1 拆 2 run：run0=0, run1=16384）
    uint32_t run_word_offset{0};

    // 全局张量数据（fp16 bit 流，element 索引 = 全局逻辑索引）。
    // in0: words_per_smc_total*8*num_smc 个元素；in1: 广播时 in1_cycle_words*8 个，否则同 in0。
    const std::vector<uint16_t>* in0_bits{nullptr};
    const std::vector<uint16_t>* in1_bits{nullptr};
};

class PaddLsuOp : public LsuOpBase {
public:
    PaddLsuOp() = default;
    ~PaddLsuOp() override = default;

    std::string get_name() const override { return "padd"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // 主入口：生成完整多 stage 用例（stage/HBM/golden/meta 全部）。
    bool assemble_padd_case(const PaddCaseSpec& spec);
};

} // namespace lsu
} // namespace aiacc

#endif // PADD_LSU_OP_H

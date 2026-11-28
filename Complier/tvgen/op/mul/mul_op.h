#ifndef MUL_OP_H
#define MUL_OP_H

/**
 * @file mul_op.h
 * @brief Mul 算子：out = input * other (FP32 / FP16)
 *
 * 支持的数据类型：
 * - FP32×4: 浮点32位，4路并行
 * - FP16×8: 浮点16位，8路并行
 *
 * 数据流（浮点模式）：
 * 1. UR 读 input, other
 * 2. RtoVR 路由: input → FPMUL_S0, other → FPMUL_S1
 * 3. FPMUL: input * other
 * 4. RtoVR 路由: FPMUL_D → UVR_WDATA_0
 * 5. UR 写 output
 */

#include <cstdint>
#include <vector>
#include <string>
#include <random>

#include "../../hal/aiacc_smi_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../../iq/modules/rtovr_iq.h"
#include "../../iq/modules/fpmul_iq.h"
#include "../common/op_instructions_base.h"
#include "../common/op_base.h"
#include "../common/op_registry.h"
#include "../../app/app_json_parser.h"
#include "mul_op_bank_conflict.h"

namespace aiacc {
namespace op {

// ==========================================
// 数据类型枚举
// ==========================================

enum class MulDataType : uint8_t {
    FP32 = 0,  ///< FP32×4: 4个32位浮点数 per word
    FP16 = 1   ///< FP16×8: 8个16位浮点数 per word
};

// ==========================================
// Bank 模式枚举
// ==========================================

enum class MulBankMode : uint8_t {
    DIFF_BANK = 0,  ///< 输入输出不同 Bank，可流水线并行
    SAME_BANK = 1   ///< 输入输出同 Bank，先读后写
};

// ==========================================
// Mul 算子参数
// ==========================================

struct MulOpParams {
    // 张量维度
    uint32_t para_n{1};
    uint32_t para_c{1};
    uint32_t para_h{1};
    uint32_t para_w{4};

    // 数据类型
    MulDataType para_dtype{MulDataType::FP32};

    // UR 存储布局
    // input 张量
    uint8_t  para_input_bank{0};
    uint8_t  para_input_addr{0};

    // other 张量
    uint8_t  para_other_bank{1};
    uint8_t  para_other_addr{0};

    // other 广播复读周期(word)。0 = 关闭(默认,原行为不变);
    // >0 时 other 读地址每 para_other_bcast_period 个 word 回绕一次,
    // 实现"一份 other 被复用"(如 RoPE 广播)。仅影响 other(ur_rdata_1)。
    uint16_t para_other_bcast_period{0};

    // Scalar broadcast without EMBED: repeat the same other word with a
    // normal LOOP instruction (LOOPS=N-1, INC=0).  Default false preserves
    // all existing act_fn/rotary/lnorm_weight behavior.
    bool para_other_scalar_repeat{false};

    // output 张量
    uint8_t  para_output_bank{2};
    uint8_t  para_output_addr{0};

    // RtoVR 读路由(rtovr-3/4)窗口补长（单位：loops）
    // 用于 multi-SMC 链路下补偿 CRU 对齐差异；0 表示不补长。
    uint16_t para_rtovr_read_extend_loops{0};

    // VIN/VOUT 直通模式：UR 读数据经 VIN0/VIN1 送 FPMUL，结果经 VOUT0
    // 送 UR 写口（与 sub 算子 wave-1 相同的数据通路，兼容 FPGA 稀疏
    // RtoVR 路由表：UR_RDATA 只能进 VIN，计算结果只能经 VOUT0 出来）。
    // false = 原直连路由（默认，act_fn/lnorm/rotary 等复用方行为不变）。
    // 仅在无 bank 冲突的流式路径上调度过（load_store_v3/mul LSU 流程）。
    bool para_use_vin_vout{false};

    // 辅助函数：获取每个 word 的元素数量
    uint32_t get_elems_per_word() const {
        switch (para_dtype) {
            case MulDataType::FP32: return 4;   // 128bit / 32bit = 4
            case MulDataType::FP16: return 8;   // 128bit / 16bit = 8
            default: return 4;
        }
    }

    // 判断是否存在输出-输入 bank 冲突（输出 bank 与任一输入 bank 相同）
    bool is_same_bank() const {
        return para_output_bank == para_input_bank ||
               para_output_bank == para_other_bank;
    }

    MulBankMode get_bank_mode() const {
        return is_same_bank() ? MulBankMode::SAME_BANK : MulBankMode::DIFF_BANK;
    }
};

// ==========================================
// Mul 算子微指令序列
// ==========================================

struct MulOpInstructions : public OpInstructionsBase {
    // 保存原始的 UrCru 结构（用于 get_iq_files 提取 CODE）
    std::vector<iq::UrCru> para_ur_read_crus;
    std::vector<iq::UrCru> para_ur_write_crus;

    // 每条路由: (input_src_id, target_out_port_id)
    //   与 smc_simulator 格式一致: IQ名=src_id, CODE=(target<<1)|vld
    std::vector<std::pair<uint8_t, uint8_t>> para_rtovr_routes;

    // 浮点指令
    uint8_t para_fpmul_inst{0};  ///< FPMUL 指令 (3bit)

    // 数据类型标记
    MulDataType para_dtype{MulDataType::FP32};

    // 统计信息
    uint32_t para_total_steps{0};
    uint32_t para_total_elements{0};

    // 嵌套循环参数
    uint16_t para_embed_loops{0};  ///< 外层循环次数 (N×C×H)
    uint16_t para_inner_loops{0};  ///< 内层循环次数 (W/elems_per_word)
    uint16_t para_rtovr_read_extend_loops{0};  ///< rtovr-3/4 读路由额外 loops

    // other 广播复读周期(word)。0=关闭(默认,原逻辑);>0 时 other(rdata_1)
    // 每 para_other_bcast_period 个 word 回绕重读,实现片上广播(如 RoPE)。
    uint16_t para_other_bcast_period{0};

    // Dedicated period-1 scalar repeat mode.  It deliberately does not enable
    // the EMBED timing compensation controlled by para_other_bcast_period.
    bool para_other_scalar_repeat{false};

    // VIN/VOUT 直通模式（见 MulOpParams::para_use_vin_vout）：
    // true 时 get_iq_files 额外产生 IQ 68/69/70（iq::IQ_ID_VIN*/VOUT0，
    // 定义于公共头 iq_id_defs.h）使能流并使用 VIN 中转时序。
    bool para_use_vin_vout{false};

    // Bank 冲突信息
    MulBankMode para_bank_mode{MulBankMode::DIFF_BANK};
    uint32_t    para_total_cycles{0};
    uint8_t     para_input_bank{0};
    uint8_t     para_other_bank{1};
    uint8_t     para_output_bank{0};
    uint8_t     para_input_addr{0};
    uint8_t     para_other_addr{0};
    uint8_t     para_output_addr{0};

    // Bank 冲突 Slot 调度（与 add 对齐）
    uint8_t para_num_slots{1};  ///< 1=无冲突, 2-3=有冲突需多 slot
    std::vector<MulSlotAccess> para_slot_accesses;
    uint8_t para_port_slots[3] = {0, 0, 0};  ///< [0]=r0(input), [1]=r1(other), [2]=w0(output)

    // 实现基类接口
    std::vector<IqInstructionFile> get_iq_files() const override;
    std::string get_operator_name() const override { return "Mul"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override;
};

// ==========================================
// Mul 算子编译器
// ==========================================

class MulOp : public OpBase {
public:
    MulOp()  = default;
    ~MulOp() = default;

    // 实现 OpBase 接口
    std::string get_name() const override;
    OpInstructionsBase* compile(const app::AppOperatorRequest& req) override;
    bool calculate_golden(const app::AppOperatorRequest& req,
                          std::vector<uint8_t>& golden_bin) override;
    bool generate_data(const app::AppOperatorRequest& req,
                       std::vector<uint8_t>& input_bin,
                       std::vector<uint8_t>& other_bin,
                       std::vector<uint8_t>& alpha_bin) override;
    void fill_random_request(app::AppOperatorRequest& req,
                             std::mt19937& rng,
                             std::uniform_real_distribution<float>& data_dist,
                             const std::string& dtype_str) override;

    // 核心编译入口（供内部和测试使用）
    MulOpInstructions compile(const MulOpParams& params);

private:
    // 注意：以下函数已迁移到独立模块，不再在此声明
    // - Bank 冲突解决：mul_op_bank_conflict.h
    // - UR 微指令生成：mul_op_ur_inst.h
    // - RtoVR 路由微指令生成：mul_op_rtovr_inst.h
    // - 计算单元微指令生成：mul_op_compute_inst.h
};

// ==========================================
// 辅助函数
// ==========================================

void print_mul_instructions(const MulOpInstructions& insts);

} // namespace op
} // namespace aiacc

#endif // MUL_OP_H

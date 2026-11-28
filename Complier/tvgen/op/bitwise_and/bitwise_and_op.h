#ifndef BITWISE_AND_OP_H
#define BITWISE_AND_OP_H

/**
 * @file bitwise_and_op.h
 * @brief BitwiseAnd 算子：out = input & scalar (整数按位与)
 *
 * 支持的数据类型：
 * - INT32×4: 32位整数，4路并行
 * - INT16×8: 16位整数，8路并行
 *
 * 数据流：
 * 1. UR 读 input (stride=1), scalar (stride=0, 广播)
 * 2. RtoVR 路由: input → LOGIC_S0, scalar → LOGIC_S1
 * 3. LOGICAL: input & scalar (OP_AND, 单周期)
 * 4. RtoVR 路由: LOGIC_D → UVR_WDATA_0
 * 5. UR 写 output
 *
 * 与 Mul 的关键差异：
 * - Scalar 端口 INC=0（地址不递增，实现广播）
 * - 使用 LOGICAL 单元（单周期）而非 FPMUL（4周期流水线）
 * - Scalar 在 UR 中只占 1 个 word
 */

#include <cstdint>
#include <vector>
#include <string>
#include <random>

#include "../../hal/aiacc_smi_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../../iq/modules/rtovr_iq.h"
#include "../../iq/modules/logical_iq.h"
#include "../common/op_instructions_base.h"
#include "../common/op_base.h"
#include "../common/op_registry.h"
#include "../../app/app_json_parser.h"
#include "bitwise_and_op_bank_conflict.h"

namespace aiacc {
namespace op {

// ==========================================
// 数据类型枚举
// ==========================================

enum class BitwiseAndDataType : uint8_t {
    INT32 = 0,  ///< INT32×4: 4个32位整数 per word
    INT16 = 1   ///< INT16×8: 8个16位整数 per word
};

// ==========================================
// Bank 模式枚举
// ==========================================

enum class BitwiseAndBankMode : uint8_t {
    DIFF_BANK = 0,  ///< 输入输出不同 Bank，可流水线并行
    SAME_BANK = 1   ///< 输入输出同 Bank，先读后写
};

// ==========================================
// BitwiseAnd 算子参数
// ==========================================

struct BitwiseAndParams {
    // 张量维度
    uint32_t para_n{1};
    uint32_t para_c{1};
    uint32_t para_h{1};
    uint32_t para_w{4};

    // 数据类型
    BitwiseAndDataType para_dtype{BitwiseAndDataType::INT32};

    // UR 存储布局
    // input 张量
    uint8_t  para_input_bank{0};
    uint8_t  para_input_addr{0};

    // scalar（广播后只占 1 word）
    uint8_t  para_scalar_bank{1};
    uint8_t  para_scalar_addr{0};

    // output 张量
    uint8_t  para_output_bank{2};
    uint8_t  para_output_addr{0};

    // RtoVR 路由窗口补长（单位：loops）
    // - read: rtovr-11/12 (UR_RDATA -> LOGIC)
    // - write: rtovr-35 (LOGIC_D -> UR_WDATA)
    // 用于 multi-SMC 链路下补偿 CRU 对齐差异；0 表示不补长。
    uint16_t para_rtovr_read_extend_loops{0};
    uint16_t para_rtovr_write_extend_loops{0};

    // VIN/VOUT 直通模式：UR 读数据经 VIN0/VIN1 送 LOGICAL，结果经 VOUT0
    // 送 UR 写口（与 sub/mul 算子相同的数据通路，兼容 FPGA 稀疏 RtoVR
    // 路由表：UR_RDATA 只能进 VIN，计算结果只能经 VOUT0 出来）。
    // false = 原直连路由（默认，复用方行为不变）。
    // 仅在无 bank 冲突的流式路径上调度过（load_store_v3/bitwise_and LSU 流程）。
    bool para_use_vin_vout{false};

    // 辅助函数：获取每个 word 的元素数量
    uint32_t get_elems_per_word() const {
        switch (para_dtype) {
            case BitwiseAndDataType::INT32: return 4;   // 128bit / 32bit = 4
            case BitwiseAndDataType::INT16: return 8;   // 128bit / 16bit = 8
            default: return 4;
        }
    }

    // 判断是否存在输出-输入 bank 冲突
    bool is_same_bank() const {
        return para_output_bank == para_input_bank ||
               para_output_bank == para_scalar_bank;
    }

    BitwiseAndBankMode get_bank_mode() const {
        return is_same_bank() ? BitwiseAndBankMode::SAME_BANK
                              : BitwiseAndBankMode::DIFF_BANK;
    }
};

// ==========================================
// BitwiseAnd 算子微指令序列
// ==========================================

struct BitwiseAndInstructions : public OpInstructionsBase {
    // 保存原始的 UrCru 结构（用于 get_iq_files 提取 CODE）
    std::vector<iq::UrCru> para_ur_read_crus;
    std::vector<iq::UrCru> para_ur_write_crus;

    // 每条路由: (target_out_port_id, input_src_id)
    std::vector<std::pair<uint8_t, uint8_t>> para_rtovr_routes;

    // LOGICAL 指令 (11 bits: {smc_id_en[4:0], precision, opcode[3:0], valid})
    uint16_t para_logical_inst{0};

    // 数据类型标记
    BitwiseAndDataType para_dtype{BitwiseAndDataType::INT32};

    // 统计信息
    uint32_t para_total_steps{0};
    uint32_t para_total_elements{0};

    // 循环参数
    uint16_t para_embed_loops{0};
    uint16_t para_inner_loops{0};
    uint16_t para_rtovr_read_extend_loops{0};
    uint16_t para_rtovr_write_extend_loops{0};

    // VIN/VOUT 直通模式（见 BitwiseAndParams::para_use_vin_vout）：
    // true 时 get_iq_files 额外产生 IQ 68/69/70（iq::IQ_ID_VIN*/VOUT0，
    // 定义于公共头 iq_id_defs.h）使能流并使用 VIN 中转时序。
    bool para_use_vin_vout{false};

    // Bank 冲突信息
    BitwiseAndBankMode para_bank_mode{BitwiseAndBankMode::DIFF_BANK};
    uint32_t    para_total_cycles{0};
    uint8_t     para_input_bank{0};
    uint8_t     para_scalar_bank{1};
    uint8_t     para_output_bank{2};
    uint8_t     para_input_addr{0};
    uint8_t     para_scalar_addr{0};
    uint8_t     para_output_addr{0};

    // Bank 冲突 Slot 调度
    uint8_t para_num_slots{1};
    std::vector<BitwiseAndSlotAccess> para_slot_accesses;
    uint8_t para_port_slots[3] = {0, 0, 0};  ///< [0]=r0(input), [1]=r1(scalar), [2]=w0(output)

    // 实现基类接口
    std::vector<IqInstructionFile> get_iq_files() const override;
    std::string get_operator_name() const override { return "BitwiseAnd"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override;
};

// ==========================================
// BitwiseAnd 算子编译器
// ==========================================

class BitwiseAndOp : public OpBase {
public:
    BitwiseAndOp()  = default;
    ~BitwiseAndOp() = default;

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

    // 核心编译入口
    BitwiseAndInstructions compile(const BitwiseAndParams& params);
};

// ==========================================
// 辅助函数
// ==========================================

void print_bitwise_and_instructions(const BitwiseAndInstructions& insts);

} // namespace op
} // namespace aiacc

#endif // BITWISE_AND_OP_H

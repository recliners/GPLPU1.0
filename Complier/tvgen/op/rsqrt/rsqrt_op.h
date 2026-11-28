#ifndef RSQRT_OP_H
#define RSQRT_OP_H

/**
 * @file rsqrt_op.h
 * @brief Rsqrt 算子：out = 1/sqrt(input) (FP32, 牛顿迭代)
 *
 * ============================================================================
 * 数学公式
 * ============================================================================
 *
 * 牛顿迭代法求 rsqrt(x) = 1/sqrt(x):
 *   y_{k+1} = y_k * (1.5 - 0.5 * x * y_k^2)
 *
 * 初值 y_0 由 fast inverse sqrt magic number 给出：
 *   i = 0x5f3759df - (*(uint32_t*)&x >> 1)
 *
 * ============================================================================
 * 流水线设计
 * ============================================================================
 *
 *   4 次 FPMUL (y*y, x*t1, 0.5*t2, y*t4)
 *   1 次 FPADD_SUB (1.5 - t3)
 *   UR 读写 + RtoVR 路由
 *
 * 硬件路径：
 *   UR 读取 x/y/常数，经 RtoVR 送入 FPMUL/FPADD，最后通过 RtoVR 送到 UR 写口。
 *
 * ============================================================================
 * UR Bank 分配
 * ============================================================================
 *
 *   port 0: input x
 *   port 1: y (当前估计值)
 *   port 2: 常数 (1.5 / 0.5)
 *   write port 0: y_next / output
 *
 * ============================================================================
 */

#include <cstdint>
#include <vector>
#include <string>
#include <random>

#include "../../hal/aiacc_smi_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../../iq/modules/fpmul_iq.h"
#include "../../iq/modules/fpadd_iq.h"
#include "../common/op_instructions_base.h"
#include "../common/op_base.h"
#include "../common/op_registry.h"
#include "../../app/app_json_parser.h"

namespace aiacc {
namespace op {

// ==========================================
// Rsqrt 算子参数
// ==========================================

struct RsqrtOpParams {
    // 张量维度
    uint32_t para_n{1};
    uint32_t para_c{1};
    uint32_t para_h{1};
    uint32_t para_w{4};

    // 数据类型: 0=FP32, 1=FP16
    uint8_t para_dtype{0};

    // 牛顿迭代次数（默认 3 次）
    uint32_t para_iters{3};

    // ===== UR Bank 配置 =====
    // input x
    uint8_t para_x_bank{0};
    uint32_t para_x_addr{0};

    // y0 (初始估计值)
    uint8_t para_y0_bank{1};
    uint32_t para_y0_addr{0};

    // const 1.5
    uint8_t para_const15_bank{2};
    uint32_t para_const15_addr{0};

    // const 0.5
    uint8_t para_const05_bank{2};
    uint32_t para_const05_addr{1};

    // output
    uint8_t para_output_bank{5};
    uint32_t para_output_addr{0};

    // scratch (迭代中间结果 ping-pong)
    uint8_t para_scratch0_bank{3};
    uint32_t para_scratch0_addr{0};

    uint8_t para_scratch1_bank{4};
    uint32_t para_scratch1_addr{0};

    // 辅助函数
    uint32_t get_elems_per_word() const {
        return (para_dtype == 0) ? 4 : 8;  // FP32: 4, FP16: 8
    }
};

// ==========================================
// 调度条目：(abs_cycle, code)
// ==========================================
struct SchedEntry {
    uint32_t abs_cycle;
    uint32_t code;
};

// ==========================================
// Rsqrt 算子微指令序列。
//
//   每个 IQ 维护一个 SchedEntry 列表 (abs_cycle, code)。
//   get_iq_files() 中将 abs_cycle 差值转换为 DLY 字段。
// ==========================================

struct RsqrtOpInstructions : public OpInstructionsBase {
    // ==========================================
    // 各 IQ 的调度条目
    // ==========================================
    std::vector<SchedEntry> sched_ur_r0;     // UR read port 0 (input x)
    std::vector<SchedEntry> sched_ur_r1;     // UR read port 1 (y)
    std::vector<SchedEntry> sched_ur_r2;     // UR read port 2 (const 1.5/0.5)
    std::vector<SchedEntry> sched_ur_w0;     // UR write port 0 (y_next/output)
    std::vector<SchedEntry> sched_fpmul;     // FPMUL
    std::vector<SchedEntry> sched_fpadd;     // FPADD(SUB)
    std::vector<SchedEntry> sched_rtovr_3;   // RtoVR port 3  (FPMUL S0)
    std::vector<SchedEntry> sched_rtovr_4;   // RtoVR port 4  (FPMUL S1)
    std::vector<SchedEntry> sched_rtovr_5;   // RtoVR port 5  (FPADD S0)
    std::vector<SchedEntry> sched_rtovr_6;   // RtoVR port 6  (FPADD S1)
    std::vector<SchedEntry> sched_rtovr_35;  // RtoVR port 35 (UVR WDATA 0)

    // ==========================================
    // 计算单元 CODE 值
    // ==========================================
    uint8_t para_fpmul_code{0};  // FPMUL CODE (3 bits)
    uint8_t para_fpadd_code{0};  // FPADD CODE (5 bits, is_sub=1)

    // ==========================================
    // 统计信息
    // ==========================================
    uint32_t para_total_steps{0};
    uint32_t para_total_elements{0};
    uint32_t para_newton_iters{3};
    uint32_t para_total_cycles{0};

    // 实现基类接口
    std::vector<IqInstructionFile> get_iq_files() const override;
    std::string get_operator_name() const override { return "Rsqrt"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override;
};

// ==========================================
// Rsqrt 算子编译器
// ==========================================

class RsqrtOp : public OpBase {
public:
    RsqrtOp() = default;
    ~RsqrtOp() = default;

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

    // 将任意 bank/addr 参数规整到可执行布局，并自动规避冲突
    RsqrtOpParams sanitize_params(const RsqrtOpParams& params,
                                  std::vector<std::string>* notes = nullptr) const;

    // 编译方法
    RsqrtOpInstructions compile(const RsqrtOpParams& params);

private:
    // ==========================================
    // 计算单元指令生成 (delegates to rsqrt_op_compute_inst.cpp)
    // ==========================================
    void gen_fpmul_inst(const RsqrtOpParams& params, iq::FpMulCru& cru);
    void gen_fpadd_sub_inst(const RsqrtOpParams& params, iq::FpAddCru& cru);
};

// ==========================================
// 辅助函数
// ==========================================

void print_rsqrt_instructions(const RsqrtOpInstructions& insts);

} // namespace op
} // namespace aiacc

#endif // RSQRT_OP_H
